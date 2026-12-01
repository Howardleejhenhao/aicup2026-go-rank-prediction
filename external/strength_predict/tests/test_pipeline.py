"""End-to-end smoke test on synthetic data (see tests/synthetic.py): prep -> annotate (2 teacher sets) ->
v2 aggregation (single and combined dirs) -> SE scores/features, plus the error paths for missing / corrupt assets.
[Trimmed copy: the train / evaluate / predict part of the original test is removed because those modules are not
part of this repository (the final pipeline only used the feature files); everything else is unchanged.]

Runs on CPU in a temporary directory; no competition data or real weights are needed.
    python tests/test_pipeline.py            (or: pytest -q tests)
It checks plumbing (paths, formats, alignment, column order, fold handling); it does NOT check that real teacher /
SE weights reproduce the experiment numbers (see docs/status.md for what was verified on real data).
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tests'))

from strength_predict import aggregate, annotate, assets, prep, se_features, se_score  # noqa: E402
from strength_predict.aggregate import STATS  # noqa: E402
import synthetic  # noqa: E402


def expect(exc, fn, *args, match=''):
    try:
        fn(*args)
    except exc as e:
        assert match in str(e), f'{exc.__name__} raised but message lacks {match!r}: {e}'
        return
    raise AssertionError(f'{exc.__name__} not raised')


def run(tmp):
    tmp = Path(tmp)
    data, models, work = tmp / 'data', tmp / 'models', tmp / 'work'
    synthetic.make_competition_data(data)
    reg_path = tmp / 'teachers.json'
    reg = synthetic.make_registry(models, reg_path)
    se_model = synthetic.write_se_stub(tmp / 'se_stub.pt')

    # 1. prep
    prep.main(['--train-dir', str(data / 'train'), '--test-dir', str(data / 'test'), '--out', str(work / 'cache')])
    meta = pd.read_parquet(work / 'cache/games_meta.parquet')
    assert set(meta.fold[meta.split == 'train']) == {0, 1, 2, 3, 4} and (meta.illegal == 0).all()
    assert meta.groupby('player_id').fold.nunique().max() == 1, 'players must be fold-disjoint'

    # 2. annotate base (all games) and extra teachers (all games, then drop chunks = partial "snapshot")
    common = ['--cache', str(work / 'cache'), '--models-dir', str(models), '--registry', str(reg_path),
              '--device', 'cpu', '--chunk-games', '8', '--batch', '256']
    annotate.main(common + ['--set', 'base35', '--out', str(work / 'ann/base')])
    annotate.main(common + ['--set', 'extra10', '--out', str(work / 'ann/extra')])
    annotate.main(common + ['--set', 'base35', '--out', str(work / 'ann/base')])  # resumable: nothing to do
    parts = sorted((work / 'ann/extra').glob('part_*.npz'))
    test_first = int(meta.gidx[meta.split == 'test'].min())
    dropped = [p for p in parts if int(p.name.split('_')[1]) < test_first][1::4]  # ~25% of train games; keep test
    for p in dropped:
        p.unlink()
    # a resumed run with a different teacher set into the same dir must refuse
    expect(ValueError, annotate.main, common + ['--set', 'm45', '--out', str(work / 'ann/base')], match='differs')

    # 3. aggregation: f35 (base only) and m45 (base + partial extra)
    f35, _ = aggregate.aggregate([work / 'ann/base'], reg['feature_sets']['f35'])
    m45, n_drop = aggregate.aggregate([work / 'ann/base', work / 'ann/extra'], reg['feature_sets']['m45'])
    assert len(f35) == len(meta) and n_drop > 0 and len(m45) == len(meta) - n_drop
    assert set(meta.gidx[meta.split == 'test']) <= set(m45.gidx), 'test games must survive'
    ids45 = reg['feature_sets']['m45']
    assert [c[2:] for c in m45.columns if c.startswith('a_')] == ids45 and m45.shape[1] == 2 + 23 * len(ids45)
    # per-teacher statistics identical, cross-model ones recomputed
    j = f35.set_index('gidx').loc[m45.gidx]
    per_teacher = [s for s in STATS if s not in ('pn', 'qn', 'vrel', 'sm', 'smq')]
    for s in per_teacher:
        for t in reg['feature_sets']['f35']:
            assert np.array_equal(j[f'{s}_{t}'].to_numpy(), m45[f'{s}_{t}'].to_numpy(), equal_nan=True), (s, t)
    t0 = reg['feature_sets']['f35'][0]
    assert not np.allclose(j[f'sm_{t0}'].to_numpy(), m45[f'sm_{t0}'].to_numpy())
    # same result whatever the dir order (the first dir only defines the chunks)
    m45b, _ = aggregate.aggregate([work / 'ann/extra', work / 'ann/base'], ids45)
    pd.testing.assert_frame_equal(m45.reset_index(drop=True), m45b.reset_index(drop=True))
    # combined dirs == one dir that already holds all columns
    merged = work / 'ann/merged'; merged.mkdir()
    (merged / 'models.json').write_text(json.dumps(ids45))
    for p in sorted((work / 'ann/extra').glob('part_*.npz')):
        a, b = np.load(work / 'ann/base' / p.name), np.load(p)
        np.savez(merged / p.name, **{k: a[k] for k in ('gidx', 'move_number', 'action')},
                 **{k: np.concatenate([a[k], b[k]], 1) for k in ('actual', 'maximum', 'value')})
    m45c, _ = aggregate.aggregate([merged], ids45)
    pd.testing.assert_frame_equal(m45.reset_index(drop=True), m45c.reset_index(drop=True))
    expect(KeyError, aggregate.aggregate, [work / 'ann/base'], ['no-such-teacher'], match='not in the annotation')
    feats = work / 'features'; feats.mkdir()
    aggregate.main(['--ann', str(work / 'ann/base'), '--teachers-set', 'f35', '--registry', str(reg_path),
                    '--out', str(feats / 'v2_f35.parquet')])
    m45.to_parquet(feats / 'v2_m45.parquet')

    # 4. SE scores and features
    se_score.main(['--cache', str(work / 'cache'), '--model', str(se_model), '--out', str(work / 'se'),
                   '--device', 'cpu', '--dtype', 'float', '--workers', '0', '--nshards', '1'])
    se_features.main(['--se-dir', str(work / 'se'), '--meta', str(work / 'cache/games_meta.parquet'),
                      '--out', str(feats / 'se.parquet')])
    se = pd.read_parquet(feats / 'se.parquet')
    assert se.shape == (len(meta), 75)
    # SE target-move count == v2 nply (alignment of 'after' scores with the target player's moves)
    nply = pd.read_parquet(feats / 'v2_f35.parquet').set_index('gidx').nply
    cnt = meta.set_index('gidx').apply(lambda r: (r.nmov + (1 if r.color == 1 else 0)) // 2, axis=1)
    assert (cnt.loc[nply.index] == nply).all()

    # 6. missing / corrupt assets and inputs fail loudly
    shutil.move(models / 'teachers/syn0.txt.gz', tmp / 'moved.gz')
    expect(FileNotFoundError, annotate.main, common + ['--set', 'base35', '--out', str(work / 'ann/x')], match='weight file not found')
    (models / 'teachers/syn0.txt.gz').write_bytes(b'corrupt')
    expect(ValueError, annotate.main, common + ['--set', 'base35', '--out', str(work / 'ann/y')], match='sha256 mismatch')
    expect(SystemExit, assets.main, ['check', '--dest', str(models), '--registry', str(reg_path), '--only', 'base35'])
    expect(FileNotFoundError, prep.main, ['--train-dir', str(tmp / 'nope'), '--test-dir', str(data / 'test'),
                                          '--out', str(work / 'c2')], match='missing training file')
    expect(FileNotFoundError, se_score.main, ['--cache', str(work / 'cache'), '--model', str(tmp / 'none.pt'),
                                              '--out', str(work / 'se2'), '--device', 'cpu'], match='SE model not found')
    return dict(games=len(meta), m45_games=len(m45), dropped=n_drop)


def test_end_to_end(tmp_path):
    run(tmp_path)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as d:
        print('OK', run(d))
