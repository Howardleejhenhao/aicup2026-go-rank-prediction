"""Check the feature definitions in docs/features.md against the code with small hand-made inputs, and the
Leela Zero v1/v2 value perspective. CPU only, no data or real weights needed.
    python tests/test_features.py      (or: pytest -q tests)
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tests'))

from strength_predict import aggregate, se_features  # noqa: E402
from strength_predict.lz_policy import Policy  # noqa: E402
import synthetic  # noqa: E402


def pstd(x):
    return float(np.sqrt(max(np.mean(np.square(x)) - np.mean(x) ** 2, 0.0)))


def test_v2_statistics():
    rng = np.random.default_rng(0)
    T = 3
    # game 7: 4 target moves at plies 1, 61, 151, 201 (one per phase boundary side); game 9: 1 move at ply 2
    g = np.array([7, 7, 7, 7, 9]); mv = np.array([1, 61, 151, 201, 2])
    q = rng.uniform(0.2, 0.9, (5, T)); p = q * rng.uniform(0.01, 1.0, (5, T))
    p[0, 0] = 1e-9                       # must be clipped to 1e-6 before log
    p[1, 1] = q[1, 1]                    # exact top-1 hit
    v = rng.uniform(0, 1, (5, T))
    perm = rng.permutation(5)            # stats() must sort by (gidx, move_number) itself
    ug, cnt, R = aggregate.stats(g[perm], mv[perm], p[perm], q[perm], v[perm])
    assert list(ug) == [7, 9] and list(cnt) == [4, 1] and list(R) == aggregate.STATS[:-2]
    pc, qc = np.clip(p, 1e-6, 1), np.clip(q, 1e-6, 1)
    a = slice(0, 4)
    for m in range(T):
        lp, lq, vv = np.log(pc[a, m]), np.log(qc[a, m]), v[a, m]
        exp = {'a': pc[a, m].mean(), 'la': lp.mean(), 'las': pstd(lp), 'lr': (lp - lq).mean(),
               'top1': np.mean(pc[a, m] >= qc[a, m] - 1e-7), 'la_p1': lp[0], 'la_p2': lp[1], 'la_p3': lp[2:].mean(),
               'q': qc[a, m].mean(), 'lq': lq.mean(), 'lqs': pstd(lq),
               'pn': np.mean(pc[a, m] / pc[a].sum(1)), 'qn': np.mean(qc[a, m] / qc[a].sum(1)),  # per move, then mean
               'v': vv.mean(), 'vs': pstd(vv), 'v_p1': vv[0], 'v_p2': vv[1], 'v_p3': vv[2:].mean(),
               'dv': (vv[-1] - vv[0]) / 3, 'adv': np.abs(np.diff(vv)).mean(), 'vrel': np.mean(vv - v[a].mean(1))}
        for k, e in exp.items():
            assert np.isclose(R[k][0, m], e, rtol=1e-12, atol=1e-12), (k, m, R[k][0, m], e)
    # game 9: single move at ply 2 -> phases 2/3 empty = NaN, dv = adv = 0 (not NaN)
    for k in ('la_p2', 'la_p3', 'v_p2', 'v_p3'):
        assert np.isnan(R[k][1]).all(), k
    assert (R['dv'][1] == 0).all() and (R['adv'][1] == 0).all()
    assert R['top1'][0, 1] >= 0.25  # the exact hit counts


def test_cross_model_softmax_after_game_mean(tmp_path=None):
    """sm / smq = softmax over teachers of the per-game la / lq (aggregate.aggregate)."""
    tmp = Path(tmp_path or tempfile.mkdtemp())
    rng = np.random.default_rng(1)
    q = rng.uniform(0.2, 0.9, (6, 2)).astype(np.float32); p = (q * rng.uniform(0.05, 1, (6, 2))).astype(np.float32)
    np.savez(tmp / 'part_0000000_0000002.npz', gidx=np.array([0, 0, 0, 1, 1, 1], np.int32),
             move_number=np.array([1, 3, 5, 2, 4, 6], np.int16), action=np.zeros(6, np.int16),
             actual=p, maximum=q, value=rng.uniform(0, 1, (6, 2)).astype(np.float32))
    (tmp / 'models.json').write_text('["t0", "t1"]')
    df, _ = aggregate.aggregate([tmp], procs=1)
    assert list(df.columns[:4]) == ['gidx', 'nply', 'a_t0', 'a_t1'] and df.shape[1] == 2 + 23 * 2
    la = df[['la_t0', 'la_t1']].to_numpy(np.float64)
    sm = np.exp(la) / np.exp(la).sum(1, keepdims=True)
    assert np.allclose(df[['sm_t0', 'sm_t1']].to_numpy(), sm, atol=1e-6)
    assert df[[c for c in df.columns if c != 'gidx']].dtypes.iloc[1:].eq(np.float32).all()


def test_se_features_rules():
    names = se_features.names()
    assert len(names) == 74 and names[:9] == ['se_mean', 'se_std', 'se_min', 'se_max', 'se_q10', 'se_q25', 'se_q50',
                                              'se_q75', 'se_q90'] and names[-2:] == ['se_bmean', 'se_bstd']
    N0, N1 = 320, 1               # game 0: black, 320 moves (> 300 plies); game 1: white, 1 move -> no target move
    rng = np.random.default_rng(2)
    s0, s1 = rng.normal(size=N0 + 1), rng.normal(size=N1 + 1)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'part_000_of_001.npz'
        np.savez(f, gidx=np.array([0, 1]), off=np.array([0, N0 + 1, N0 + N1 + 2]),
                 se=np.concatenate([s0, s1]).astype(np.float16))
        se_features.init(np.array([1, -1], np.int8))
        g, F = se_features.one(f)
    s0 = s0.astype(np.float16).astype(np.float64)
    j = np.arange(0, N0, 2); after, before, ply = s0[j + 1], s0[j], j + 1
    row = dict(zip(names, F[0]))
    assert np.isclose(row['se_mean'], after.mean(), rtol=1e-6) and np.isclose(row['se_std'], after.std(), rtol=1e-5)
    assert np.isclose(row['se_q90'], np.percentile(after, 90), rtol=1e-5)
    assert np.isclose(row['se_p3'], after[ply >= 151].mean(), rtol=1e-5)  # plies > 300 still in phase 3
    assert np.isclose(row['se_w291_300'], after[(ply >= 291) & (ply <= 300)].mean(), rtol=1e-5)
    assert (ply > 300).any() and not np.isclose(row['se_mean'], after[ply <= 300].mean())  # > 300 counted in mean
    assert np.isclose(row['se_bmean'], before.mean(), rtol=1e-5) and np.isclose(row['se_bstd'], before.std(), rtol=1e-5)
    assert np.isnan(F[1]).all(), 'no target move -> all NaN'


def test_lz_value_perspective_v1_v2():
    with tempfile.TemporaryDirectory() as d:
        synthetic.write_lz_weights(Path(d) / 'v1.txt.gz', seed=5, version=1)
        synthetic.write_lz_weights(Path(d) / 'v2.txt.gz', seed=5, version=2)
        m1, m2 = Policy(Path(d) / 'v1.txt.gz'), Policy(Path(d) / 'v2.txt.gz')
        x = torch.zeros(4, 18, 19, 19); x[:, 0, 3, 3] = 1; x[:, 8, 15, 15] = 1
        x[:2, 16] = 1; x[2:, 17] = 1  # black to move (rows 0, 1) / white to move (rows 2, 3)
        p1, v1 = m1.policy_and_value(x); p2, v2 = m2.policy_and_value(x)
        assert torch.equal(p1, p2) and torch.allclose(v1[:2], v2[:2]) and torch.allclose(v2[2:], 1 - v1[2:])
        try:
            m2.policy_and_value_fp16(x)
        except RuntimeError as e:
            assert 'CUDA' in str(e)
        else:
            raise AssertionError('fp16 path must refuse CPU tensors')


if __name__ == '__main__':
    for fn in (test_v2_statistics, test_cross_model_softmax_after_game_mean, test_se_features_rules,
               test_lz_value_perspective_v1_v2):
        fn(); print('OK', fn.__name__)
