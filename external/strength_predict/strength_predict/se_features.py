"""74 per-game SE features from the per-position SE scores (strength_predict.se_score output).

after = score of the position right after each target move, before = right before it; 9 statistics of after,
3 phase means, 30 ten-ply window means + 30 stds, 2 statistics of before. Exact definitions, empty-window NaN and
the >300-ply rule are in docs/features.md (single source of truth -- update it together with one() below).
-> parquet: gidx + 74 float32 columns
usage: python -m strength_predict.se_features --se-dir work/se_allpos --meta work/cache/games_meta.parquet \
           --out work/features/se.parquet [--procs 8]
"""
import argparse
import glob
from multiprocessing import Pool

import numpy as np
import pandas as pd

WIN = [(a, a + 9) for a in range(1, 300, 10)]
PH = [(0, 60), (61, 150), (151, 10 ** 6)]
COLOR = None


def names():
    return (['se_mean', 'se_std', 'se_min', 'se_max', 'se_q10', 'se_q25', 'se_q50', 'se_q75', 'se_q90',
             'se_p1', 'se_p2', 'se_p3'] + [f'se_w{a}_{b}' for a, b in WIN] + [f'se_ws{a}_{b}' for a, b in WIN]
            + ['se_bmean', 'se_bstd'])


def init(color):
    global COLOR
    COLOR = color


def one(f):
    d = np.load(f); g, off, se = d['gidx'], d['off'], d['se'].astype(np.float64)
    F = np.full((len(g), len(names())), np.nan, np.float32)
    for i, gi in enumerate(g):
        s = se[off[i]:off[i + 1]]; n = len(s) - 1
        j = np.arange(0 if COLOR[gi] == 1 else 1, n, 2)
        if len(j) == 0:
            continue
        a, b, ply = s[j + 1], s[j], j + 1
        row = [a.mean(), a.std(), a.min(), a.max(), *np.percentile(a, [10, 25, 50, 75, 90])]
        row += [a[(ply >= lo) & (ply <= hi)].mean() if ((ply >= lo) & (ply <= hi)).any() else np.nan for lo, hi in PH]
        wm, ws = [], []
        for lo, hi in WIN:
            x = a[(ply >= lo) & (ply <= hi)]
            wm.append(x.mean() if len(x) else np.nan); ws.append(x.std() if len(x) else np.nan)
        row += wm + ws + [b.mean(), b.std()]
        F[i] = row
    return g, F


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--se-dir', required=True); ap.add_argument('--meta', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--procs', type=int, default=2)
    a = ap.parse_args(argv)
    meta = pd.read_parquet(a.meta, columns=['gidx', 'color'])
    color = np.zeros(int(meta.gidx.max()) + 1, np.int8); color[meta.gidx.to_numpy()] = meta.color.to_numpy()
    files = sorted(glob.glob(f'{a.se_dir}/part_*.npz'))
    if not files:
        raise FileNotFoundError(f'no part_*.npz in {a.se_dir}')
    if a.procs <= 1:
        init(color); parts = [one(f) for f in files]
    else:
        with Pool(a.procs, initializer=init, initargs=(color,)) as pool:
            parts = pool.map(one, files)
    g = np.concatenate([p[0] for p in parts]); F = np.concatenate([p[1] for p in parts])
    df = pd.DataFrame(F, columns=names()); df.insert(0, 'gidx', g)
    df = df.sort_values('gidx').reset_index(drop=True)
    assert df.gidx.is_unique, 'a game appears in two SE part files'
    df.to_parquet(a.out)
    print(df.shape, 'features', df.shape[1] - 1, 'games', len(df), flush=True)


if __name__ == '__main__':
    main()
