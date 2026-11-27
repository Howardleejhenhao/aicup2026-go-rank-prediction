"""Own-side HumanSL cache of the rank-test games for the HSL3 twin embedders (cache "trank", game id = test-bundle index).

The team's HumanSL shards (runs/HSL3/cache/shard{0..3}, external/humansl/build_cache.py) also hold the 10,000 rank-test games as game
ids 1,000,000 + test index; this extracts their rows (ids < 10,000 after the shift) into runs/HSL3/cache/trank_{g,off,t,x}.npy.
usage: python -m train.twin_prior.trank_cache
"""
import argparse

import numpy as np

from aicup_go.games import N_TRAIN_GAMES
from aicup_go.paths import ensure_parent, path

N_RANK_TEST_GAMES = 10000


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    G, T, X = [], [], []
    for s in range(4):
        pre = path("hsl3_cache", name=f"shard{s}")
        g = np.load(pre + "_g.npy").astype(np.int64); off = np.load(pre + "_off.npy"); k = g >= N_TRAIN_GAMES
        rm = np.repeat(k, np.diff(off)); G.append(np.repeat(g[k] - N_TRAIN_GAMES, np.diff(off)[k])); T.append(np.load(pre + "_t.npy")[rm]); X.append(np.load(pre + "_x.npy", mmap_mode="r")[np.flatnonzero(rm)])
    G, T, X = np.concatenate(G), np.concatenate(T), np.concatenate(X); o = np.lexsort((T, G)); G, T, X = G[o], T[o], X[o]
    gid, cnt = np.unique(G, return_counts=True); k = gid < N_RANK_TEST_GAMES; keep = np.repeat(k, cnt); pre = path("hsl3_cache", name="trank")
    np.save(ensure_parent(pre + "_g.npy"), gid[k].astype(np.int32)); np.save(ensure_parent(pre + "_off.npy"), np.r_[0, np.cumsum(cnt[k])]); np.save(ensure_parent(pre + "_t.npy"), T[keep]); np.save(ensure_parent(pre + "_x.npy"), X[keep])
    print("trank games", int(k.sum()), "of", N_RANK_TEST_GAMES, "| rows", int(keep.sum()), "| gid range", gid[k].min(), gid[k].max(), "| other test-range games dropped", int((~k).sum()))


if __name__ == "__main__":
    main()
