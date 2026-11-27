"""Build the tiny data root of the training equivalence tests from the smoke-test subsets (scripts/smoke_test.sh "subset" step).

  python tests/equivalence/make_micro_roots.py --t2 SMOKE_T2_WORK --out OUT_DIR

OUT_DIR/t2: move-only caches nh_own / nh_opp of 150 training players' games, nht_opp of 1,500 test games, and a
            synthetic pseudo-label file (labels drawn at random among the class players, seed 0).
The selection is deterministic (seed 0), so the original and the refactored code always see the same rows.  (The micro root the
recorded equivalence runs used was drawn after the player-identification micro root from the same generator, so a rebuild selects
other, equally valid players.)
"""
import argparse
import os

import numpy as np


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst): os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def cut_cache(src_pre, dst_pre, keep_games):
    """Copy the rows of the games in keep_games of a compact cache (_g/_off/_t[/_x])."""
    g = np.load(src_pre + "_g.npy"); off = np.load(src_pre + "_off.npy"); k = np.isin(g, keep_games); rm = np.repeat(k, np.diff(off))
    os.makedirs(os.path.dirname(dst_pre), exist_ok=True)
    np.save(dst_pre + "_g.npy", g[k]); np.save(dst_pre + "_off.npy", np.r_[0, np.cumsum(np.diff(off)[k])].astype(off.dtype))
    np.save(dst_pre + "_t.npy", np.load(src_pre + "_t.npy")[rm])
    if os.path.exists(src_pre + "_x.npy"): np.save(dst_pre + "_x.npy", np.load(src_pre + "_x.npy", mmap_mode="r")[np.flatnonzero(rm)])
    return int(k.sum())


def common_links(src, dst):
    for p in ("data/proc/meta.npz", "data/proc/moves.npy", "data/proc/offs.npy", "data/proc/val.pkl", "data/proc/test.pkl",
              "runs/HSL3/extra_train.npz", "runs/HSL3/extra_test.npz"):
        link(os.path.join(src, p), os.path.join(dst, p))
    for f in ("lz_own.npy", "lz_opp.npy", "lzt_own.npy", "lzt_opp.npy"):
        if os.path.exists(os.path.join(src, "runs/HSL3/cache", f)): link(os.path.join(src, "runs/HSL3/cache", f), os.path.join(dst, "runs/HSL3/cache", f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--t2", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); rng = np.random.default_rng(0)
    src, dst = a.t2, os.path.join(a.out, "t2"); common_links(src, dst)
    player = np.load(os.path.join(src, "data/proc/meta.npz"))["player"]
    g_own = np.load(os.path.join(src, "runs/HSL3/cache/nh_own_g.npy")); g_own = g_own[g_own < 1_000_000]; pl = player[g_own]
    tp = rng.choice(np.unique(pl), 150, replace=False); keep = g_own[np.isin(pl, tp)]
    for c in ("nh_own", "nh_opp"):
        print("t2", c, cut_cache(os.path.join(src, f"runs/HSL3/cache/{c}"), os.path.join(dst, f"runs/HSL3/cache/{c}"), keep), "games")
    tg = np.load(os.path.join(src, "runs/HSL3/cache/nht_opp_g.npy")); tk = np.sort(rng.choice(tg, 1500, replace=False))
    print("t2 nht_opp", cut_cache(os.path.join(src, "runs/HSL3/cache/nht_opp"), os.path.join(dst, "runs/HSL3/cache/nht_opp"), tk), "games")
    lab = rng.choice(tp, len(keep)); ok = lab != player[keep]          # a pseudo label never names the game's own player
    os.makedirs(os.path.join(dst, "runs/T2X"), exist_ok=True)
    np.savez(os.path.join(dst, "runs/T2X/pseudo_micro.npz"), games=keep[ok], player=lab[ok].astype(np.int32), p1=rng.random(int(ok.sum())).astype(np.float32),
             p2=np.zeros(int(ok.sum()), np.float32), nfam=np.full(int(ok.sum()), 3, np.int32))
    print("t2 pseudo", int(ok.sum()), "games")


if __name__ == "__main__":
    main()
