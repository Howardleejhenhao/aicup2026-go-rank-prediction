"""Pseudo-labels for the OPPONENT side of the training games (extra training data of the Task 2 vw identifier family).

Every training game has one clean opponent-side vote per family (FAM_train_f*.npz: the fold model that never saw the game).  The votes
of the families are averaged per game (top-30 lists, the game's own player removed) -> best class (player), its averaged probability
p1 and the runner-up's p2.  The same ensemble on the own-side held-out files (FAM_ownchk_f*.npz, truth known) prints the precision /
coverage table the threshold (0.5, train.hsl3_identifier.train --pseudo_min) was read from.
Output: games, player int32, p1, p2 float32, nfam (games with a vote from every family).
usage: python -m train.rank_identifier_votes.pseudo_labels OUT.npz FAM [FAM ...]      e.g. runs/T2X/pseudo_nmp.npz vn vm vp
"""
import argparse

import numpy as np

from aicup_go.games import load_meta
from aicup_go.paths import ensure_parent, load_config, path, resolve

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def ensemble(fams, kind, player, drop_self):
    """Per game the best averaged class over the families' vote files -> (games, player, p1, p2, nfam)."""
    NT = len(player); NP = int(player.max()) + 1; keys, vals, nf = [], [], np.zeros(NT, np.int32)
    for fam, K in fams:
        for k in range(K):
            z = np.load(path("t2_votes", fam=fam, kind=kind, fold=k)); g = z["games"].astype(np.int64); ok = g < NT; g = g[ok]
            pl = z["cls_players"].astype(np.int64)[z["cls_arg"][ok]]; p = z["cls_p"][ok].astype(np.float32)
            if drop_self: p = np.where(pl == player[g][:, None], 0.0, p)
            keys.append((g[:, None] * NP + pl).ravel()); vals.append(p.ravel()); nf[g] += 1
    keys = np.concatenate(keys); vals = np.concatenate(vals); u, inv = np.unique(keys, return_inverse=True); s = np.bincount(inv, weights=vals).astype(np.float32); del keys, vals, inv
    g = u // NP; pl = u % NP; s = s / np.maximum(nf[g], 1)
    o = np.lexsort((-s, g)); g, pl, s = g[o], pl[o], s[o]; first = np.r_[True, g[1:] != g[:-1]]; i1 = np.flatnonzero(first); second = i1 + 1
    has2 = (second < len(g)); has2[has2] &= g[second[has2]] == g[i1[has2]]
    p2 = np.zeros(len(i1), np.float32); p2[has2] = s[second[has2]]
    return g[i1], pl[i1], s[i1], p2, nf[g[i1]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out"); ap.add_argument("families", nargs="+")
    a = ap.parse_args(argv); cfg = load_config("task2_identifiers.json")["families"]
    fams = [(f, cfg[f]["nfold"]) for f in a.families]; player = load_meta()["player"].astype(np.int64); F = len(fams)
    g, pl, p1, p2, nf = ensemble(fams, "ownchk", player, False); full = nf == F; hit = pl == player[g]
    print(f"own-side held-out games (truth known), families {fams}: {int(full.sum())} games with all {F} votes | top-1 acc {hit[full].mean():.4f}")
    for th in THRESHOLDS:
        k = full & (p1 >= th); print(f"  p1 >= {th}: coverage {k.sum() / full.sum():.3f}  precision {hit[k].mean():.4f}")
    g, pl, p1, p2, nf = ensemble(fams, "train", player, True); full = nf == F
    print(f"opponent side of training games: {int(full.sum())} games with all {F} votes")
    for th in THRESHOLDS:
        k = full & (p1 >= th); print(f"  p1 >= {th}: {int(k.sum())} games ({k.sum() / full.sum():.3f}) | distinct players {len(np.unique(pl[k]))}")
    k = full; np.savez(ensure_parent(resolve(a.out)), games=g[k], player=pl[k].astype(np.int32), p1=p1[k], p2=p2[k], nfam=nf[k]); print("saved", a.out, int(k.sum()), "games")


if __name__ == "__main__":
    main()
