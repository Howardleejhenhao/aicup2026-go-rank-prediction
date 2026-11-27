"""Task 2 final submission from the saved base predictions (CPU, ~20 s): 28-base average x rank prior, then the twin prior.

1. PA = mean over the BASES (configs/task2_final.json) of normalise(0.5 * (P_stack + P_blend)), on the 200k validation questions (OOF)
   and on the 800 test questions; PA *= (share of the labelled players of each rank among those with >= n games of one colour)^PRIOR_GAMMA.
2. Twin prior (twin_file = train/twin_prior/twin_search.py output): for a question, the most similar OTHER labelled players (cosine of
   HSL3 centroids, top 10).  Similarities are normalised per question size n: z = (sim - median best-other sim) / (median same-player sim
   - that), on the clean validation questions.  log P(y) += sum_{j < topk} scale * clip((z_j - th) / (1 - th), 0, cap) * min(|y - rank_j|, 3) * log a.
3. The kernel (topk, th, scale, a, cap) is chosen on the clean validation questions (the 800 validation players' questions with HD <= 1,
   weighted like the test: equal weight per player within (n, rank), rank shares of the labelled players); a 5-fold nested estimate is
   written to cv.json; the kernel chosen on all of them is applied to the test questions; answer = the expected-score decoding.
Outputs runs/T2S/<tag>/: submission_rank_<tag>.csv, cv.json (cv, base, picks, all), test_probs.npz (P, qid, ZT, LT).
usage: python -m inference.task2.assemble_submission [--tag TAG]
"""
import argparse
import itertools
import json
import os

import numpy as np

from aicup_go.games import load_meta, load_test_bundle
from aicup_go.official import decode_rank, write_rank_csv
from aicup_go.paths import ensure_parent, load_config, path, resolve

SIZES = (5, 10, 15, 20)
S_POINTS = np.array([[1.0 if a == b else (np.exp(-1) if abs(a - b) == 1 else 0.0) for b in range(10)] for a in range(10)])   # official points


def bases_of(C):
    return C["L7"] + C["N7"] + [f for f in C["tab_families"] for _ in range(C["tab_repeat"])]


def base_average(bases):
    """-> (PA [200000, 10], PAt [800, 10], qid): mean of the row-normalised 0.5 * (P_stack + P_blend) of every base."""
    nrm = lambda a: a / a.sum(1, keepdims=True); D = lambda b, f: np.load(os.path.join(path("t2_base", name=b), f))
    PA = np.mean([nrm(0.5 * (D(b, "oof.npz")["P_stack"].astype(np.float64) + D(b, "oof.npz")["P_blend"])) for b in bases], 0)
    PAt = np.mean([nrm(0.5 * (D(b, "test_probs.npz")["P_stack"].astype(np.float64) + D(b, "test_probs.npz")["P_blend"])) for b in bases], 0)
    qid = D(bases[0], "test_probs.npz")["qid"]; assert all(np.array_equal(D(b, "test_probs.npz")["qid"], qid) for b in bases)
    return PA, PAt, qid


def twin_blend(lp, D, Z, g):
    """lp [Q, 10] log-probabilities; D [Q, K, 10] = |y - rank of twin j|; Z [Q, K] normalised twin similarities; g = (topk, th, scale, a, cap)."""
    topk, th, scale, a, cap = g; w = scale * np.clip((Z[:, :topk] - th) / (1 - th), 0, cap); return lp + (w[:, :, None] * np.minimum(D[:, :topk], 3) * np.log(a)).sum(1)


def assemble(C, tag):
    OUT = path("t2_base", name=tag); os.makedirs(OUT, exist_ok=True); z = np.load(resolve(C["twin_file"]))
    m = load_meta(); player, rank, hd, color = m["player"], m["rank"].astype(int), m["hd"], m["color"]; prk = np.zeros(player.max() + 1, int); prk[player] = rank
    VQ = np.load(path("t2_val_questions"), allow_pickle=True); qi, qn, y, fold = VQ["qidx"], VQ["n"].astype(int), VQ["y"].astype(int), VQ["fold"].astype(int)
    vp = np.unique(player[np.load(path("t2_val_player_file"))["games"]]); tgt = player[qi[:, 0]]
    qhd = np.array([hd[qi[i, :qn[i]]].max() for i in range(len(qn))]); ci = np.flatnonzero(np.isin(tgt, vp) & (qhd <= 1))   # clean validation questions
    BASES = bases_of(C); PA, PAt, qid = base_average(BASES); print("base stacks:", BASES)
    T = load_test_bundle(); tn = np.array([len(ix) for _, ix in T["rank_q"]]); assert all(a == b for (a, _), b in zip(T["rank_q"], qid))
    KT = C["twin_top_candidates"]; QI, QV, QS = z["QI"][ci, :KT].astype(np.int64), z["QV"][ci, :KT].astype(np.float32), z["QS"][ci].astype(np.float32)
    TI, TV = z["TI"][:, :KT].astype(np.int64), z["TV"][:, :KT].astype(np.float32)
    # rank prior: share of each rank among the labelled players with >= n games of one colour (HD <= 1)
    NP = int(player.max()) + 1; gb = np.bincount(player[(hd <= 1) & (color == 0)], minlength=NP); gw = np.bincount(player[(hd <= 1) & (color == 1)], minlength=NP)
    pri = {n: np.bincount(prk[np.maximum(gb, gw) >= n], minlength=10) / (np.maximum(gb, gw) >= n).sum() for n in SIZES}; GAM = float(C["PRIOR_GAMMA"])
    for n in SIZES: PA[qn == n] *= pri[n][None, :] ** GAM; PAt[tn == n] *= pri[n][None, :] ** GAM
    PA /= PA.sum(1, keepdims=True); PAt /= PAt.sum(1, keepdims=True)
    # test-like weights of the clean validation questions
    yv, nv, fv, PAv = y[ci], qn[ci], fold[ci], PA[ci]; w_t = np.zeros(len(ci)); id_mix = C["TRUE_PRIOR"] == "id"
    for n in SIZES:
        for r in range(10):
            s_ = (nv == n) & (yv == r); c_ = np.bincount(tgt[ci][s_], minlength=NP); w_t[s_] = 0.25 * (pri[n][r] if id_mix else 0.1) / (np.count_nonzero(c_) * c_[tgt[ci][s_]])
    w_t /= w_t.sum(); base = S_POINTS[yv, decode_rank(PAv)]
    print(f"[{tag}] {C['twin_file']} | clean val questions {len(ci)} | bases x rank prior (gamma {GAM}), test-like weights: {(w_t * base).sum():.4f}", flush=True)
    # normalised twin similarities per question size
    ZV = np.zeros_like(QV); ZT = np.zeros_like(TV)
    for n in SIZES:
        lo, hi = np.median(QV[nv == n, 0]), np.median(QS[nv == n]); ZV[nv == n] = (QV[nv == n] - lo) / (hi - lo); ZT[tn == n] = (TV[tn == n] - lo) / (hi - lo)
    LV, LT = prk[QI], prk[TI]; predt = decode_rank(PAt)
    D_v = np.abs(np.arange(10)[None, None, :] - LV[:, :, None]); D_t = np.abs(np.arange(10)[None, None, :] - LT[:, :, None]); lPA, lPAt = np.log(PAv + 1e-9), np.log(PAt + 1e-9)
    G = C["twin_grid"]; grid = list(itertools.product(G["topk"], tuple(float(x) for x in C["THS"]), G["scale"], G["a"], G["cap"]))
    rows = {g: S_POINTS[yv, decode_rank(np.exp(twin_blend(lPA, D_v, ZV, g)))] for g in grid}
    cv = np.zeros(len(ci)); picks = []
    for fd in range(5):
        tr = fv != fd; g = max(grid, key=lambda g: (w_t * rows[g])[tr].sum()); cv[fv == fd] = rows[g][fv == fd]; picks.append(g)
    gall = max(grid, key=lambda g: (w_t * rows[g]).sum())
    print(f"twin CV test-like {(w_t * cv).sum():.4f} vs bases {(w_t * base).sum():.4f} | picks {picks} | chosen on all {gall} {(w_t * rows[gall]).sum():.4f}", flush=True)
    Pt = np.exp(twin_blend(lPAt, D_t, ZT, gall)); Pt /= Pt.sum(1, keepdims=True); newp = decode_rank(Pt)
    np.savez(ensure_parent(os.path.join(OUT, "test_probs.npz")), P=Pt, qid=qid, ZT=ZT, LT=LT)
    json.dump(dict(cv=float((w_t * cv).sum()), base=float((w_t * base).sum()), picks=[list(map(float, p)) for p in picks], all=list(map(float, gall))), open(ensure_parent(os.path.join(OUT, "cv.json")), "w"))
    csv = ensure_parent(os.path.join(OUT, f"submission_rank_{tag}.csv")); write_rank_csv(csv, qid, newp)
    print(f"test answers changed vs the bases: {(newp != predt).sum()} of 800 (public half {(newp != predt)[:400].sum()}) | wrote {csv}")
    return csv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C = load_config("task2_final.json"); ap.add_argument("--tag", default=C["tag"])
    assemble(C, ap.parse_args().tag)


if __name__ == "__main__":
    main()
