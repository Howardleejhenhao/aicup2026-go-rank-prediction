"""One Task 2 LightGBM rank stack (14 of them in the final file; configs/task2_stacks.json).

Rows = the 200k Phase 3 validation questions (runs/T2P3/cache/val_questions_200k.npz, its own player-grouped 5 folds); test = the 800
rank questions.  Features:
  vote features (vote_features.question_features) of all listed identifier families averaged per game     83 columns
  [--per-family]  the same features per family (each family = its folds averaged)                          83 per family
  [--rank-head]   opponent-side rank-head features of the identifiers                                       23 columns (also in the votes-only model)
  Phase 3 log-probabilities of the 6 Phase 3 model families (out-of-fold; test = mean of the fold models)   60 columns
Models (LightGBM, class-balanced weights): P_votes (votes + n only), P_stack (all features), P_blend = softmax(log P_votes + w log
P_phase3_final) with w on a 0..2 grid; 5-fold OOF, then fitted on all rows for the test questions.
Vote files: runs/T2X/<fam>_{train,ownchk,test}_f<k>.npz for the families in the given order, folds 0..nfold-1 (task2_identifiers.json);
the ownchk files calibrate one temperature per identifier.
Outputs runs/T2S/NAME/: oof.npz (P_stack, P_votes, P_blend, y, n, fold), test_probs.npz (P_stack, P_votes, P_blend, qid), summary.json.
usage: python -m train.rank_stack_lgbm.stack NAME --families vu vw vx [--per-family] [--rank-head] [--jobs 16] [--trees 800]
"""
import argparse
import json
import os
import time

import lightgbm as lgb
import numpy as np

from aicup_go.games import load_meta, load_test_bundle
from aicup_go.official import decode_rank, rank_points
from aicup_go.paths import ensure_parent, load_config, path

from .vote_features import (fit_temperature, game_like, load_votes, question_features, rank_head_game, rank_head_question,
                            trans_table)

PHASE3_KEYS = ("famA", "famB", "famC", "famD", "final", "opp_a1")
BLEND_GRID = np.arange(0, 2.01, 0.1)


def vote_files(families, kind):
    """Vote file list of the families (folds in order) for kind train | test | ownchk."""
    fams = load_config("task2_identifiers.json")["families"]
    return [path("t2_votes", fam=f, kind=kind, fold=k) for f in families for k in range(fams[f]["nfold"])]


def features(families, per_family=False, rank_head=False, log=print):
    """All stack inputs.  -> dict XV, XVt (vote [+ rank-head] features), XG, XGt (per-family blocks), XP, XPt (Phase 3), y, qn, fold, tn, qids, P3."""
    t0 = time.time(); train, test, calib = vote_files(families, "train"), vote_files(families, "test"), vote_files(families, "ownchk")
    m = load_meta(); player, rank, color, hd = m["player"], m["rank"], m["color"], m["hd"]; NT = len(player)
    prank = np.zeros(player.max() + 1, np.int64); prank[player] = rank
    glen = np.diff(np.load(path("offs"))).astype(np.float32)
    T = load_test_bundle(); t_color = np.asarray(T["color"]); t_hd = np.asarray(T["hd"]); t_len = np.diff(np.asarray(T["offs"])).astype(np.float32); NTT = len(t_hd)
    taus = [fit_temperature(f, player) for f in calib]
    hcls = np.minimum(hd, 1).astype(np.int64); hct = np.minimum(t_hd, 1).astype(np.int64)
    P3 = np.load(path("t2_phase3_oof")); VQ = np.load(path("t2_val_questions"), allow_pickle=True)
    qi, qn, y, fold = VQ["qidx"], VQ["n"].astype(int), VQ["y"].astype(np.int64), VQ["fold"].astype(int)
    assert (P3["y"].astype(int) == y).all() and (P3["fold"].astype(int) == fold).all()
    Q = [(qi[i, :qn[i]], qn[i]) for i in range(len(qn))]; Qt = [(np.asarray(ix), len(ix)) for _, ix in T["rank_q"]]

    def block(tr_files, te_files, tau):
        M, kn, t1p, t1r, cov = load_votes(tr_files, NT, prank, player, tau); use = cov & (hd <= 1)
        Tt = trans_table(M[use], kn[use], t1p[use], t1r[use], rank[use].astype(np.int64), hcls[use], color[use].astype(np.int64)); L = game_like(M, kn, hcls, color.astype(np.int64), Tt)
        XV = question_features(Q, M, kn, t1p, t1r, L, hcls, color.astype(np.int64), glen); del M
        Mt, knt, t1pt, t1rt, _ = load_votes(te_files, NTT, prank, None, tau if len(tau) == len(te_files) else None); Lt = game_like(Mt, knt, hct, t_color.astype(np.int64), Tt)
        return XV, question_features(Qt, Mt, knt, t1pt, t1rt, Lt, hct, t_color.astype(np.int64), t_len)
    XV, XVt = block(train, test, taus); log("vote features", XV.shape, round(time.time() - t0), "s")
    if rank_head:
        FV = rank_head_question(Q, rank_head_game(train, NT)); FT = rank_head_question(Qt, rank_head_game(test, NTT))
        log("rank-head features", FV.shape, "val coverage", round(float(np.nanmean(FV[:, -1])), 4), "test coverage", round(float(np.nanmean(FT[:, -1])), 4))
        XV = np.c_[XV, FV]; XVt = np.c_[XVt, FT]
    XG, XGt = [], []
    if per_family:
        fams = load_config("task2_identifiers.json")["families"]; o = 0
        for f in families:
            sl = slice(o, o + fams[f]["nfold"]); o += fams[f]["nfold"]
            a_, b_ = block(train[sl], test[sl], taus[sl]); XG.append(a_); XGt.append(b_); log("family", f, a_.shape, round(time.time() - t0), "s")
    XP = np.concatenate([np.log(P3[f"P_{k}_oof"].astype(np.float64) + 1e-4) for k in PHASE3_KEYS], 1).astype(np.float32)
    XPt = np.concatenate([np.log(P3[f"P_{k}_te_folds"].astype(np.float64).mean(0) + 1e-4) for k in PHASE3_KEYS], 1).astype(np.float32)
    return dict(XV=XV, XVt=XVt, XG=XG, XGt=XGt, XP=XP, XPt=XPt, y=y, qn=qn, fold=fold, tn=np.array([n for _, n in Qt]), qids=np.array([q for q, _ in T["rank_q"]]), P3=P3)


def score(P, yy, nn):
    s = rank_points(decode_rank(P), yy)
    return dict(score=round(float(s.mean()), 4), exact=round(float((decode_rank(P) == yy).mean()), 4), **{f"n{k}": round(float(s[nn == k].mean()), 4) for k in (5, 10, 15, 20)})


def softmax(Z):
    return np.exp(Z - Z.max(1, keepdims=True)) / np.exp(Z - Z.max(1, keepdims=True)).sum(1, keepdims=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name"); ap.add_argument("--families", nargs="+", required=True)
    ap.add_argument("--per-family", action="store_true"); ap.add_argument("--rank-head", action="store_true")
    ap.add_argument("--jobs", type=int, default=16); ap.add_argument("--trees", type=int, default=800); ap.add_argument("--lr", type=float, default=0.03)
    a = ap.parse_args(argv); t0 = time.time(); OUT = path("t2_base", name=a.name); os.makedirs(OUT, exist_ok=True)
    F = features(a.families, a.per_family, a.rank_head, log=lambda *x: print(*x, flush=True))
    XV, XVt, XP, XPt, y, qn, fold, P3 = F["XV"], F["XVt"], F["XP"], F["XPt"], F["y"], F["qn"], F["fold"], F["P3"]
    wq = 1.0 / np.bincount(y, minlength=10)[y]; wq = wq / wq.mean()            # every rank the same total weight
    mk = lambda: lgb.LGBMClassifier(n_estimators=a.trees, learning_rate=a.lr, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, min_child_samples=40, reg_lambda=2.0, n_jobs=a.jobs, verbose=-1)

    def cv(X):
        P = np.zeros((len(y), 10))
        for f in range(5):
            tr = fold != f; md = mk(); md.fit(X[tr], y[tr], sample_weight=wq[tr]); P[~tr] = md.predict_proba(X[~tr])
        return P

    res = {"p3_" + k: score(P3[f"P_{k}_oof"], y, qn) for k in PHASE3_KEYS}
    Pv = cv(np.c_[XV, qn[:, None]]); res["votes_only"] = score(Pv, y, qn); print("votes only", res["votes_only"], flush=True)
    XS = np.concatenate([XV] + F["XG"] + [XP], 1); XSt = np.concatenate([XVt] + F["XGt"] + [XPt], 1); print("stack features", XS.shape, flush=True)
    Ps = cv(XS); res["stack"] = score(Ps, y, qn); print("stack", res["stack"], flush=True)
    best = (-1, 0)
    for w in BLEND_GRID:                                   # log-linear blend: votes OOF + w * Phase 3 final
        Pb = np.log(Pv + 1e-6) + w * np.log(P3["P_final_oof"].astype(np.float64) + 1e-6); s = score(np.exp(Pb - Pb.max(1, keepdims=True)), y, qn)["score"]
        if s > best[0]: best = (s, round(float(w), 1))
    res["blend_votes_p3final"] = dict(score=best[0], w=best[1])
    Pb = softmax(np.log(Pv + 1e-6) + best[1] * np.log(P3["P_final_oof"].astype(np.float64) + 1e-6)); res["avg_stack_blend"] = score(0.5 * (Ps + Pb), y, qn)
    print(json.dumps(res, indent=1), flush=True)
    np.savez_compressed(ensure_parent(os.path.join(OUT, "oof.npz")), P_stack=Ps.astype(np.float32), P_votes=Pv.astype(np.float32), P_blend=Pb.astype(np.float32), y=y, n=qn, fold=fold)
    md = mk(); md.fit(XS, y, sample_weight=wq); PT = md.predict_proba(XSt)
    mv = mk(); mv.fit(np.c_[XV, qn[:, None]], y, sample_weight=wq); PvT = mv.predict_proba(np.c_[XVt, F["tn"][:, None]])
    PbT = softmax(np.log(PvT + 1e-6) + best[1] * np.log(P3["P_final_te_folds"].astype(np.float64).mean(0) + 1e-6))
    np.savez_compressed(ensure_parent(os.path.join(OUT, "test_probs.npz")), P_stack=PT.astype(np.float32), P_votes=PvT.astype(np.float32), P_blend=PbT.astype(np.float32), qid=F["qids"])
    json.dump(res, open(ensure_parent(os.path.join(OUT, "summary.json")), "w"), indent=1); print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
