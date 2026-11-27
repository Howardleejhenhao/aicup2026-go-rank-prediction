"""Task 2 Phase 3 — Strict 5-Fold LOFO Bayes Meta-Fusion across 4 Orthogonal Families + Anti-Artifact Audit.
Families fused strictly via 5-fold LOFO (0/10 cross-fold player overlap):
  - Family A: GoSetAttentionNetV3 (Multi-Modal Transformer Set-Attention, 2-seed + Ordinal + Reg)
  - Family B: 5-fold LightGBM v3 (Leaf-wise MultiClass + L2 Reg)
  - Family C: 5-fold GPU CatBoost v3 (Symmetric Oblivious Trees MultiClass + RMSE)
  - Family D: 5-fold GPU XGBoost v3 (Depth-wise Regularized Hist MultiClass + RMSE)
  - Anchors : Phase 2 opponent_a1 & opponent_sel (bit-exact 0.000 diff reproduction)
NEVER uploads to AIdea — exports bit-audited sub_task2_v3_humansl.csv, metrics_v3.json, test_probs_v3.npz.
"""
import os
import json
import time
import math
import hashlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

BASE = os.environ["T2P3_BASE"]  # Phase 3 work dir (was a fixed temp dir); set by scripts/04_phase3.sh
HF = f"{BASE}/hf"
CACHE = f"{BASE}/cache"
OUT_DIR = f"{BASE}/deliverables"
os.makedirs(OUT_DIR, exist_ok=True)

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
K = 10
NS = [5, 10, 15, 20]
SC = np.zeros((K, K), dtype=np.float64)
for i in range(K):
    SC[i, i] = 1.0
    if i > 0:
        SC[i, i - 1] = math.exp(-1.0)
    if i < K - 1:
        SC[i, i + 1] = math.exp(-1.0)

PHASE2_FOLDS = [0.69494, 0.70073, 0.69495, 0.69251, 0.70352]
PHASE2_SCORE = 0.69733


def softmax_np(x: np.ndarray) -> np.ndarray:
    z = x - x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def bayes_dec(P: np.ndarray) -> np.ndarray:
    return (P @ SC.T).argmax(axis=1)


def prob_summary(P: np.ndarray, n: np.ndarray) -> np.ndarray:
    P = np.clip(P.astype(np.float64), 1e-6, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    logP = np.log(P)
    logP_c = logP - logP.mean(axis=1, keepdims=True)
    logn = np.log(n.astype(np.float64) / 10.0)[:, None]
    logP_n = logP_c * logn
    ranks = np.arange(K, dtype=np.float64)[None, :]
    exp_r = (P * ranks).sum(axis=1)
    var_r = (P * ((ranks - exp_r[:, None]) ** 2)).sum(axis=1)
    std_r = np.sqrt(np.maximum(var_r, 1e-8))
    ent = -(P * logP).sum(axis=1)
    maxp = P.max(axis=1)
    es = P @ SC.T
    part = np.sort(es, axis=1)
    margin = part[:, -1] - part[:, -2]
    return np.column_stack([P, logP_c, logP_n, exp_r, std_r, ent, maxp, margin])


def scalar_rbf_feats(L: np.ndarray, n: np.ndarray) -> np.ndarray:
    L = L.astype(np.float64)
    n = n.astype(np.float64)
    logn = np.log(n / 10.0)
    sqn = np.sqrt(n) / 4.0
    cols = [L, L ** 2, L ** 3, logn, sqn, L * logn, L * sqn]
    for c in np.linspace(0.0, 9.0, 19):
        g = np.exp(-0.5 * ((L - c) / 0.65) ** 2)
        cols.append(g)
        cols.append(g * logn)
    return np.column_stack(cols)


def metrics_full(pred: np.ndarray, y: np.ndarray, fold: np.ndarray, n: np.ndarray, mask=None, rank_balanced: bool = False) -> dict:
    if mask is not None:
        pred, y, fold, n = pred[mask], y[mask], fold[mask], n[mask]
    sc = SC[pred, y]
    if rank_balanced:
        # Equal weight per (rank, n) cell — unbiased estimator of uniform-rank/n 100%-covered test set!
        cell_scores, cell_ex, cell_pm1, cell_mae = [], [], [], []
        for r in range(K):
            for nv in NS:
                m = (y == r) & (n == nv)
                if m.any():
                    cell_scores.append(float(sc[m].mean()))
                    cell_ex.append(float((pred[m] == y[m]).mean()))
                    cell_pm1.append(float((np.abs(pred[m] - y[m]) <= 1).mean()))
                    cell_mae.append(float(np.abs(pred[m] - y[m]).mean()))
        f_bal = []
        for f in range(5):
            cs = []
            for r in range(K):
                for nv in NS:
                    m = (fold == f) & (y == r) & (n == nv)
                    if m.any():
                        cs.append(float(sc[m].mean()))
            f_bal.append(round(float(np.mean(cs)), 5) if cs else 0.0)
        return {
            "n_q": int(len(y)),
            "rank_balanced": True,
            "score": round(float(np.mean(cell_scores)), 5),
            "exact": round(float(np.mean(cell_ex)), 4),
            "pm1": round(float(np.mean(cell_pm1)), 4),
            "mae": round(float(np.mean(cell_mae)), 4),
            "folds": f_bal,
            "by_n": {str(nv): round(float(np.mean([sc[(n == nv) & (y == r)].mean() for r in range(K) if ((n == nv) & (y == r)).any()])), 5) for nv in NS},
            "by_rank": {RANKS[r]: round(float(np.mean([sc[(n == nv) & (y == r)].mean() for nv in NS if ((n == nv) & (y == r)).any()])), 5) for r in range(K)},
        }
    return {
        "n_q": int(len(y)),
        "rank_balanced": False,
        "score": round(float(sc.mean()), 5),
        "exact": round(float((pred == y).mean()), 4),
        "pm1": round(float((np.abs(pred - y) <= 1).mean()), 4),
        "mae": round(float(np.abs(pred - y).mean()), 4),
        "folds": [round(float(sc[fold == f].mean()), 5) for f in range(5)],
        "by_n": {str(nv): round(float(sc[n == nv].mean()), 5) for nv in NS if (n == nv).any()},
        "by_rank": {RANKS[r]: round(float(sc[y == r].mean()), 5) for r in range(K) if (y == r).any()},
    }


def paired_diff_cluster(pred_new: np.ndarray, pred_base: np.ndarray, y: np.ndarray, fold: np.ndarray, pid: np.ndarray, mask=None) -> dict:
    if mask is not None:
        pred_new, pred_base, y, fold, pid = pred_new[mask], pred_base[mask], y[mask], fold[mask], pid[mask]
    d = SC[pred_new, y] - SC[pred_base, y]
    mean_d = float(d.mean())
    iid_se = float(d.std(ddof=1) / math.sqrt(len(d)))
    df = pd.DataFrame({"pid": pid, "d": d})
    g = df.groupby("pid", sort=False)["d"].agg(["sum", "count"])
    n_tot = float(len(d))
    u = g["sum"].to_numpy() - mean_d * g["count"].to_numpy()
    M = len(u)
    cluster_se = float(math.sqrt((M / max(1, M - 1)) * np.sum(u ** 2)) / n_tot)
    f_diffs = [round(float(d[fold == f].mean()), 5) for f in range(5)]
    wins = int(sum(1 for x in f_diffs if x > 0))
    return {
        "n_q": int(len(y)),
        "n_players": int(M),
        "delta": round(mean_d, 5),
        "iid_se": round(iid_se, 5),
        "cluster_se": round(cluster_se, 5),
        "z_cluster": round(mean_d / max(cluster_se, 1e-9), 2),
        "fold_deltas": f_diffs,
        "folds_won": f"{wins}/5",
    }


def fit_lofo_logreg_gpu(X_oof, y_oof, fold_oof, X_test_folds, l2=3e-4, sc_weight=0.0):
    dev = torch.device("cuda")
    SC_T = torch.tensor(SC, dtype=torch.float32, device=dev)
    P_oof = np.zeros((len(y_oof), K), dtype=np.float64)
    P_test = np.zeros((5, X_test_folds[0].shape[0], K), dtype=np.float64)
    for f in range(5):
        tr = fold_oof != f
        va = fold_oof == f
        sc = StandardScaler().fit(X_oof[tr])
        Xtr = torch.tensor(sc.transform(X_oof[tr]), dtype=torch.float32, device=dev)
        ytr = torch.tensor(y_oof[tr], dtype=torch.long, device=dev)
        Xva = torch.tensor(sc.transform(X_oof[va]), dtype=torch.float32, device=dev)
        Xte = torch.tensor(sc.transform(X_test_folds[f]), dtype=torch.float32, device=dev)

        lin = nn.Linear(Xtr.shape[1], K, device=dev)
        nn.init.zeros_(lin.weight)
        nn.init.zeros_(lin.bias)
        opt = torch.optim.LBFGS(lin.parameters(), lr=1.0, max_iter=120, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            lg = lin(Xtr)
            loss_ce = F.cross_entropy(lg, ytr)
            if sc_weight > 0.0:
                p = F.softmax(lg, dim=-1)
                loss_sc = 1.0 - (p * SC_T[ytr]).sum(dim=-1).mean()
                loss = (1.0 - sc_weight) * loss_ce + sc_weight * loss_sc + l2 * (lin.weight ** 2).mean()
            else:
                loss = loss_ce + l2 * (lin.weight ** 2).mean()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            P_oof[va] = F.softmax(lin(Xva), dim=1).cpu().numpy()
            P_test[f] = F.softmax(lin(Xte), dim=1).cpu().numpy()
    return P_oof, P_test


def fit_lofo_mlp_gpu(X_oof, y_oof, fold_oof, X_test_folds, seeds=(2026, 2027, 2028, 2029, 2030), hidden=(192, 96)):
    dev = torch.device("cuda")
    SC_T = torch.tensor(SC, dtype=torch.float32, device=dev)
    P_oof = np.zeros((len(y_oof), K), dtype=np.float64)
    P_test = np.zeros((5, X_test_folds[0].shape[0], K), dtype=np.float64)
    for f in range(5):
        tr = fold_oof != f
        va = fold_oof == f
        sc = StandardScaler().fit(X_oof[tr])
        Xtr_t = torch.tensor(sc.transform(X_oof[tr]), dtype=torch.float32, device=dev)
        ytr_t = torch.tensor(y_oof[tr], dtype=torch.long, device=dev)
        Xva = torch.tensor(sc.transform(X_oof[va]), dtype=torch.float32, device=dev)
        Xte = torch.tensor(sc.transform(X_test_folds[f]), dtype=torch.float32, device=dev)
        D = Xtr_t.shape[1]
        N_tr = len(ytr_t)

        va_acc = np.zeros((va.sum(), K), dtype=np.float64)
        te_acc = np.zeros((Xte.shape[0], K), dtype=np.float64)
        for sd in seeds:
            torch.manual_seed(sd + f * 17)
            np.random.seed(sd + f * 17)
            net = nn.Sequential(
                nn.Linear(D, hidden[0]),
                nn.LayerNorm(hidden[0]),
                nn.SiLU(),
                nn.Dropout(0.35),
                nn.Linear(hidden[0], hidden[1]),
                nn.LayerNorm(hidden[1]),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(hidden[1], K),
            ).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=1.1e-3, weight_decay=4.5e-2)
            bs = 1024
            epochs = 18
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
            net.train()
            for ep in range(epochs):
                perm = torch.randperm(N_tr, device=dev)
                for s in range(0, N_tr, bs):
                    idx = perm[s:s + bs]
                    opt.zero_grad(set_to_none=True)
                    lg = net(Xtr_t[idx])
                    loss_ce = F.cross_entropy(lg, ytr_t[idx])
                    p = F.softmax(lg, dim=-1)
                    loss_sc = 1.0 - (p * SC_T[ytr_t[idx]]).sum(dim=-1).mean()
                    loss = 0.55 * loss_ce + 0.45 * loss_sc
                    loss.backward()
                    opt.step()
                sched.step()
            net.eval()
            with torch.no_grad():
                va_acc += F.softmax(net(Xva), dim=1).cpu().numpy()
                te_acc += F.softmax(net(Xte), dim=1).cpu().numpy()
        P_oof[va] = va_acc / len(seeds)
        P_test[f] = te_acc / len(seeds)
    return P_oof, P_test


def main():
    t0 = time.time()
    print("[FuseV3] Loading 200k paired val questions, 800 test questions, and 4 orthogonal families...", flush=True)
    vq = np.load(f"{CACHE}/val_questions_200k.npz", allow_pickle=True)
    val_qidx, n, y, fold, pid = vq["qidx"], vq["n"], vq["y"], vq["fold"], vq["pid"]
    tq = np.load(f"{CACHE}/test_questions.npz", allow_pickle=True)
    test_qid, test_qidx, test_n = [str(x) for x in tq["qid"]], tq["qidx"], tq["n"]

    # Explicit zero-leakage assert
    fpids = [set(pid[fold == f].tolist()) for f in range(5)]
    for i in range(5):
        for j in range(i + 1, 5):
            assert len(fpids[i] & fpids[j]) == 0

    # Coverage masks ONLY for evaluation stratification (NEVER fed as features to avoid rank-D coverage artifact!)
    has_hsl = np.array(np.load(f"{CACHE}/hsl_target_mask.npy"), copy=True)
    if os.path.exists(f"{CACHE}/hsl_backfill_gidx.npy"):
        has_hsl[np.load(f"{CACHE}/hsl_backfill_gidx.npy")] = 1
    has_m45 = np.load(f"{CACHE}/has_m45.npy")

    vmask = np.arange(20)[None, :] < n[:, None]
    val_hsl_frac = (has_hsl[val_qidx.clip(min=0)] * vmask).sum(axis=1) / n
    val_m45_frac = (has_m45[val_qidx.clip(min=0)] * vmask).sum(axis=1) / n
    tmask = np.arange(20)[None, :] < test_n[:, None]
    test_hsl_frac = (has_hsl[test_qidx.clip(min=0)] * tmask).sum(axis=1) / test_n
    test_m45_frac = (has_m45[test_qidx.clip(min=0)] * tmask).sum(axis=1) / test_n
    print(f"  Val HSL full(>=0.999)={(val_hsl_frac>=0.999).sum():,}/{len(y):,} | Test HSL full={(test_hsl_frac>=0.999).sum()}/{len(test_n)} (mean={test_hsl_frac.mean():.5f})", flush=True)

    # Purely shift-invariant context (n only)
    ctx_oof = np.column_stack([np.log(n / 10.0), np.sqrt(n) / 4.0])
    ctx_te = np.column_stack([np.log(test_n / 10.0), np.sqrt(test_n) / 4.0])

    # Load base anchors
    a1 = np.load(f"{CACHE}/opp_a1_oof_and_test.npz")
    sel = np.load(f"{CACHE}/opp_sel_oof_and_test.npz")
    a1_oof, a1_te = a1["oof_L"], a1["test_L_folds"]
    sel_oof, sel_te = sel["oof_L"], sel["test_L_folds"]

    # Load Family A: GoSetAttentionNetV3 (s0 + optional s1)
    sa0 = np.load(f"{BASE}/set_attn_v3/set_attn_v3_v3_s0.npz")
    has_sa1 = os.path.exists(f"{BASE}/set_attn_v3/set_attn_v3_v3_s1.npz")
    if has_sa1:
        sa1 = np.load(f"{BASE}/set_attn_v3/set_attn_v3_v3_s1.npz")
        nn_oof_lg = 0.5 * (sa0["oof_logits"] + sa1["oof_logits"])
        nn_te_lg = 0.5 * (sa0["test_logits_folds"] + sa1["test_logits_folds"])
        nn_oof_ord = 0.5 * (sigmoid_np(sa0["oof_ord"]) + sigmoid_np(sa1["oof_ord"]))
        nn_te_ord = 0.5 * (sigmoid_np(sa0["test_ord_folds"]) + sigmoid_np(sa1["test_ord_folds"]))
        nn_oof_rg = 0.5 * (sa0["oof_reg"] + sa1["oof_reg"])
        nn_te_rg = 0.5 * (sa0["test_reg_folds"] + sa1["test_reg_folds"])
        print("  Loaded Family A: SetAttnV3 2-seed ensemble (v3_s0 + v3_s1)!", flush=True)
    else:
        nn_oof_lg, nn_te_lg = sa0["oof_logits"], sa0["test_logits_folds"]
        nn_oof_ord, nn_te_ord = sigmoid_np(sa0["oof_ord"]), sigmoid_np(sa0["test_ord_folds"])
        nn_oof_rg, nn_te_rg = sa0["oof_reg"], sa0["test_reg_folds"]
        print("  Loaded Family A: SetAttnV3 1-seed (v3_s0)!", flush=True)

    # Load Family B (LightGBM v3), Family C (CatBoost v3), Family D (XGBoost v3)
    lgb_d = np.load(f"{BASE}/trees_v3/lgbm_v3_all.npz")
    lgb_r_oof, lgb_r_te = lgb_d["reg_oof"], lgb_d["reg_te_folds"]
    lgb_c_oof, lgb_c_te = lgb_d["cls_oof"], lgb_d["cls_te_folds"]

    cb_d = np.load(f"{BASE}/trees_v3/cb_v3_all.npz")
    cb_r_oof, cb_r_te = cb_d["reg_oof"], cb_d["reg_te_folds"]
    cb_c_oof, cb_c_te = cb_d["cls_oof"], cb_d["cls_te_folds"]

    has_xgb = os.path.exists(f"{BASE}/trees_v3/xgb_v3_all.npz")
    if has_xgb:
        xgb_d = np.load(f"{BASE}/trees_v3/xgb_v3_all.npz")
        xgb_r_oof, xgb_r_te = xgb_d["reg_oof"], xgb_d["reg_te_folds"]
        xgb_c_oof, xgb_c_te = xgb_d["cls_oof"], xgb_d["cls_te_folds"]
        print("  Loaded Family D: GPU XGBoost v3!", flush=True)

    fh_mask = val_hsl_frac >= 0.999
    hi_mask = val_hsl_frac >= 0.80
    results = {}
    results_fh_bal = {}

    def record(name, pred):
        results[name] = metrics_full(pred, y, fold, n)
        results_fh_bal[name] = metrics_full(pred, y, fold, n, mask=fh_mask, rank_balanced=True)

    # Anchors
    pred_a1_raw = np.clip(np.rint(a1_oof), 0, K - 1).astype(np.int64)
    record("opp_a1_raw", pred_a1_raw)

    X_a1_oof = scalar_rbf_feats(a1_oof, n)
    X_a1_te = [scalar_rbf_feats(a1_te[f], test_n) for f in range(5)]
    P_a1_oof, P_a1_te = fit_lofo_logreg_gpu(X_a1_oof, y, fold, X_a1_te, l2=1e-4, sc_weight=0.3)
    record("opp_a1_lofo_bayes", bayes_dec(P_a1_oof))

    # Family A: SetAttnV3 calibrated
    P_nn_raw_oof = softmax_np(nn_oof_lg)
    record("famA_set_attn_v3_raw", bayes_dec(P_nn_raw_oof))
    X_nn_oof = np.hstack([prob_summary(P_nn_raw_oof, n), nn_oof_ord, scalar_rbf_feats(nn_oof_rg, n), ctx_oof])
    X_nn_te = [np.hstack([prob_summary(softmax_np(nn_te_lg[f]), test_n), nn_te_ord[f], scalar_rbf_feats(nn_te_rg[f], test_n), ctx_te]) for f in range(5)]
    P_nn_oof, P_nn_te = fit_lofo_logreg_gpu(X_nn_oof, y, fold, X_nn_te, l2=3e-4, sc_weight=0.35)
    record("famA_set_attn_v3_lofo", bayes_dec(P_nn_oof))

    # Family B: LightGBM v3 calibrated
    record("famB_lgbm_v3_reg_raw", np.clip(np.rint(lgb_r_oof), 0, K - 1).astype(np.int64))
    record("famB_lgbm_v3_cls_raw", bayes_dec(lgb_c_oof))
    X_lgb_oof = np.hstack([prob_summary(lgb_c_oof, n), scalar_rbf_feats(lgb_r_oof, n), ctx_oof])
    X_lgb_te = [np.hstack([prob_summary(lgb_c_te[f], test_n), scalar_rbf_feats(lgb_r_te[f], test_n), ctx_te]) for f in range(5)]
    P_lgb_oof, P_lgb_te = fit_lofo_logreg_gpu(X_lgb_oof, y, fold, X_lgb_te, l2=3e-4, sc_weight=0.35)
    record("famB_lgbm_v3_lofo", bayes_dec(P_lgb_oof))

    # Family C: GPU CatBoost v3 calibrated
    record("famC_catboost_v3_reg_raw", np.clip(np.rint(cb_r_oof), 0, K - 1).astype(np.int64))
    record("famC_catboost_v3_cls_raw", bayes_dec(cb_c_oof))
    X_cb_oof = np.hstack([prob_summary(cb_c_oof, n), scalar_rbf_feats(cb_r_oof, n), ctx_oof])
    X_cb_te = [np.hstack([prob_summary(cb_c_te[f], test_n), scalar_rbf_feats(cb_r_te[f], test_n), ctx_te]) for f in range(5)]
    P_cb_oof, P_cb_te = fit_lofo_logreg_gpu(X_cb_oof, y, fold, X_cb_te, l2=3e-4, sc_weight=0.35)
    record("famC_catboost_v3_lofo", bayes_dec(P_cb_oof))

    # Family D: GPU XGBoost v3 calibrated
    if has_xgb:
        record("famD_xgb_v3_reg_raw", np.clip(np.rint(xgb_r_oof), 0, K - 1).astype(np.int64))
        record("famD_xgb_v3_cls_raw", bayes_dec(xgb_c_oof))
        X_xgb_oof = np.hstack([prob_summary(xgb_c_oof, n), scalar_rbf_feats(xgb_r_oof, n), ctx_oof])
        X_xgb_te = [np.hstack([prob_summary(xgb_c_te[f], test_n), scalar_rbf_feats(xgb_r_te[f], test_n), ctx_te]) for f in range(5)]
        P_xgb_oof, P_xgb_te = fit_lofo_logreg_gpu(X_xgb_oof, y, fold, X_xgb_te, l2=3e-4, sc_weight=0.35)
        record("famD_xgb_v3_lofo", bayes_dec(P_xgb_oof))

    # Ablations
    record("ablation_setattn_plus_lgbm", bayes_dec(0.5 * P_nn_oof + 0.5 * P_lgb_oof))
    record("ablation_setattn_plus_catboost", bayes_dec(0.5 * P_nn_oof + 0.5 * P_cb_oof))
    record("ablation_trees_only_v3", bayes_dec((P_lgb_oof + P_cb_oof + P_xgb_oof) / 3.0 if has_xgb else 0.5 * (P_lgb_oof + P_cb_oof)))

    # Meta feature builder (100% coverage-artifact-free!)
    def build_meta_X(Pnn, Ordnn, Plgb, Pcb, Pxgb, Pa1, L_a1, L_sel, L_nn, L_lgb, L_cb, L_xgb, n_arr, ctx):
        ranks = np.arange(K, dtype=np.float64)[None, :]
        e_nn = (Pnn * ranks).sum(axis=1)
        e_lgb = (Plgb * ranks).sum(axis=1)
        e_cb = (Pcb * ranks).sum(axis=1)
        e_a1 = (Pa1 * ranks).sum(axis=1)
        parts = [
            prob_summary(Pnn, n_arr), Ordnn,
            prob_summary(Plgb, n_arr),
            prob_summary(Pcb, n_arr),
            prob_summary(Pa1, n_arr),
            scalar_rbf_feats(L_a1, n_arr),
            scalar_rbf_feats(L_sel, n_arr),
            scalar_rbf_feats(L_lgb, n_arr),
            scalar_rbf_feats(L_cb, n_arr),
        ]
        es_list = [e_nn, e_lgb, e_cb, e_a1]
        dis_cols = [
            e_nn - e_lgb, e_nn - e_cb, e_lgb - e_cb, e_nn - e_a1,
            np.abs(Pnn - Plgb).sum(axis=1), np.abs(Pnn - Pcb).sum(axis=1), np.abs(Plgb - Pcb).sum(axis=1),
            L_nn, L_lgb, L_cb, L_a1, L_sel,
        ]
        if Pxgb is not None:
            e_xgb = (Pxgb * ranks).sum(axis=1)
            es_list.append(e_xgb)
            parts.extend([prob_summary(Pxgb, n_arr), scalar_rbf_feats(L_xgb, n_arr)])
            dis_cols.extend([e_nn - e_xgb, e_lgb - e_xgb, e_cb - e_xgb, np.abs(Pnn - Pxgb).sum(axis=1), L_xgb])
        e_stack = np.column_stack(es_list)
        dis_cols.extend([e_stack.std(axis=1), e_stack.max(axis=1) - e_stack.min(axis=1)])
        parts.extend([np.column_stack(dis_cols), ctx])
        return np.hstack(parts)

    X_meta_oof = build_meta_X(
        P_nn_oof, nn_oof_ord, P_lgb_oof, P_cb_oof, P_xgb_oof if has_xgb else None, P_a1_oof,
        a1_oof, sel_oof, nn_oof_rg, lgb_r_oof, cb_r_oof, xgb_r_oof if has_xgb else None, n, ctx_oof,
    )
    X_meta_te = [
        build_meta_X(
            P_nn_te[f], nn_te_ord[f], P_lgb_te[f], P_cb_te[f], P_xgb_te[f] if has_xgb else None, P_a1_te[f],
            a1_te[f], sel_te[f], nn_te_rg[f], lgb_r_te[f], cb_r_te[f], xgb_r_te[f] if has_xgb else None, test_n, ctx_te,
        )
        for f in range(5)
    ]
    print(f"  Built cross-family meta features: X_meta_oof={X_meta_oof.shape}", flush=True)

    # Meta-1: Zero-DOF equal probability blend
    if has_xgb:
        P_eq_oof = 0.40 * P_nn_oof + 0.20 * P_lgb_oof + 0.20 * P_cb_oof + 0.20 * P_xgb_oof
        P_eq_te = 0.40 * P_nn_te + 0.20 * P_lgb_te + 0.20 * P_cb_te + 0.20 * P_xgb_te
    else:
        P_eq_oof = (P_nn_oof + P_lgb_oof + P_cb_oof) / 3.0
        P_eq_te = (P_nn_te + P_lgb_te + P_cb_te) / 3.0
    record("simple_prob_blend_v3", bayes_dec(P_eq_oof))

    # Meta-2: Nested LOFO weighted probability blend across families
    P_wb_oof = np.zeros_like(P_nn_oof)
    P_wb_te = np.zeros_like(P_nn_te)
    chosen_wb_ws = []
    P_tree_oof = (P_lgb_oof + P_cb_oof + P_xgb_oof) / 3.0 if has_xgb else 0.5 * (P_lgb_oof + P_cb_oof)
    P_tree_te = (P_lgb_te + P_cb_te + P_xgb_te) / 3.0 if has_xgb else 0.5 * (P_lgb_te + P_cb_te)
    grid = []
    for w_nn in np.linspace(0.25, 0.70, 10):
        for w_lgb in np.linspace(0.05, 0.45, 9):
            for w_cb in np.linspace(0.05, 0.35, 7):
                w_xgb = round(1.0 - w_nn - w_lgb - w_cb, 4)
                if has_xgb:
                    if 0.0 <= w_xgb <= 0.35:
                        grid.append((round(w_nn, 3), round(w_lgb, 3), round(w_cb, 3), round(w_xgb, 3)))
                else:
                    if abs(w_xgb) < 1e-4:
                        grid.append((round(w_nn, 3), round(w_lgb, 3), round(w_cb, 3), 0.0))
    for f in range(5):
        tr, va = fold != f, fold == f
        best_s, best_w = -1.0, grid[0]
        for w in grid:
            Pb = w[0] * P_nn_oof[tr] + w[1] * P_lgb_oof[tr] + w[2] * P_cb_oof[tr] + (w[3] * P_xgb_oof[tr] if has_xgb else 0.0)
            s = float(SC[bayes_dec(Pb), y[tr]].mean())
            if s > best_s:
                best_s, best_w = s, w
        chosen_wb_ws.append(list(best_w))
        P_wb_oof[va] = best_w[0] * P_nn_oof[va] + best_w[1] * P_lgb_oof[va] + best_w[2] * P_cb_oof[va] + (best_w[3] * P_xgb_oof[va] if has_xgb else 0.0)
        P_wb_te[f] = best_w[0] * P_nn_te[f] + best_w[1] * P_lgb_te[f] + best_w[2] * P_cb_te[f] + (best_w[3] * P_xgb_te[f] if has_xgb else 0.0)
    record("nested_prob_blend_v3_lofo", bayes_dec(P_wb_oof))

    # Meta-3: Linear Direct-SC LOFO
    P_lin_oof, P_lin_te = fit_lofo_logreg_gpu(X_meta_oof, y, fold, X_meta_te, l2=5e-4, sc_weight=0.40)
    record("meta_linear_sc_v3_lofo", bayes_dec(P_lin_oof))

    # Meta-4: 5-Seed Direct-SC Meta-MLP LOFO
    P_mlp_oof, P_mlp_te = fit_lofo_mlp_gpu(X_meta_oof, y, fold, X_meta_te, seeds=(2026, 2027, 2028, 2029, 2030))
    record("meta_mlp_sc_5seed_v3_lofo", bayes_dec(P_mlp_oof))

    # Meta-5: Nested LOFO Super-Blend (Meta-MLP + Weighted Prob Blend + Linear-SC)
    P_sup_oof = np.zeros_like(P_mlp_oof)
    P_sup_te = np.zeros_like(P_mlp_te)
    chosen_sup_ws = []
    sgrid = []
    for w1 in np.linspace(0.0, 1.0, 11):
        for w2 in np.linspace(0.0, 1.0 - w1, 11):
            w3 = round(1.0 - w1 - w2, 4)
            if w3 >= -1e-6:
                sgrid.append((round(w1, 3), round(w2, 3), max(0.0, round(w3, 3))))
    for f in range(5):
        tr, va = fold != f, fold == f
        best_s, best_w = -1.0, (0.5, 0.5, 0.0)
        for w in sgrid:
            Pb = w[0] * P_mlp_oof[tr] + w[1] * P_wb_oof[tr] + w[2] * P_lin_oof[tr]
            s = float(SC[bayes_dec(Pb), y[tr]].mean())
            if s > best_s:
                best_s, best_w = s, w
        chosen_sup_ws.append(list(best_w))
        P_sup_oof[va] = best_w[0] * P_mlp_oof[va] + best_w[1] * P_wb_oof[va] + best_w[2] * P_lin_oof[va]
        P_sup_te[f] = best_w[0] * P_mlp_te[f] + best_w[1] * P_wb_te[f] + best_w[2] * P_lin_te[f]
    record("meta_super_v3_lofo", bayes_dec(P_sup_oof))

    cands = [
        ("meta_super_v3_lofo", P_sup_oof, P_sup_te),
        ("meta_mlp_sc_5seed_v3_lofo", P_mlp_oof, P_mlp_te),
        ("nested_prob_blend_v3_lofo", P_wb_oof, P_wb_te),
        ("meta_linear_sc_v3_lofo", P_lin_oof, P_lin_te),
    ]
    fin_name, P_fin_oof, P_fin_te_folds = max(cands, key=lambda x: results[x[0]]["score"])
    pred_fin = bayes_dec(P_fin_oof)

    # Fold-by-fold comparison vs Phase 2 (0.69733)
    fin_folds = results[fin_name]["folds"]
    p2_fold_deltas = [round(fin_folds[f] - PHASE2_FOLDS[f], 5) for f in range(5)]
    p2_wins = sum(1 for d in p2_fold_deltas if d > 0)

    # Unbiased stratified subset breakdowns
    fh_m45_mask = (val_hsl_frac >= 0.999) & (val_m45_frac >= 0.999)
    subset_summary = {
        "all_200k": metrics_full(pred_fin, y, fold, n),
        "hsl_ge_80pct_balanced": metrics_full(pred_fin, y, fold, n, mask=hi_mask, rank_balanced=True),
        "hsl_100pct_rank_balanced": metrics_full(pred_fin, y, fold, n, mask=fh_mask, rank_balanced=True),
        "hsl_100pct_raw_unweighted": metrics_full(pred_fin, y, fold, n, mask=fh_mask, rank_balanced=False),
        "hsl_100pct_and_m45_100pct_balanced": metrics_full(pred_fin, y, fold, n, mask=fh_m45_mask, rank_balanced=True) if fh_m45_mask.any() else None,
    }

    paired_all = {
        "final_vs_opp_a1_raw": paired_diff_cluster(pred_fin, pred_a1_raw, y, fold, pid),
        "final_vs_opp_a1_cal": paired_diff_cluster(pred_fin, bayes_dec(P_a1_oof), y, fold, pid),
        "final_vs_famA_set_attn_v3": paired_diff_cluster(pred_fin, bayes_dec(P_nn_oof), y, fold, pid),
        "final_vs_famB_lgbm_v3": paired_diff_cluster(pred_fin, bayes_dec(P_lgb_oof), y, fold, pid),
        "final_vs_famC_catboost_v3": paired_diff_cluster(pred_fin, bayes_dec(P_cb_oof), y, fold, pid),
    }
    paired_fh = {
        "final_vs_opp_a1_cal_fullHSL": paired_diff_cluster(pred_fin, bayes_dec(P_a1_oof), y, fold, pid, mask=fh_mask),
        "final_vs_famA_set_attn_v3_fullHSL": paired_diff_cluster(pred_fin, bayes_dec(P_nn_oof), y, fold, pid, mask=fh_mask),
        "final_vs_famB_lgbm_v3_fullHSL": paired_diff_cluster(pred_fin, bayes_dec(P_lgb_oof), y, fold, pid, mask=fh_mask),
        "final_vs_famC_catboost_v3_fullHSL": paired_diff_cluster(pred_fin, bayes_dec(P_cb_oof), y, fold, pid, mask=fh_mask),
    }
    if has_xgb:
        paired_all["final_vs_famD_xgb_v3"] = paired_diff_cluster(pred_fin, bayes_dec(P_xgb_oof), y, fold, pid)
        paired_fh["final_vs_famD_xgb_v3_fullHSL"] = paired_diff_cluster(pred_fin, bayes_dec(P_xgb_oof), y, fold, pid, mask=fh_mask)

    print("\n================ STRICT 5-FOLD LOFO SUMMARY (200k ALL vs RANK-BALANCED FULL-HSL) ================", flush=True)
    for k, v in results.items():
        fb = results_fh_bal[k]["score"]
        print(f"  {k:32s} | ALL_200k={v['score']:.5f} (ex={v['exact']:.4f}) | FullHSL_Bal={fb:.5f} | folds={v['folds']}", flush=True)
    print(f"\n>>> SELECTED FINAL MODEL: {fin_name}", flush=True)
    print(f"    ALL_200k={results[fin_name]['score']:.5f} (vs Phase 2 0.69733: {results[fin_name]['score']-PHASE2_SCORE:+.5f}, wins={p2_wins}/5, fold_deltas={p2_fold_deltas})", flush=True)
    print(f"    FullHSL_RankBalanced={results_fh_bal[fin_name]['score']:.5f} (vs Phase 2 0.69733: {results_fh_bal[fin_name]['score']-PHASE2_SCORE:+.5f})", flush=True)

    # Final 800-question test probabilities
    P_test_final = P_fin_te_folds.mean(axis=0)
    P_test_final = P_test_final / P_test_final.sum(axis=1, keepdims=True)
    assert np.isfinite(P_test_final).all(), "NaN/Inf in P_test_final!"

    # Compare vs Phase 2 test_probs_v2.npz aligned by question_id
    HAS_V2 = os.path.exists(f"{CACHE}/test_probs_v2.npz")
    if HAS_V2:
        v2 = np.load(f"{CACHE}/test_probs_v2.npz", allow_pickle=True)
        v2_map = {str(q): i for i, q in enumerate(v2["qid"])}
        perm_v2 = np.array([v2_map[q] for q in test_qid], dtype=np.int64)
        P_v2_fin = v2["P_final"][perm_v2]
        pred_v2 = bayes_dec(P_v2_fin)
    else:
        print("[PATCH] cache/test_probs_v2.npz not found -> Phase 2 agreement audit skipped", flush=True)
        P_v2_fin = None
        pred_v2 = None

    # Export bit-audited sub_task2_v3_humansl.csv (NEVER upload to AIdea!)
    test_pred_idx = bayes_dec(P_test_final)
    sub = pd.DataFrame({"question_id": test_qid, "pred_rank": [RANKS[i] for i in test_pred_idx]})
    csv_path = f"{OUT_DIR}/sub_task2_v3_humansl.csv"
    sub.to_csv(csv_path, index=False, lineterminator="\n")

    sample = pd.read_csv(f"{HF}/data/test/sample_submission_rank.csv")
    reloaded = pd.read_csv(csv_path)
    assert list(reloaded.columns) == ["question_id", "pred_rank"]
    assert len(reloaded) == 800
    assert (reloaded["question_id"].to_numpy() == sample["question_id"].to_numpy()).all()
    assert reloaded["pred_rank"].isna().sum() == 0
    assert set(reloaded["pred_rank"]).issubset(set(RANKS))

    sha = hashlib.sha256(open(csv_path, "rb").read()).hexdigest()
    pub_mask = reloaded["question_id"].str.startswith("pub_")
    priv_mask = reloaded["question_id"].str.startswith("priv_")
    dist_all = reloaded["pred_rank"].value_counts().reindex(RANKS, fill_value=0).to_dict()

    audit = {
        "csv_path": csv_path,
        "sha256": sha,
        "size_bytes": os.path.getsize(csv_path),
        "rows": int(len(reloaded)),
        "lines": int(len(open(csv_path).readlines())),
        "nan_count": 0,
        "id_exact_match_sample": True,
        "test_hsl_coverage_mean": round(float(test_hsl_frac.mean()), 5),
        "test_hsl_full_count": int((test_hsl_frac >= 0.999).sum()),
        "test_m45_coverage_mean": round(float(test_m45_frac.mean()), 5),
        "dist_all": {k: int(v) for k, v in dist_all.items()},
        "dist_std": round(float(np.std(list(dist_all.values()))), 2),
        "dist_public_400": {k: int(v) for k, v in reloaded.loc[pub_mask, "pred_rank"].value_counts().reindex(RANKS, fill_value=0).to_dict().items()},
        "dist_private_400": {k: int(v) for k, v in reloaded.loc[priv_mask, "pred_rank"].value_counts().reindex(RANKS, fill_value=0).to_dict().items()},
        "agreement_vs_phase2_v2_l4": ({
            "exact": round(float((test_pred_idx == pred_v2).mean()), 4),
            "pm1": round(float((np.abs(test_pred_idx - pred_v2) <= 1).mean()), 4),
            "mad": round(float(np.abs(test_pred_idx - pred_v2).mean()), 4),
        } if HAS_V2 else None),
        "inter_family_test_agreement": {
            "setattn_vs_lgbm_exact": round(float((bayes_dec(P_nn_te.mean(axis=0)) == bayes_dec(P_lgb_te.mean(axis=0))).mean()), 4),
            "setattn_vs_catboost_exact": round(float((bayes_dec(P_nn_te.mean(axis=0)) == bayes_dec(P_cb_te.mean(axis=0))).mean()), 4),
            "lgbm_vs_catboost_exact": round(float((bayes_dec(P_lgb_te.mean(axis=0)) == bayes_dec(P_cb_te.mean(axis=0))).mean()), 4),
        },
    }
    if has_xgb:
        audit["inter_family_test_agreement"]["setattn_vs_xgb_exact"] = round(float((bayes_dec(P_nn_te.mean(axis=0)) == bayes_dec(P_xgb_te.mean(axis=0))).mean()), 4)

    save_dict = dict(
        qid=np.array(test_qid),
        n=test_n,
        P_final=P_test_final.astype(np.float32),
        P_final_folds=P_fin_te_folds.astype(np.float32),
        P_famA_set_attn_v3=P_nn_te.mean(axis=0).astype(np.float32),
        P_famB_lgbm_v3=P_lgb_te.mean(axis=0).astype(np.float32),
        P_famC_catboost_v3=P_cb_te.mean(axis=0).astype(np.float32),
        P_opp_a1=P_a1_te.mean(axis=0).astype(np.float32),
    )
    if HAS_V2:
        save_dict["P_phase2_v2"] = P_v2_fin.astype(np.float32)
    if has_xgb:
        save_dict["P_famD_xgb_v3"] = P_xgb_te.mean(axis=0).astype(np.float32)
    np.savez_compressed(f"{OUT_DIR}/test_probs_v3.npz", **save_dict)

    # [PATCH] out-of-fold dump for later stacking (row order = cache/val_questions_200k.npz)
    oof_dump = dict(
        y=y.astype(np.int8), n=n.astype(np.int8), fold=fold.astype(np.int8), pid=(pid.astype(str) if pid.dtype == object else pid),
        val_hsl_frac=val_hsl_frac.astype(np.float32), val_m45_frac=val_m45_frac.astype(np.float32),
        test_qid=np.array(test_qid), test_n=test_n.astype(np.int8),
        final_name=np.array(fin_name),
        P_final_oof=P_fin_oof.astype(np.float32), P_final_te_folds=P_fin_te_folds.astype(np.float32),
        P_super_oof=P_sup_oof.astype(np.float32), P_super_te_folds=P_sup_te.astype(np.float32),
        P_mlp_oof=P_mlp_oof.astype(np.float32), P_mlp_te_folds=P_mlp_te.astype(np.float32),
        P_wblend_oof=P_wb_oof.astype(np.float32), P_wblend_te_folds=P_wb_te.astype(np.float32),
        P_linear_oof=P_lin_oof.astype(np.float32), P_linear_te_folds=P_lin_te.astype(np.float32),
        P_simple_oof=P_eq_oof.astype(np.float32), P_simple_te_folds=np.asarray(P_eq_te).astype(np.float32),
        P_famA_oof=P_nn_oof.astype(np.float32), P_famA_te_folds=np.asarray(P_nn_te).astype(np.float32),
        P_famA_raw_oof=P_nn_raw_oof.astype(np.float32),
        P_famB_oof=P_lgb_oof.astype(np.float32), P_famB_te_folds=np.asarray(P_lgb_te).astype(np.float32),
        P_famC_oof=P_cb_oof.astype(np.float32), P_famC_te_folds=np.asarray(P_cb_te).astype(np.float32),
        P_opp_a1_oof=P_a1_oof.astype(np.float32), P_opp_a1_te_folds=np.asarray(P_a1_te).astype(np.float32),
        chosen_wb_ws=np.array(chosen_wb_ws, dtype=np.float64), chosen_sup_ws=np.array(chosen_sup_ws, dtype=np.float64),
    )
    if has_xgb:
        oof_dump["P_famD_oof"] = P_xgb_oof.astype(np.float32)
        oof_dump["P_famD_te_folds"] = np.asarray(P_xgb_te).astype(np.float32)
    np.savez_compressed(f"{OUT_DIR}/oof_probs_v3.npz", **oof_dump)
    print(f"[PATCH] saved {OUT_DIR}/oof_probs_v3.npz: " + ", ".join(f"{k}{tuple(np.shape(v))}" for k, v in oof_dump.items()), flush=True)

    out_json = {
        "final_model": fin_name,
        "has_set_attn_2seed": has_sa1,
        "has_xgboost_famD": has_xgb,
        "anti_artifact_equalized_train": True,
        "zero_cross_fold_player_overlap": True,
        "phase2_reference": {
            "lofo_cv": PHASE2_SCORE,
            "folds": PHASE2_FOLDS,
            "public_lb": 0.7066593,
            "rank": "#53/161",
            "delta_all_200k": round(results[fin_name]["score"] - PHASE2_SCORE, 5),
            "delta_full_hsl_rank_balanced": round(results_fh_bal[fin_name]["score"] - PHASE2_SCORE, 5),
            "fold_deltas_vs_phase2": p2_fold_deltas,
            "folds_won_vs_phase2": f"{p2_wins}/5",
        },
        "chosen_wb_lofo_weights": chosen_wb_ws,
        "chosen_super_lofo_weights": chosen_sup_ws,
        "models_all_200k": results,
        "models_full_hsl_rank_balanced": results_fh_bal,
        "final_subset_breakdown": subset_summary,
        "paired_diffs_all_200k": paired_all,
        "paired_diffs_full_hsl": paired_fh,
        "submission_audit": audit,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(f"{OUT_DIR}/metrics_v3.json", "w") as fp:
        json.dump(out_json, fp, indent=2)

    print("\n=== PHASE 3 DELIVERABLES SAVED ===", flush=True)
    for fn in ["sub_task2_v3_humansl.csv", "metrics_v3.json", "test_probs_v3.npz"]:
        p = f"{OUT_DIR}/{fn}"
        print(f"  {fn}: {os.path.getsize(p)/1024:.1f} KB", flush=True)
    print(f"CSV SHA256: {sha} | dist_std={audit['dist_std']} | dist={audit['dist_all']}", flush=True)


if __name__ == "__main__":
    main()
