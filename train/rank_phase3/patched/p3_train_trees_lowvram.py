"""Task 2 Phase 3 — Family B (5-fold LightGBM MultiClass + L2) & Family C (5-fold GPU CatBoost MultiClass + RMSE).
Uses GPU-accelerated masked set aggregation builder over:
  - HumanSL10 target 408-dim rich features (mean + std on 80 key curve/skill cols + nply-weighted mean on 60 cols + coverage frac/cnt)
  - Target f35 + SE (879-dim mean + key std + nply-weighted mean)
  - Opponent f35 (805-dim mean + key std)
  - Per-game (tgt_f35 - opp_f35) difference (805-dim mean + key nply-weighted mean)
  - Extra10 strong teachers m45 (230-dim mean + coverage frac)
  - Cross-modal HumanSL-vs-Opponent-LZ calibrated skill interactions (target HumanSL expected skill vs opponent LZ skill!)
Strict 5-fold player-disjoint CV with explicit 0/10 overlap assert and strict 10% inner player-disjoint ES split.
"""
import os
import gc
import json
import time
import math
import argparse
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor

BASE = os.environ["T2P3_BASE"]  # Phase 3 work dir (was a fixed temp dir); set by scripts/04_phase3.sh
HF = f"{BASE}/hf"
CACHE = f"{BASE}/cache"
OUT_DIR = f"{BASE}/trees_v3"
os.makedirs(OUT_DIR, exist_ok=True)

K = 10
NS = [5, 10, 15, 20]
SC_NP = np.zeros((K, K), dtype=np.float64)
for i in range(K):
    SC_NP[i, i] = 1.0
    if i > 0:
        SC_NP[i, i - 1] = math.exp(-1.0)
    if i < K - 1:
        SC_NP[i, i + 1] = math.exp(-1.0)


def build_groups(meta_df: pd.DataFrame, pid_set: set, has_hsl_arr: np.ndarray):
    sub = meta_df[(meta_df["split"] == "train") & (meta_df["player_id"].isin(pid_set))]
    groups_all = {r: [] for r in range(K)}
    groups_hsl = {r: [] for r in range(K)}
    for (r, pid, col), gdf in sub.groupby(["rank_idx", "player_id", "color"], sort=False):
        gidxs = gdf["gidx"].to_numpy(dtype=np.int32)
        if len(gidxs) >= 5:
            groups_all[int(r)].append(gidxs)
            g_h = gidxs[has_hsl_arr[gidxs] == 1]
            if len(g_h) >= 5:
                groups_hsl[int(r)].append(g_h)
    return groups_all, groups_hsl


def sample_questions(groups_all: dict, groups_hsl: dict, total_q: int, hsl_pure_ratio: float, rng: np.random.Generator):
    per_cell = total_q // (K * len(NS))
    N_tot = per_cell * K * len(NS)
    qidx = np.zeros((N_tot, 20), dtype=np.int32)
    n_arr = np.zeros(N_tot, dtype=np.int32)
    y_arr = np.zeros(N_tot, dtype=np.int64)
    pos = 0
    for r in range(K):
        g_all = groups_all[r]
        g_hsl = groups_hsl[r]
        for nv in NS:
            n_pure = int(round(per_cell * hsl_pure_ratio))
            n_nat = per_cell - n_pure
            elig_nat = [g for g in g_all if len(g) >= nv] or g_all
            for gi in rng.integers(0, len(elig_nat), size=n_nat):
                g = elig_nat[gi]
                qidx[pos, :nv] = rng.choice(g, size=nv, replace=(len(g) < nv))
                n_arr[pos] = nv; y_arr[pos] = r; pos += 1
            elig_h = [g for g in g_hsl if len(g) >= nv] or g_hsl or elig_nat
            for gi in rng.integers(0, len(elig_h), size=n_pure):
                g = elig_h[gi]
                qidx[pos, :nv] = rng.choice(g, size=nv, replace=(len(g) < nv))
                n_arr[pos] = nv; y_arr[pos] = r; pos += 1
    perm = rng.permutation(N_tot)
    return qidx[perm], n_arr[perm], y_arr[perm]


class GPUMultiModalFeatureBuilder:
    """Fast GPU-accelerated masked set aggregation preserving true NaNs for LGBM & CatBoost."""

    def __init__(self, X_tgt, X_opp, X_hsl, X_m45, X_meta, has_hsl, has_m45, col_names, hsl_cols, device="cuda"):
        self.device = torch.device(device)
        t0 = time.time()
        tgt_cols = col_names["tgt_cols"]

        # Key indices for base f35 + SE
        self.a_idx = [i for i, c in enumerate(tgt_cols) if c.startswith("a_") and c.count("_") == 1]
        self.l_idx = [i for i, c in enumerate(tgt_cols) if c.startswith("la_") and c.count("_") == 1]
        self.se_idx = [i for i, c in enumerate(tgt_cols) if c.startswith("se_")]
        self.se_mean_i = tgt_cols.index("se_mean")
        self.se_bmean_i = tgt_cols.index("se_bmean")
        assert len(self.a_idx) == 35 and len(self.l_idx) == 35 and len(self.se_idx) == 74

        self.key_t_std = self.a_idx + self.l_idx + self.se_idx[:12]  # 82
        self.key_o_std = self.l_idx                                   # 35
        self.key_wmean = self.l_idx + [self.se_mean_i, self.se_bmean_i]  # 37

        # Key indices for HumanSL (408 cols): la(10..19), lr(30..39), top1(40..49), sm(210..219), posteriors/curves(230..290)
        self.hsl_key_idx = (
            list(range(10, 20)) + list(range(30, 50)) + list(range(210, 220)) +
            [i for i, c in enumerate(hsl_cols) if any(k in c for k in ("_ek", "_ent", "parab_peak", "slope", "ms_t10_mean", "ms_t10_wdis", "ms_t05_mean", "9d_m_10k", "5d_m_4k"))]
        )
        self.hsl_key_idx = sorted(set(self.hsl_key_idx))
        self.hsl_ek_idx = hsl_cols.index("hsl_mla_t010_ek")
        self.hsl_pk_idx = hsl_cols.index("hsl_la_parab_peak")
        self.hsl_sl_idx = hsl_cols.index("hsl_la_slope")

        # Keep matrices in float16 on L4 GPU (~4.9 GB VRAM total!)
        self.Xt = torch.from_numpy(np.asarray(X_tgt, dtype=np.float16)).to(self.device)
        self.Xo = torch.from_numpy(np.asarray(X_opp, dtype=np.float16)).to(self.device)
        self.Xh = torch.from_numpy(np.asarray(X_hsl, dtype=np.float16)).to(self.device)
        self.Xm45 = torch.from_numpy(np.asarray(X_m45, dtype=np.float16)).to(self.device)
        self.Xme = torch.from_numpy(np.asarray(X_meta, dtype=np.float32)).to(self.device)
        self.Hh = torch.from_numpy(has_hsl.astype(np.float32)).to(self.device)
        self.Hm = torch.from_numpy(has_m45.astype(np.float32)).to(self.device)

        self.idx_t_std = torch.tensor(self.key_t_std, device=self.device, dtype=torch.long)
        self.idx_o_std = torch.tensor(self.key_o_std, device=self.device, dtype=torch.long)
        self.idx_wmean = torch.tensor(self.key_wmean, device=self.device, dtype=torch.long)
        self.idx_h_key = torch.tensor(self.hsl_key_idx, device=self.device, dtype=torch.long)
        self.idx_l35 = torch.tensor(self.l_idx, device=self.device, dtype=torch.long)

        # Compute total feature dim dynamically on 2 dummy rows
        self.n_feats = self._build_batch(np.zeros((2, 20), dtype=np.int32), np.array([5, 10], dtype=np.int32)).shape[1]
        torch.cuda.synchronize()
        print(f"GPUMultiModalFeatureBuilder ready: {self.n_feats} features in {time.time()-t0:.1f}s (HSL key={len(self.hsl_key_idx)})", flush=True)

    @torch.no_grad()
    def _build_batch(self, qidx_b: np.ndarray, n_b: np.ndarray, hh_override=None) -> torch.Tensor:
        dev = self.device
        qi = torch.from_numpy(qidx_b.clip(min=0)).to(dev, dtype=torch.long)
        nv = torch.from_numpy(n_b).to(dev, dtype=torch.long)
        gmask = (torch.arange(20, device=dev).unsqueeze(0) < nv.unsqueeze(1)).unsqueeze(-1)  # (B,20,1)
        gmf = gmask.squeeze(-1).float()  # (B,20)

        vt = self.Xt[qi].float()     # (B,20,879)
        vo = self.Xo[qi].float()     # (B,20,805)
        vh = self.Xh[qi].float()     # (B,20,408)
        vm45 = self.Xm45[qi].float() # (B,20,230)
        vme = self.Xme[qi]           # (B,20,5): color, hd, nmov, nply, onply
        hh = (self.Hh if hh_override is None else hh_override)[qi] * gmf  # (B,20)
        hm = self.Hm[qi] * gmf       # (B,20)
        nan_v = float("nan")

        def masked_mean(x, m):
            x0 = torch.where(m, x, torch.zeros_like(x))
            c = m.sum(dim=1).float()
            return torch.where(c > 0, x0.sum(dim=1) / c.clamp(min=1.0), torch.full_like(c, nan_v))

        def masked_std(x, m, mu):
            x0 = torch.where(m, x - mu.unsqueeze(1), torch.zeros_like(x))
            c = m.sum(dim=1).float()
            var = (x0 * x0).sum(dim=1) / c.clamp(min=1.0)
            return torch.where(c > 1, torch.sqrt(var.clamp(min=0.0)), torch.full_like(c, nan_v))

        def masked_wmean(x, m, w):
            wm = torch.where(m, w.unsqueeze(-1), torch.zeros_like(x))
            x0 = torch.where(m, x, torch.zeros_like(x))
            ws = wm.sum(dim=1)
            return torch.where(ws > 1e-6, (x0 * wm).sum(dim=1) / ws.clamp(min=1e-6), torch.full_like(ws, nan_v))

        nply = torch.nan_to_num(vme[..., 3], nan=1.0).clamp(min=1.0)

        # 1. Base tgt mean (879) + opp mean (805) + per-game diff mean (805)
        mt = gmask & torch.isfinite(vt)
        mo = gmask & torch.isfinite(vo)
        tgt_mean = masked_mean(vt, mt)
        opp_mean = masked_mean(vo, mo)
        diff = vt[..., :805] - vo
        md = mt[..., :805] & mo
        diff_mean = masked_mean(diff, md)

        # 2. HumanSL mean (408) + key std + key nply-weighted mean + q25/q75 proxy (min/max of key skill)
        mh = gmask & (hh.unsqueeze(-1) > 0.5) & torch.isfinite(vh)
        hsl_mean = masked_mean(vh, mh)
        vh_k = vh.index_select(2, self.idx_h_key)
        mh_k = mh.index_select(2, self.idx_h_key)
        hsl_k_mu = hsl_mean.index_select(1, self.idx_h_key)
        hsl_k_std = masked_std(vh_k, mh_k, hsl_k_mu)
        hsl_k_wmean = masked_wmean(vh_k, mh_k, nply)

        # 3. Extra10 m45 mean (230)
        mm45 = gmask & (hm.unsqueeze(-1) > 0.5) & torch.isfinite(vm45)
        m45_mean = masked_mean(vm45, mm45)

        # 4. Base key std & nply-weighted mean
        t_std = masked_std(vt.index_select(2, self.idx_t_std), mt.index_select(2, self.idx_t_std), tgt_mean.index_select(1, self.idx_t_std))
        o_std = masked_std(vo.index_select(2, self.idx_o_std), mo.index_select(2, self.idx_o_std), opp_mean.index_select(1, self.idx_o_std))
        t_wm = masked_wmean(vt.index_select(2, self.idx_wmean), mt.index_select(2, self.idx_wmean), nply)
        d_wm = masked_wmean(diff.index_select(2, self.idx_l35), md.index_select(2, self.idx_l35), nply)

        # 5. Cross-modal Opponent-Calibrated HumanSL interactions!
        # Compute per-game LZ35 opponent implied rank index (0..34 softmax over opp la_35 -> scaled to 0..9)
        opp_la35 = vo.index_select(2, self.idx_l35)  # (B,20,35)
        opp_la35_ok = mo.index_select(2, self.idx_l35).all(dim=-1)  # (B,20)
        opp_sm = torch.softmax(torch.nan_to_num(opp_la35, nan=-10.0) / 0.15, dim=-1)
        lz_grid = torch.linspace(0.0, 9.0, 35, device=dev).view(1, 1, 35)
        opp_lz_rk = (opp_sm * lz_grid).sum(dim=-1)  # (B,20)

        tgt_la35 = vt.index_select(2, self.idx_l35)
        tgt_sm = torch.softmax(torch.nan_to_num(tgt_la35, nan=-10.0) / 0.15, dim=-1)
        tgt_lz_rk = (tgt_sm * lz_grid).sum(dim=-1)  # (B,20)

        hsl_ek = vh[..., self.hsl_ek_idx]  # (B,20)
        hsl_pk = vh[..., self.hsl_pk_idx]  # (B,20)
        hsl_sl = vh[..., self.hsl_sl_idx]  # (B,20)
        m_ho = (hh > 0.5) & opp_la35_ok & torch.isfinite(hsl_ek)

        # Target HumanSL minus Opponent LZ skill (per-game!), plus Target HumanSL minus Target LZ skill (disagreement!)
        hsl_m_opplz = masked_mean((hsl_ek - opp_lz_rk).unsqueeze(-1), m_ho.unsqueeze(-1))
        hsl_m_opplz_std = masked_std((hsl_ek - opp_lz_rk).unsqueeze(-1), m_ho.unsqueeze(-1), hsl_m_opplz)
        hsl_m_tgtlz = masked_mean((hsl_ek - tgt_lz_rk).unsqueeze(-1), m_ho.unsqueeze(-1))
        hsl_pk_m_opplz = masked_mean((hsl_pk - opp_lz_rk).unsqueeze(-1), m_ho.unsqueeze(-1))
        opplz_mean = masked_mean(opp_lz_rk.unsqueeze(-1), ((gmf > 0.5) & opp_la35_ok).unsqueeze(-1))
        tgtlz_mean = masked_mean(tgt_lz_rk.unsqueeze(-1), ((gmf > 0.5) & mt.index_select(2, self.idx_l35).all(dim=-1)).unsqueeze(-1))

        # Per-game HSL expected skill min/max/q-spread
        hsl_ek_masked_max = torch.where(m_ho, hsl_ek, torch.full_like(hsl_ek, -1e9)).max(dim=1, keepdim=True).values
        hsl_ek_masked_min = torch.where(m_ho, hsl_ek, torch.full_like(hsl_ek, 1e9)).min(dim=1, keepdim=True).values
        has_any_h = (m_ho.sum(dim=1, keepdim=True) > 0)
        hsl_ek_max = torch.where(has_any_h, hsl_ek_masked_max, torch.full_like(hsl_ek_masked_max, nan_v))
        hsl_ek_min = torch.where(has_any_h, hsl_ek_masked_min, torch.full_like(hsl_ek_masked_min, nan_v))
        hsl_ek_rng = hsl_ek_max - hsl_ek_min

        # Meta & coverage summary (14 dims)
        nf = nv.float().unsqueeze(-1)
        m_me = gmask & torch.isfinite(vme)
        me_mean = masked_mean(vme, m_me)  # 5
        hd_max = torch.where(gmf > 0.5, torch.nan_to_num(vme[..., 1], nan=0.0), torch.zeros_like(gmf)).max(dim=1, keepdim=True).values
        hsl_cnt = hh.sum(dim=1, keepdim=True)
        hsl_frac = hsl_cnt / nf
        m45_cnt = hm.sum(dim=1, keepdim=True)
        m45_frac = m45_cnt / nf
        se_m = vt[..., self.se_mean_i]
        m_se = (gmf > 0.5) & torch.isfinite(se_m)
        se_max = torch.where(m_se, se_m, torch.full_like(se_m, -1e9)).max(dim=1, keepdim=True).values
        se_min = torch.where(m_se, se_m, torch.full_like(se_m, 1e9)).min(dim=1, keepdim=True).values
        has_se = m_se.sum(dim=1, keepdim=True) > 0
        se_max = torch.where(has_se, se_max, torch.full_like(se_max, nan_v))
        se_min = torch.where(has_se, se_min, torch.full_like(se_min, nan_v))

        meta_blk = torch.cat([
            me_mean, nf, torch.log(nf / 10.0), hd_max,
            se_max, se_min,
            hsl_m_opplz, hsl_m_opplz_std, hsl_m_tgtlz, hsl_pk_m_opplz,
            opplz_mean, tgtlz_mean, hsl_ek_max, hsl_ek_min, hsl_ek_rng,
        ], dim=1)

        return torch.cat([
            tgt_mean, opp_mean, diff_mean,
            hsl_mean, hsl_k_std, hsl_k_wmean,
            m45_mean,
            t_std, o_std, t_wm, d_wm,
            meta_blk,
        ], dim=1)

    @torch.no_grad()
    def build(self, qidx_np: np.ndarray, n_np: np.ndarray, batch_size: int = 2048, hh_override=None) -> np.ndarray:
        N = len(n_np)
        out = np.empty((N, self.n_feats), dtype=np.float32)
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            out[s:e] = self._build_batch(qidx_np[s:e], n_np[s:e], hh_override=hh_override).cpu().numpy()
        return out


def eval_probs(P, y):
    pred = (P @ SC_NP.T).argmax(axis=1)
    return float(SC_NP[pred, y].mean()), float((pred == y).mean())


def eval_reg(L, y):
    pred = np.clip(np.rint(L), 0, K - 1).astype(np.int64)
    return float(SC_NP[pred, y].mean()), float((pred == y).mean())


def _fb_offload(self):
    for k in ("Xt", "Xo", "Xh", "Xm45", "Xme", "Hh", "Hm"):
        setattr(self, k, getattr(self, k).cpu())
    gc.collect()
    torch.cuda.empty_cache()


def _fb_reload(self):
    for k in ("Xt", "Xo", "Xh", "Xm45", "Xme", "Hh", "Hm"):
        setattr(self, k, getattr(self, k).to(self.device))


GPUMultiModalFeatureBuilder.offload = _fb_offload
GPUMultiModalFeatureBuilder.reload = _fb_reload
CB_GPU_RAM_PART = float(os.environ.get("CB_GPU_RAM_PART", "0.52"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["lgbm", "catboost", "xgboost", "both", "all"], default="all")
    ap.add_argument("--n-train-q", type=int, default=96000)
    ap.add_argument("--n-es-q", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--use-backfill", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[TreesV3:{args.family}] Loading caches...", flush=True)
    meta = pd.read_parquet(f"{HF}/cache/games_meta.parquet").sort_values("gidx").reset_index(drop=True)
    col_names = json.load(open(f"{CACHE}/col_names.json"))
    hsl_cols = json.load(open(f"{CACHE}/hsl_target_cols.json"))

    X_tgt = np.load(f"{CACHE}/X_tgt.npy", mmap_mode="r")
    X_opp = np.load(f"{CACHE}/X_opp.npy", mmap_mode="r")
    X_meta = np.load(f"{CACHE}/X_meta.npy", mmap_mode="r")
    X_m45 = np.load(f"{CACHE}/X_m45_extra.npy", mmap_mode="r")
    has_m45 = np.load(f"{CACHE}/has_m45.npy")

    X_hsl = np.array(np.load(f"{CACHE}/hsl_target_feats.npy", mmap_mode="r"), copy=True)
    has_hsl = np.array(np.load(f"{CACHE}/hsl_target_mask.npy"), copy=True)
    if args.use_backfill and os.path.exists(f"{CACHE}/hsl_backfill_gidx.npy"):
        bf_g = np.load(f"{CACHE}/hsl_backfill_gidx.npy")
        bf_f = np.load(f"{CACHE}/hsl_backfill_feats.npy")
        X_hsl[bf_g] = bf_f
        has_hsl[bf_g] = 1
        print(f"  Merged {len(bf_g)} backfilled test games! Test HSL coverage={has_hsl[1_000_000:].sum()}/10000", flush=True)

    vq = np.load(f"{CACHE}/val_questions_200k.npz", allow_pickle=True)
    val_qidx, val_n, val_y, val_fold = vq["qidx"], vq["n"], vq["y"], vq["fold"]
    tq = np.load(f"{CACHE}/test_questions.npz", allow_pickle=True)
    test_qidx, test_n = tq["qidx"], tq["n"]

    train_meta = meta[meta["split"] == "train"]
    fold_train_pids = [set(train_meta[train_meta["fold"] == f]["player_id"].tolist()) for f in range(5)]
    for i in range(5):
        for j in range(i + 1, 5):
            assert len(fold_train_pids[i] & fold_train_pids[j]) == 0
    print("[TreesV3] Zero-leakage 0/10 cross-fold player overlap verified!", flush=True)

    fb = GPUMultiModalFeatureBuilder(X_tgt, X_opp, X_hsl, X_m45, X_meta, has_hsl, has_m45, col_names, hsl_cols)
    X_test = fb.build(test_qidx, test_n)

    run_lgb = args.family in ("lgbm", "both", "all")
    run_cb = args.family in ("catboost", "both", "all")
    run_xgb = args.family in ("xgboost", "all")

    if run_lgb:
        lgb_reg_oof = np.zeros(len(val_y), dtype=np.float64)
        lgb_reg_te = np.zeros((5, len(test_n)), dtype=np.float64)
        lgb_cls_oof = np.zeros((len(val_y), K), dtype=np.float64)
        lgb_cls_te = np.zeros((5, len(test_n), K), dtype=np.float64)
    if run_cb:
        cb_reg_oof = np.zeros(len(val_y), dtype=np.float64)
        cb_reg_te = np.zeros((5, len(test_n)), dtype=np.float64)
        cb_cls_oof = np.zeros((len(val_y), K), dtype=np.float64)
        cb_cls_te = np.zeros((5, len(test_n), K), dtype=np.float64)
    if run_xgb:
        xgb_reg_oof = np.zeros(len(val_y), dtype=np.float64)
        xgb_reg_te = np.zeros((5, len(test_n)), dtype=np.float64)
        xgb_cls_oof = np.zeros((len(val_y), K), dtype=np.float64)
        xgb_cls_te = np.zeros((5, len(test_n), K), dtype=np.float64)

    print(f"[lowvram] CB_GPU_RAM_PART={CB_GPU_RAM_PART}", flush=True)
    for f in range(5):
        tf0 = time.time()
        fb.reload()
        rng = np.random.default_rng(args.seed + f * 313)
        tr_pids_all = sorted(set().union(*(fold_train_pids[j] for j in range(5) if j != f)))
        assert len(set(tr_pids_all) & fold_train_pids[f]) == 0
        perm_p = rng.permutation(len(tr_pids_all))
        n_es_p = max(1, int(0.10 * len(tr_pids_all)))
        es_pids = set(tr_pids_all[i] for i in perm_p[:n_es_p])
        fit_pids = set(tr_pids_all[i] for i in perm_p[n_es_p:])
        assert len(es_pids & fit_pids) == 0 and len(es_pids & fold_train_pids[f]) == 0

        # Anti-artifact equalization: match rank D train HSL coverage (81.73% -> 75.00%) strictly inside fold != f
        has_hsl_fold = has_hsl.copy()
        d_tr_cov = train_meta[(train_meta["fold"] != f) & (train_meta["rank_idx"] == 0)]["gidx"].to_numpy(dtype=np.int64)
        d_tr_cov = d_tr_cov[has_hsl_fold[d_tr_cov] == 1]
        n_d_tr = int(((train_meta["fold"] != f) & (train_meta["rank_idx"] == 0)).sum())
        n_drop = max(0, len(d_tr_cov) - int(round(0.75 * n_d_tr)))
        if n_drop > 0:
            has_hsl_fold[rng.choice(d_tr_cov, size=n_drop, replace=False)] = 0
        hh_fold_gpu = torch.from_numpy(has_hsl_fold.astype(np.float32)).to(fb.device)

        fit_g_all, fit_g_hsl = build_groups(meta, fit_pids, has_hsl_fold)
        es_g_all, es_g_hsl = build_groups(meta, es_pids, has_hsl_fold)

        tr_qidx, tr_n, tr_y = sample_questions(fit_g_all, fit_g_hsl, args.n_train_q, 0.45, rng)
        es_qidx, es_n, es_y = sample_questions(es_g_all, es_g_hsl, args.n_es_q, 0.50, rng)

        X_tr = fb.build(tr_qidx, tr_n, hh_override=hh_fold_gpu)
        X_es = fb.build(es_qidx, es_n, hh_override=hh_fold_gpu)
        del hh_fold_gpu
        va_m = val_fold == f
        X_va = fb.build(val_qidx[va_m], val_n[va_m])
        fb.offload()
        torch.cuda.empty_cache()
        y_va = val_y[va_m]
        print(f"[TreesV3 f{f}] Built X_tr={X_tr.shape}, X_es={X_es.shape}, X_va={X_va.shape} in {time.time()-tf0:.1f}s", flush=True)

        if run_lgb:
            # 1) LightGBM L2 Regression
            t_l = time.time()
            dtr = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), free_raw_data=False)
            des = lgb.Dataset(X_es, label=es_y.astype(np.float32), reference=dtr, free_raw_data=False)
            params_reg = {
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": 0.04,
                "num_leaves": 95,
                "min_child_samples": 60,
                "subsample": 0.80,
                "subsample_freq": 1,
                "colsample_bytree": 0.25,
                "max_bin": 255,
                "reg_alpha": 2.0,
                "reg_lambda": 10.0,
                "n_jobs": 12,
                "verbose": -1,
                "seed": args.seed + f,
            }
            bst_reg = lgb.train(
                params_reg, dtr, num_boost_round=2200,
                valid_sets=[des],
                callbacks=[lgb.early_stopping(80, verbose=False)],
            )
            p_va = bst_reg.predict(X_va)
            p_te = bst_reg.predict(X_test)
            lgb_reg_oof[va_m] = p_va
            lgb_reg_te[f] = p_te
            sc_r, ex_r = eval_reg(p_va, y_va)
            print(f"  [LGBM-Reg f{f}] best_it={bst_reg.best_iteration} | raw_OOF={sc_r:.5f} (ex={ex_r:.4f}) | {time.time()-t_l:.1f}s", flush=True)
            del bst_reg, dtr, des; gc.collect()

            # 2) LightGBM MultiClass
            t_l2 = time.time()
            dtr = lgb.Dataset(X_tr, label=tr_y.astype(np.int32), free_raw_data=False)
            des = lgb.Dataset(X_es, label=es_y.astype(np.int32), reference=dtr, free_raw_data=False)
            params_cls = {
                "objective": "multiclass",
                "num_class": K,
                "metric": "multi_logloss",
                "learning_rate": 0.055,
                "num_leaves": 47,
                "min_child_samples": 80,
                "subsample": 0.80,
                "subsample_freq": 1,
                "colsample_bytree": 0.20,
                "max_bin": 127,
                "reg_alpha": 2.0,
                "reg_lambda": 12.0,
                "n_jobs": 12,
                "verbose": -1,
                "seed": args.seed + 100 + f,
            }
            bst_cls = lgb.train(
                params_cls, dtr, num_boost_round=1000,
                valid_sets=[des],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            pc_va = bst_cls.predict(X_va)
            pc_te = bst_cls.predict(X_test)
            lgb_cls_oof[va_m] = pc_va
            lgb_cls_te[f] = pc_te
            sc_c, ex_c = eval_probs(pc_va, y_va)
            print(f"  [LGBM-Cls f{f}] best_it={bst_cls.best_iteration} | raw_OOF={sc_c:.5f} (ex={ex_c:.4f}) | {time.time()-t_l2:.1f}s", flush=True)
            del bst_cls, dtr, des; gc.collect()

            np.savez(f"{OUT_DIR}/lgbm_v3_fold{f}.npz", reg_va=p_va, reg_te=p_te, cls_va=pc_va, cls_te=pc_te)

        if run_cb:
            # 3) GPU CatBoost MultiClass
            t_c1 = time.time()
            cb_cls = CatBoostClassifier(
                loss_function="MultiClass",
                iterations=3200,
                learning_rate=0.055,
                depth=6,
                l2_leaf_reg=8.0,
                random_seed=args.seed + f * 19,
                task_type="GPU",
                gpu_ram_part=CB_GPU_RAM_PART,
                early_stopping_rounds=120,
                verbose=False,
            )
            cb_cls.fit(X_tr, tr_y, eval_set=(X_es, es_y), use_best_model=True)
            cc_va = cb_cls.predict_proba(X_va)
            cc_te = cb_cls.predict_proba(X_test)
            cb_cls_oof[va_m] = cc_va
            cb_cls_te[f] = cc_te
            sc_cc, ex_cc = eval_probs(cc_va, y_va)
            print(f"  [CatBoost-Cls f{f}] best_it={cb_cls.get_best_iteration()} | raw_OOF={sc_cc:.5f} (ex={ex_cc:.4f}) | {time.time()-t_c1:.1f}s", flush=True)
            del cb_cls; gc.collect()

            # 4) GPU CatBoost RMSE
            t_c2 = time.time()
            cb_reg = CatBoostRegressor(
                loss_function="RMSE",
                iterations=4200,
                learning_rate=0.045,
                depth=7,
                l2_leaf_reg=10.0,
                random_seed=args.seed + 50 + f * 19,
                task_type="GPU",
                gpu_ram_part=CB_GPU_RAM_PART,
                early_stopping_rounds=150,
                verbose=False,
            )
            cb_reg.fit(X_tr, tr_y.astype(np.float32), eval_set=(X_es, es_y.astype(np.float32)), use_best_model=True)
            cr_va = cb_reg.predict(X_va)
            cr_te = cb_reg.predict(X_test)
            cb_reg_oof[va_m] = cr_va
            cb_reg_te[f] = cr_te
            sc_cr, ex_cr = eval_reg(cr_va, y_va)
            print(f"  [CatBoost-Reg f{f}] best_it={cb_reg.get_best_iteration()} | raw_OOF={sc_cr:.5f} (ex={ex_cr:.4f}) | {time.time()-t_c2:.1f}s", flush=True)
            del cb_reg; gc.collect()

            np.savez(f"{OUT_DIR}/cb_v3_fold{f}.npz", reg_va=cr_va, reg_te=cr_te, cls_va=cc_va, cls_te=cc_te)

        if run_xgb:
            # 5) GPU XGBoost MultiClass (depth-wise regularized hist)
            t_x1 = time.time()
            xm_cls = xgb.XGBClassifier(
                n_estimators=1800,
                learning_rate=0.045,
                max_depth=6,
                min_child_weight=40,
                subsample=0.80,
                colsample_bytree=0.22,
                reg_alpha=2.0,
                reg_lambda=12.0,
                tree_method="hist",
                device="cuda",
                max_bin=128,
                early_stopping_rounds=60,
                eval_metric="mlogloss",
                random_state=args.seed + 300 + f,
            )
            xm_cls.fit(X_tr, tr_y, eval_set=[(X_es, es_y)], verbose=False)
            xc_va = xm_cls.predict_proba(X_va)
            xc_te = xm_cls.predict_proba(X_test)
            xgb_cls_oof[va_m] = xc_va
            xgb_cls_te[f] = xc_te
            sc_xc, ex_xc = eval_probs(xc_va, y_va)
            print(f"  [XGB-Cls f{f}] best_it={xm_cls.best_iteration} | raw_OOF={sc_xc:.5f} (ex={ex_xc:.4f}) | {time.time()-t_x1:.1f}s", flush=True)
            del xm_cls; gc.collect(); torch.cuda.empty_cache()

            # 6) GPU XGBoost Regression
            t_x2 = time.time()
            xm_reg = xgb.XGBRegressor(
                n_estimators=2600,
                learning_rate=0.035,
                max_depth=7,
                min_child_weight=50,
                subsample=0.80,
                colsample_bytree=0.25,
                reg_alpha=2.0,
                reg_lambda=12.0,
                tree_method="hist",
                device="cuda",
                max_bin=256,
                early_stopping_rounds=80,
                eval_metric="rmse",
                random_state=args.seed + 400 + f,
            )
            xm_reg.fit(X_tr, tr_y.astype(np.float32), eval_set=[(X_es, es_y.astype(np.float32))], verbose=False)
            xr_va = xm_reg.predict(X_va)
            xr_te = xm_reg.predict(X_test)
            xgb_reg_oof[va_m] = xr_va
            xgb_reg_te[f] = xr_te
            sc_xr, ex_xr = eval_reg(xr_va, y_va)
            print(f"  [XGB-Reg f{f}] best_it={xm_reg.best_iteration} | raw_OOF={sc_xr:.5f} (ex={ex_xr:.4f}) | {time.time()-t_x2:.1f}s", flush=True)
            del xm_reg; gc.collect(); torch.cuda.empty_cache()

            np.savez(f"{OUT_DIR}/xgb_v3_fold{f}.npz", reg_va=xr_va, reg_te=xr_te, cls_va=xc_va, cls_te=xc_te)

        del X_tr, X_es, X_va
        gc.collect()

    if run_lgb:
        sr, _ = eval_reg(lgb_reg_oof, val_y)
        sc, _ = eval_probs(lgb_cls_oof, val_y)
        np.savez(
            f"{OUT_DIR}/lgbm_v3_all.npz",
            reg_oof=lgb_reg_oof, reg_te_folds=lgb_reg_te,
            cls_oof=lgb_cls_oof, cls_te_folds=lgb_cls_te,
        )
        print(f"=== [LGBM-v3 ALL 5 FOLDS DONE] Reg_raw={sr:.5f} | Cls_raw={sc:.5f} ===", flush=True)

    if run_cb:
        sr, _ = eval_reg(cb_reg_oof, val_y)
        sc, _ = eval_probs(cb_cls_oof, val_y)
        np.savez(
            f"{OUT_DIR}/cb_v3_all.npz",
            reg_oof=cb_reg_oof, reg_te_folds=cb_reg_te,
            cls_oof=cb_cls_oof, cls_te_folds=cb_cls_te,
        )
        print(f"=== [CatBoost-v3 ALL 5 FOLDS DONE] Reg_raw={sr:.5f} | Cls_raw={sc:.5f} ===", flush=True)

    if run_xgb:
        sr, _ = eval_reg(xgb_reg_oof, val_y)
        sc, _ = eval_probs(xgb_cls_oof, val_y)
        np.savez(
            f"{OUT_DIR}/xgb_v3_all.npz",
            reg_oof=xgb_reg_oof, reg_te_folds=xgb_reg_te,
            cls_oof=xgb_cls_oof, cls_te_folds=xgb_cls_te,
        )
        print(f"=== [XGB-v3 ALL 5 FOLDS DONE] Reg_raw={sr:.5f} | Cls_raw={sc:.5f} ===", flush=True)

    print(f"[TreesV3 DONE] total={(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
