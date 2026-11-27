"""Task 2 Phase 3 — Family A: GoSetAttentionNetV3 (Multi-Modal HumanSL10 + f35 + opp + se + m45).
Strict 5-fold player-disjoint training on Colab NVIDIA L4 with:
  - Explicit 0/10 cross-fold player overlap assertion
  - Strict 10% inner player-disjoint early-stopping split (never touches eval fold f)
  - Separate gated modality streams for Base (f35+opp+diff+se), HumanSL10 (408-dim), and Extra10 m45 (230-dim)
  - Modality dropout + balanced natural/full-HSL training set sampling so both partial-HSL val and 100%-HSL test shine
  - 6-Way Masked Set Pooling (4-Query Attn + Mean + Std + Max + nply-Weighted Mean + HSL-Masked Mean)
  - Competition-aligned Multi-Task Loss (CE + Direct Expected-Comp-Score + Ordinal BCE + SmoothL1) + EMA
"""
import os
import gc
import json
import time
import copy
import math
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = os.environ["T2P3_BASE"]  # Phase 3 work dir (was a fixed temp dir); set by scripts/04_phase3.sh
HF = f"{BASE}/hf"
CACHE = f"{BASE}/cache"
OUT_DIR = f"{BASE}/set_attn_v3"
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


def seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.28):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class GoSetAttentionNetV3(nn.Module):
    """Multi-Modal Gated Game-Level Set-Attention Transformer with 6-Way Pooling."""

    def __init__(
        self,
        d_tgt: int = 879,
        d_opp: int = 805,
        d_hsl: int = 408,
        d_m45: int = 230,
        d_meta: int = 10,
        d_model: int = 320,
    ):
        super().__init__()
        self.d_tgt = d_tgt
        self.d_opp = d_opp
        self.d_hsl = d_hsl
        self.d_m45 = d_m45

        # Stream 1: Base LZ35 + SE + Opp + Diff + Meta (always present)
        d_base = d_tgt + d_opp + d_opp + 8
        self.base_drop = nn.Dropout(0.22)
        self.base_enc = nn.Sequential(
            nn.Linear(d_base, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Dropout(0.28),
            ResBlock(384, dropout=0.28),
            nn.Linear(384, d_model),
            nn.LayerNorm(d_model),
        )

        # Stream 2: HumanSL10 408-dim rich domain profile (explicitly gated by has_hsl)
        self.hsl_drop = nn.Dropout(0.18)
        self.hsl_enc = nn.Sequential(
            nn.Linear(d_hsl + 4, 256),  # +4: color, hd, nply, hsl_nan_frac
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.25),
            ResBlock(256, dropout=0.25),
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model),
        )
        # Learnable missing token when has_hsl == 0
        self.hsl_missing_tok = nn.Parameter(torch.zeros(1, 1, d_model))
        self.hsl_gate_scale = nn.Parameter(torch.ones(1, 1, d_model))

        # Stream 3: Extra10 strong teachers (7D..16D, 230-dim, explicitly gated by has_m45)
        self.m45_drop = nn.Dropout(0.22)
        self.m45_enc = nn.Sequential(
            nn.Linear(d_m45, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(160, d_model),
            nn.LayerNorm(d_model),
        )
        self.m45_missing_tok = nn.Parameter(torch.zeros(1, 1, d_model))
        self.m45_gate_scale = nn.Parameter(torch.full((1, 1, d_model), 0.5))

        # Cross-modal gated fusion block per game (captures opponent-calibrated HumanSL!)
        self.cross_proj = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(0.22),
        )
        self.game_fuse = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.SiLU(),
            ResBlock(d_model, dropout=0.25),
        )

        # 3-layer Pre-Norm Transformer Set Self-Attention
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=8,
            dim_feedforward=640,
            dropout=0.20,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_tf = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.tf_norm = nn.LayerNorm(d_model)

        # Multi-query attention pooling
        self.pool_q = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)
        self.pool_attn = nn.MultiheadAttention(d_model, num_heads=8, dropout=0.15, batch_first=True)
        self.pool_proj = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

        # 6-way pooling (attn + mean + std + max + nply_wmean + hsl_mean) + 10 set_meta
        self.head_trunk = nn.Sequential(
            nn.Linear(6 * d_model + 8, 448),
            nn.LayerNorm(448),
            nn.SiLU(),
            nn.Dropout(0.30),
            ResBlock(448, dropout=0.25),
            nn.Linear(448, 224),
            nn.LayerNorm(224),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.cls_head = nn.Linear(224, K)
        self.ord_head = nn.Linear(224, K - 1)
        self.reg_head = nn.Linear(224, 1)

    def forward(
        self,
        x_tgt: torch.Tensor,
        x_opp: torch.Tensor,
        x_hsl: torch.Tensor,
        x_m45: torch.Tensor,
        x_meta: torch.Tensor,  # (B, L, 10): color, hd, nmov, nply, onply, t_nan, o_nan, h_nan, has_hsl, has_m45
        mask: torch.Tensor,    # (B, L) bool valid games
        n_vals: torch.Tensor,  # (B,) int/float
    ):
        B, L, _ = x_tgt.shape
        x_diff = x_tgt[..., :self.d_opp] - x_opp
        has_hsl = x_meta[..., 8:9]  # 0 or 1
        has_m45 = x_meta[..., 9:10]  # 0 or 1

        # Modality dropout during training (10% drop on HSL, 15% drop on m45) for robustness
        if self.training:
            drop_h = (torch.rand((B, L, 1), device=x_tgt.device) > 0.10).float()
            has_hsl = has_hsl * drop_h
            drop_m = (torch.rand((B, L, 1), device=x_tgt.device) > 0.15).float()
            has_m45 = has_m45 * drop_m

        x_base = torch.cat([x_tgt, x_opp, x_diff, x_meta[..., :8]], dim=-1)
        if self.training:
            x_base = x_base + 0.015 * torch.randn_like(x_base)
            x_hsl_in = x_hsl + 0.015 * torch.randn_like(x_hsl)
            x_m45_in = x_m45 + 0.015 * torch.randn_like(x_m45)
        else:
            x_hsl_in = x_hsl
            x_m45_in = x_m45

        h_base = self.base_enc(self.base_drop(x_base))

        # Gated HumanSL stream (only fires when has_hsl == 1)
        hsl_ctx = torch.cat([x_hsl_in * has_hsl, x_meta[..., 0:2], x_meta[..., 3:4], x_meta[..., 7:8]], dim=-1)
        h_hsl_val = self.hsl_enc(self.hsl_drop(hsl_ctx)) * self.hsl_gate_scale
        h_hsl = has_hsl * h_hsl_val + (1.0 - has_hsl) * self.hsl_missing_tok

        # Gated m45 stream
        h_m45_val = self.m45_enc(self.m45_drop(x_m45_in * has_m45)) * self.m45_gate_scale
        h_m45 = has_m45 * h_m45_val + (1.0 - has_m45) * self.m45_missing_tok

        h_cat = torch.cat([h_base, h_hsl, h_base * h_hsl, h_m45], dim=-1)
        h = self.game_fuse(h_base + h_hsl + h_m45 + self.cross_proj(h_cat))
        h = h * mask.unsqueeze(-1).float()

        h = self.set_tf(h, src_key_padding_mask=~mask)
        h = self.tf_norm(h)

        # 6-way masked pooling
        mf = mask.unsqueeze(-1).float()
        cnt = mf.sum(dim=1).clamp(min=1.0)
        p_mean = (h * mf).sum(dim=1) / cnt
        p_var = (((h - p_mean.unsqueeze(1)) ** 2) * mf).sum(dim=1) / cnt
        p_std = torch.sqrt(p_var + 1e-5)
        p_max = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values

        # nply-weighted mean
        w_ply = (x_meta[..., 3].clamp(min=-2.0) + 3.0) * mask.float()
        p_wmean = (h * w_ply.unsqueeze(-1)).sum(dim=1) / w_ply.sum(dim=1, keepdim=True).clamp(min=1e-4)

        # HSL-covered-only mean pool (falls back to p_mean when 0 HSL games in set)
        hmf = (mask.float() * has_hsl.squeeze(-1)).unsqueeze(-1)
        hcnt = hmf.sum(dim=1)
        p_hmean = torch.where(hcnt > 0.5, (h * hmf).sum(dim=1) / hcnt.clamp(min=1.0), p_mean)

        # 4-query attention pool
        q = self.pool_q.expand(B, -1, -1)
        p_att, _ = self.pool_attn(q, h, h, key_padding_mask=~mask, need_weights=False)
        p_att = self.pool_proj(p_att.reshape(B, -1))

        # Set-level meta features (10)
        nf = n_vals.float()
        hsl_frac = hcnt.squeeze(-1) / cnt.squeeze(-1)
        m45_frac = (mask.float() * has_m45.squeeze(-1)).sum(dim=1) / cnt.squeeze(-1)
        hd_mean = (x_meta[..., 1] * mask.float()).sum(dim=1) / cnt.squeeze(-1)
        col_mean = (x_meta[..., 0] * mask.float()).sum(dim=1) / cnt.squeeze(-1)
        nply_mean = (x_meta[..., 3] * mask.float()).sum(dim=1) / cnt.squeeze(-1)
        set_meta = torch.stack([
            torch.log(nf / 10.0),
            torch.sqrt(nf) / 4.0,
            (nf == 5).float(),
            (nf == 10).float(),
            (nf == 15).float(),
            (nf == 20).float(),
            hd_mean,
            col_mean * 0.5 + nply_mean * 0.1,
        ], dim=-1)

        z = torch.cat([p_att, p_mean, p_std, p_max, p_wmean, p_hmean, set_meta], dim=-1)
        u = self.head_trunk(z)
        return self.cls_head(u), self.ord_head(u), self.reg_head(u).squeeze(-1)


def compute_loss(logits, ord_logits, reg, y, SC_T):
    ce = F.cross_entropy(logits, y, label_smoothing=0.02)
    probs = F.softmax(logits, dim=-1)
    exp_sc = (probs * SC_T[y]).sum(dim=-1).mean()
    loss_sc = 1.0 - exp_sc

    # Cumulative ordinal targets: y > k for k=0..8
    ks = torch.arange(K - 1, device=y.device).unsqueeze(0)
    ord_t = (y.unsqueeze(1) > ks).float()
    loss_ord = F.binary_cross_entropy_with_logits(ord_logits, ord_t)

    loss_reg = F.smooth_l1_loss(reg, y.float(), beta=0.5)
    return 0.40 * ce + 0.40 * loss_sc + 0.15 * loss_ord + 0.05 * loss_reg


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


def sample_epoch_sets(groups_all: dict, groups_hsl: dict, total_q: int, hsl_pure_ratio: float, rng: np.random.Generator):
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
            # Natural sets
            elig_nat = [g for g in g_all if len(g) >= nv] or g_all
            ch_nat = rng.integers(0, len(elig_nat), size=n_nat)
            for gi in ch_nat:
                g = elig_nat[gi]
                qidx[pos, :nv] = rng.choice(g, size=nv, replace=(len(g) < nv))
                n_arr[pos] = nv; y_arr[pos] = r; pos += 1
            # Full-HumanSL sets (directly matches 100%-covered test distribution!)
            elig_h = [g for g in g_hsl if len(g) >= nv] or g_hsl or elig_nat
            ch_h = rng.integers(0, len(elig_h), size=n_pure)
            for gi in ch_h:
                g = elig_h[gi]
                qidx[pos, :nv] = rng.choice(g, size=nv, replace=(len(g) < nv))
                n_arr[pos] = nv; y_arr[pos] = r; pos += 1
    perm = rng.permutation(N_tot)
    return qidx[perm], n_arr[perm], y_arr[perm]


def compute_fold_stats(arr_mm, idx_sel, mask_sel=None):
    """Compute strictly fold-training-only mean/std on a subsample for speed & zero leakage."""
    if mask_sel is not None:
        idx_sel = idx_sel[mask_sel[idx_sel] == 1]
    if len(idx_sel) > 120_000:
        rng = np.random.default_rng(42)
        idx_sel = rng.choice(idx_sel, size=120_000, replace=False)
    sub = np.asarray(arr_mm[idx_sel], dtype=np.float32)
    with np.errstate(all="ignore"):
        mu = np.nanmean(sub, axis=0)
        sd = np.nanstd(sub, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0).astype(np.float32)
    sd = np.where(np.isfinite(sd) & (sd > 1e-5), sd, 1.0).astype(np.float32)
    return mu, sd


def prepare_standardized_gpu_tensors(
    X_tgt, X_opp, X_hsl, X_m45, X_meta, has_hsl, has_m45,
    mu_t, sd_t, mu_o, sd_o, mu_h, sd_h, mu_m, sd_m, mu_meta, sd_meta,
    device,
):
    """Standardize on CPU in chunks and upload compact float16 matrices to L4 GPU (~4.9 GB VRAM total!)."""
    N = X_tgt.shape[0]
    t_gpu = torch.empty((N, X_tgt.shape[1]), dtype=torch.float16, device=device)
    o_gpu = torch.empty((N, X_opp.shape[1]), dtype=torch.float16, device=device)
    h_gpu = torch.empty((N, X_hsl.shape[1]), dtype=torch.float16, device=device)
    m_gpu = torch.empty((N, X_m45.shape[1]), dtype=torch.float16, device=device)
    meta_gpu = torch.empty((N, 10), dtype=torch.float16, device=device)

    chunk = 100_000
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        vt = np.asarray(X_tgt[s:e], dtype=np.float32)
        t_nan = np.isnan(vt).mean(axis=1)
        vt = np.clip(np.nan_to_num((vt - mu_t) / sd_t, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)
        t_gpu[s:e] = torch.from_numpy(vt.astype(np.float16)).to(device, non_blocking=True)

        vo = np.asarray(X_opp[s:e], dtype=np.float32)
        o_nan = np.isnan(vo).mean(axis=1)
        vo = np.clip(np.nan_to_num((vo - mu_o) / sd_o, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)
        o_gpu[s:e] = torch.from_numpy(vo.astype(np.float16)).to(device, non_blocking=True)

        vh = np.asarray(X_hsl[s:e], dtype=np.float32)
        hh = has_hsl[s:e].astype(np.float32)
        h_nan = np.where(hh > 0.5, np.isnan(vh).mean(axis=1), 0.006)
        vh = np.clip(np.nan_to_num((vh - mu_h) / sd_h, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)
        vh *= hh[:, None]
        h_gpu[s:e] = torch.from_numpy(vh.astype(np.float16)).to(device, non_blocking=True)

        vm45 = np.asarray(X_m45[s:e], dtype=np.float32)
        hm = has_m45[s:e].astype(np.float32)
        vm45 = np.clip(np.nan_to_num((vm45 - mu_m) / sd_m, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)
        vm45 *= hm[:, None]
        m_gpu[s:e] = torch.from_numpy(vm45.astype(np.float16)).to(device, non_blocking=True)

        vme = np.asarray(X_meta[s:e], dtype=np.float32)
        vme = np.clip(np.nan_to_num((vme - mu_meta) / sd_meta, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)
        m10 = np.column_stack([vme, t_nan, o_nan, h_nan, hh, hm]).astype(np.float16)
        meta_gpu[s:e] = torch.from_numpy(m10).to(device, non_blocking=True)

    torch.cuda.synchronize()
    return t_gpu, o_gpu, h_gpu, m_gpu, meta_gpu


@torch.no_grad()
def predict_batched(model, t_gpu, o_gpu, h_gpu, m_gpu, meta_gpu, qidx_np, n_np, batch_size=512, device="cuda"):
    model.eval()
    N = len(n_np)
    logits_out = np.zeros((N, K), dtype=np.float32)
    ord_out = np.zeros((N, K - 1), dtype=np.float32)
    reg_out = np.zeros(N, dtype=np.float32)
    arange20 = torch.arange(20, device=device).unsqueeze(0)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        qi = torch.from_numpy(qidx_np[s:e].clip(min=0)).to(device, dtype=torch.long)
        nv = torch.from_numpy(n_np[s:e]).to(device, dtype=torch.long)
        mask = arange20 < nv.unsqueeze(1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, olg, rg = model(t_gpu[qi].float(), o_gpu[qi].float(), h_gpu[qi].float(), m_gpu[qi].float(), meta_gpu[qi].float(), mask, nv)
        logits_out[s:e] = lg.float().cpu().numpy()
        ord_out[s:e] = olg.float().cpu().numpy()
        reg_out[s:e] = rg.float().cpu().numpy()
    return logits_out, ord_out, reg_out


def eval_comp_score(logits_np, y_np):
    z = logits_np - logits_np.max(axis=1, keepdims=True)
    p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
    pred = (p @ SC_NP.T).argmax(axis=1)
    return float(SC_NP[pred, y_np].mean()), float((pred == y_np).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--epochs", type=int, default=26)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--sets-per-epoch", type=int, default=72000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=6.5e-4)
    ap.add_argument("--tag", type=str, default="v3_s0")
    ap.add_argument("--use-backfill", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda")
    SC_T = torch.tensor(SC_NP, dtype=torch.float32, device=device)

    print(f"[SetAttnV3:{args.tag}] Loading caches...", flush=True)
    meta = pd.read_parquet(f"{HF}/cache/games_meta.parquet").sort_values("gidx").reset_index(drop=True)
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
    val_qidx, val_n, val_y, val_fold, val_pid = vq["qidx"], vq["n"], vq["y"], vq["fold"], vq["pid"]
    tq = np.load(f"{CACHE}/test_questions.npz", allow_pickle=True)
    test_qidx, test_n = tq["qidx"], tq["n"]

    # Explicit zero-leakage assert across folds
    train_meta = meta[meta["split"] == "train"]
    fold_train_pids = [set(train_meta[train_meta["fold"] == f]["player_id"].tolist()) for f in range(5)]
    for i in range(5):
        for j in range(i + 1, 5):
            assert len(fold_train_pids[i] & fold_train_pids[j]) == 0
    print("[SetAttnV3] Zero-leakage 0/10 fold player overlap verified!", flush=True)

    oof_logits = np.zeros((len(val_y), K), dtype=np.float32)
    oof_ord = np.zeros((len(val_y), K - 1), dtype=np.float32)
    oof_reg = np.zeros(len(val_y), dtype=np.float32)
    test_logits = np.zeros((5, len(test_n), K), dtype=np.float32)
    test_ord = np.zeros((5, len(test_n), K - 1), dtype=np.float32)
    test_reg = np.zeros((5, len(test_n)), dtype=np.float32)
    fold_scores = []

    for f in range(5):
        ckpt_p = f"{OUT_DIR}/{args.tag}_fold{f}.npz"
        if os.path.exists(ckpt_p):
            ck = np.load(ckpt_p)
            va_m = val_fold == f
            oof_logits[va_m] = ck["va_logits"]
            oof_ord[va_m] = ck["va_ord"]
            oof_reg[va_m] = ck["va_reg"]
            test_logits[f] = ck["te_logits"]
            test_ord[f] = ck["te_ord"]
            test_reg[f] = ck["te_reg"]
            fold_scores.append(float(ck["va_score"]))
            print(f">>> [SetAttnV3:{args.tag} FOLD {f} RESUMED] raw_OOF={float(ck['va_score']):.5f}", flush=True)
            continue
        tf0 = time.time()
        seed_everything(args.seed + f * 101)
        rng = np.random.default_rng(args.seed + f * 101)

        # Strict inner 10% player-disjoint ES split inside fold != f
        tr_pids_all = sorted(set().union(*(fold_train_pids[j] for j in range(5) if j != f)))
        assert len(set(tr_pids_all) & fold_train_pids[f]) == 0
        perm_p = rng.permutation(len(tr_pids_all))
        n_es_p = max(1, int(0.10 * len(tr_pids_all)))
        es_pids = set(tr_pids_all[i] for i in perm_p[:n_es_p])
        fit_pids = set(tr_pids_all[i] for i in perm_p[n_es_p:])
        assert len(es_pids & fit_pids) == 0 and len(es_pids & fold_train_pids[f]) == 0

        # Fold-training-only normalization stats
        tr_game_idx = train_meta[train_meta["fold"] != f]["gidx"].to_numpy(dtype=np.int64)
        mu_t, sd_t = compute_fold_stats(X_tgt, tr_game_idx)
        mu_o, sd_o = compute_fold_stats(X_opp, tr_game_idx)
        mu_h, sd_h = compute_fold_stats(X_hsl, tr_game_idx, has_hsl)
        mu_m, sd_m = compute_fold_stats(X_m45, tr_game_idx, has_m45)
        mu_me, sd_me = compute_fold_stats(X_meta, tr_game_idx)

        t_gpu, o_gpu, h_gpu, m_gpu, meta_gpu = prepare_standardized_gpu_tensors(
            X_tgt, X_opp, X_hsl, X_m45, X_meta, has_hsl, has_m45,
            mu_t, sd_t, mu_o, sd_o, mu_h, sd_h, mu_m, sd_m, mu_me, sd_me,
            device,
        )

        # Anti-artifact equalization: match rank D HSL coverage (81.73%) to C..6D (75.00%) strictly on train fold != f
        has_hsl_fold = has_hsl.copy()
        d_tr_cov = train_meta[(train_meta["fold"] != f) & (train_meta["rank_idx"] == 0)]["gidx"].to_numpy(dtype=np.int64)
        d_tr_cov = d_tr_cov[has_hsl_fold[d_tr_cov] == 1]
        n_d_tr = int(((train_meta["fold"] != f) & (train_meta["rank_idx"] == 0)).sum())
        n_drop = max(0, len(d_tr_cov) - int(round(0.75 * n_d_tr)))
        if n_drop > 0:
            drop_idx = rng.choice(d_tr_cov, size=n_drop, replace=False)
            has_hsl_fold[drop_idx] = 0
        # Update meta_gpu[8] and h_gpu ONLY on those dropped train games (val fold f and test 100% untouched!)
        if n_drop > 0:
            d_t = torch.from_numpy(drop_idx).to(device, dtype=torch.long)
            meta_gpu[d_t, 8] = 0.0
            h_gpu[d_t] = 0.0
        fit_g_all, fit_g_hsl = build_groups(meta, fit_pids, has_hsl_fold)
        es_g_all, es_g_hsl = build_groups(meta, es_pids, has_hsl_fold)
        # Fixed ES set: 50% natural + 50% full-HSL (16,000 sets)
        es_qidx, es_n, es_y = sample_epoch_sets(es_g_all, es_g_hsl, 16000, 0.50, rng)

        model = GoSetAttentionNetV3(
            d_tgt=X_tgt.shape[1], d_opp=X_opp.shape[1],
            d_hsl=X_hsl.shape[1], d_m45=X_m45.shape[1],
            d_meta=10, d_model=320,
        ).to(device)
        ema_model = copy.deepcopy(model)
        for p in ema_model.parameters():
            p.requires_grad_(False)

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=4.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.5e-5)

        best_es = -1.0
        best_state = None
        no_imp = 0
        arange20 = torch.arange(20, device=device).unsqueeze(0)

        for ep in range(1, args.epochs + 1):
            model.train()
            tr_qidx, tr_n, tr_y = sample_epoch_sets(fit_g_all, fit_g_hsl, args.sets_per_epoch, 0.45, rng)
            N_tr = len(tr_y)
            tot_loss = 0.0
            n_b = 0
            for s in range(0, N_tr, args.batch_size):
                e = min(s + args.batch_size, N_tr)
                qi = torch.from_numpy(tr_qidx[s:e]).to(device, dtype=torch.long)
                nv = torch.from_numpy(tr_n[s:e]).to(device, dtype=torch.long)
                yb = torch.from_numpy(tr_y[s:e]).to(device, dtype=torch.long)
                mask = arange20 < nv.unsqueeze(1)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, olg, rg = model(t_gpu[qi].float(), o_gpu[qi].float(), h_gpu[qi].float(), m_gpu[qi].float(), meta_gpu[qi].float(), mask, nv)
                    loss = compute_loss(lg, olg, rg, yb, SC_T)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                # EMA update
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), model.parameters()):
                        pe.mul_(0.992).add_(pm, alpha=0.008)
                tot_loss += float(loss.item())
                n_b += 1
            sched.step()

            es_lg, _, _ = predict_batched(ema_model, t_gpu, o_gpu, h_gpu, m_gpu, meta_gpu, es_qidx, es_n, batch_size=512, device=device)
            es_sc, es_ex = eval_comp_score(es_lg, es_y)
            if es_sc > best_es + 1e-5:
                best_es = es_sc
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
            if ep == 1 or ep % 5 == 0 or no_imp == 0 or no_imp >= args.patience:
                print(
                    f"  [f{f} ep {ep:02d}] loss={tot_loss/n_b:.4f} | ES_sc={es_sc:.5f} (ex={es_ex:.4f}) | "
                    f"best={best_es:.5f} | no_imp={no_imp} | {time.time()-tf0:.0f}s",
                    flush=True,
                )
            if no_imp >= args.patience and ep >= 10:
                break

        ema_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        va_m = val_fold == f
        va_lg, va_ol, va_rg = predict_batched(ema_model, t_gpu, o_gpu, h_gpu, m_gpu, meta_gpu, val_qidx[va_m], val_n[va_m], batch_size=512, device=device)
        oof_logits[va_m] = va_lg
        oof_ord[va_m] = va_ol
        oof_reg[va_m] = va_rg
        va_sc, va_ex = eval_comp_score(va_lg, val_y[va_m])

        # Also check full-HSL subset of eval fold f
        va_hsl_frac = np.array([has_hsl[val_qidx[i, :val_n[i]]].mean() for i in np.flatnonzero(va_m)])
        m_fh = va_hsl_frac >= 0.999
        fh_sc, _ = eval_comp_score(va_lg[m_fh], val_y[va_m][m_fh]) if m_fh.any() else (0.0, 0.0)
        fold_scores.append(va_sc)
        print(
            f">>> [SetAttnV3:{args.tag} FOLD {f} DONE] raw_OOF={va_sc:.5f} (ex={va_ex:.4f}) | "
            f"fullHSL_sub={fh_sc:.5f} (n={m_fh.sum()}) | fold_sec={time.time()-tf0:.1f}s",
            flush=True,
        )

        te_lg, te_ol, te_rg = predict_batched(ema_model, t_gpu, o_gpu, h_gpu, m_gpu, meta_gpu, test_qidx, test_n, batch_size=256, device=device)
        test_logits[f] = te_lg
        test_ord[f] = te_ol
        test_reg[f] = te_rg

        # Save fold checkpoint immediately for cross-turn resume safety
        np.savez(
            f"{OUT_DIR}/{args.tag}_fold{f}.npz",
            va_logits=va_lg, va_ord=va_ol, va_reg=va_rg,
            te_logits=te_lg, te_ord=te_ol, te_reg=te_rg,
            va_score=va_sc, full_hsl_score=fh_sc,
        )
        del t_gpu, o_gpu, h_gpu, m_gpu, meta_gpu, model, ema_model, opt
        gc.collect()
        torch.cuda.empty_cache()

    all_sc, all_ex = eval_comp_score(oof_logits, val_y)
    np.savez(
        f"{OUT_DIR}/set_attn_v3_{args.tag}.npz",
        oof_logits=oof_logits, oof_ord=oof_ord, oof_reg=oof_reg,
        test_logits_folds=test_logits, test_ord_folds=test_ord, test_reg_folds=test_reg,
        fold_scores=np.array(fold_scores),
        overall_raw_score=all_sc,
        overall_raw_exact=all_ex,
    )
    print(f"=== [SetAttnV3:{args.tag} ALL 5 FOLDS DONE] raw_OOF={all_sc:.5f} (ex={all_ex:.4f}) | folds={[round(x,5) for x in fold_scores]} | total={(time.time()-t0)/60:.1f}m ===", flush=True)


if __name__ == "__main__":
    main()
