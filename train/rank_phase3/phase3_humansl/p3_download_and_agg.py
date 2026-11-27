"""Step 1: Ultra-fast HF Git LFS Batch API + aiohttp downloader & HumanSL10 408-dim feature aggregator.
Downloads directly from us.aws.cdn.hf.co (bypassing 24,300 per-file HF resolve HEAD calls).
All files live strictly under /tmp/t2_p3/ (0 bytes to local Mac).
"""
import os
import gc
import io
import time
import json
import glob
import math
import asyncio
import urllib.request
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import aiohttp
import numpy as np
from huggingface_hub import HfApi, snapshot_download

BASE = os.environ["T2P3_BASE"]  # Phase 3 work dir (was a fixed temp dir); set by scripts/04_phase3.sh
HF_DIR = f"{BASE}/hf"
CACHE_DIR = f"{BASE}/cache"
os.makedirs(HF_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

REPO_ID = "StrengthPredict/strength_predict-artifacts"
LFS_BATCH_URL = f"https://huggingface.co/datasets/{REPO_ID}.git/info/lfs/objects/batch"
N_GAMES = 1_010_000
N_PROF = 10

PROF_NAMES = ["10k", "8k", "6k", "4k", "2k", "1d", "3d", "5d", "7d", "9d"]
PROF_IDX = np.arange(N_PROF, dtype=np.float64)


def get_feature_names() -> list[str]:
    names = []
    v2_blocks = [
        "a", "la", "las", "lr", "top1",
        "la_p1", "la_p2", "la_p3",
        "q", "lq", "lqs",
        "pn", "qn",
        "v", "vs", "v_p1", "v_p2", "v_p3",
        "dv", "adv", "vrel",
        "sm", "smq",
    ]
    for blk in v2_blocks:
        for p in PROF_NAMES:
            names.append(f"hsl_{blk}_{p}")

    for tag in ["mla_t005", "mla_t010", "mla_t025", "mla_t050", "mla_t100",
                "sla_t01", "sla_t03", "sla_t10", "sla_t30"]:
        names.extend([f"hsl_{tag}_ek", f"hsl_{tag}_stdk", f"hsl_{tag}_ent"])

    names.extend([
        "hsl_la_argmax", "hsl_la_parab_peak", "hsl_la_peak_val", "hsl_la_margin12",
        "hsl_la_slope", "hsl_la_curv",
        "hsl_lr_argmax", "hsl_lr_parab_peak", "hsl_lr_slope", "hsl_lr_curv",
        "hsl_top1_argmax", "hsl_top1_slope",
    ])
    for k in range(N_PROF - 1):
        names.append(f"hsl_dla_{k}")
    for k in range(N_PROF - 1):
        names.append(f"hsl_dlr_{k}")
    for k in range(N_PROF - 1):
        names.append(f"hsl_dtop1_{k}")
    for tag in ["la", "lr", "top1", "v"]:
        names.extend([
            f"hsl_{tag}_9d_m_10k", f"hsl_{tag}_9d_m_1d",
            f"hsl_{tag}_5d_m_4k", f"hsl_{tag}_1d_m_10k",
        ])

    for tau_tag in ["t10", "t05"]:
        names.extend([
            f"hsl_ms_{tau_tag}_mean", f"hsl_ms_{tau_tag}_std",
            f"hsl_ms_{tau_tag}_q10", f"hsl_ms_{tau_tag}_q25", f"hsl_ms_{tau_tag}_q50",
            f"hsl_ms_{tau_tag}_q75", f"hsl_ms_{tau_tag}_q90",
            f"hsl_ms_{tau_tag}_p1", f"hsl_ms_{tau_tag}_p2", f"hsl_ms_{tau_tag}_p3",
            f"hsl_ms_{tau_tag}_wdis",
            f"hsl_ms_{tau_tag}_hard",
            f"hsl_ms_{tau_tag}_easy",
        ])

    for p in PROF_NAMES:
        names.append(f"hsl_la_wdis_{p}")
    for p in PROF_NAMES:
        names.append(f"hsl_la_hard_{p}")
    for p in PROF_NAMES:
        names.append(f"hsl_la_easy_{p}")

    for p in ["10k", "2k", "1d", "5d", "9d"]:
        names.extend([
            f"hsl_bl4_{p}", f"hsl_bl6_{p}",
            f"hsl_lr_q10_{p}", f"hsl_lr_q25_{p}", f"hsl_lr_q50_{p}",
        ])
    names.extend([
        "hsl_dis_mean", "hsl_dis_std", "hsl_dis_q90",
        "hsl_vspread_mean", "hsl_vspread_std",
        "hsl_hard_frac",
        "hsl_line12_frac", "hsl_line3_frac", "hsl_line4_frac", "hsl_center_frac",
        "hsl_pass_frac", "hsl_dist_mean", "hsl_dist_std", "hsl_tenuki_frac",
        "hsl_nply",
    ])
    return names


FEAT_NAMES = get_feature_names()
N_FEATS = len(FEAT_NAMES)
_K_C = PROF_IDX - 4.5
_K_C2 = _K_C ** 2 - np.mean(_K_C ** 2)
_W_SLOPE = _K_C / np.sum(_K_C ** 2)
_W_CURV = _K_C2 / np.sum(_K_C2 ** 2)
_KEY_PROFS = [0, 4, 5, 7, 9]


def _softmax1d(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def _parab_peak(y: np.ndarray) -> float:
    idx = int(np.argmax(y))
    if 0 < idx < len(y) - 1:
        denom = y[idx - 1] - 2.0 * y[idx] + y[idx + 1]
        if abs(denom) > 1e-12:
            delta = max(-0.5, min(0.5, float(0.5 * (y[idx - 1] - y[idx + 1]) / denom)))
            return float(idx) + delta
    return float(idx)


def process_npz_batch(paths: list[str]):
    gidx_list = []
    feat_list = []
    out_buf = np.empty(N_FEATS, dtype=np.float32)

    for fp in paths:
        try:
            z = np.load(fp)
            gidx_all = z["gidx"]
            if len(gidx_all) == 0:
                continue
            ply_all = z["move_number"].astype(np.int32)
            act_all = z["action"].astype(np.int32)
            p_all = z["actual"].astype(np.float64)
            q_all = z["maximum"].astype(np.float64)
            v_all = z["value"].astype(np.float64)
        except Exception as e:
            print(f"[WARN] failed {fp}: {e}", flush=True)
            continue

        order = np.lexsort((ply_all, gidx_all))
        gidx_all = gidx_all[order]
        ply_all = ply_all[order]
        act_all = act_all[order]
        p_all = p_all[order]
        q_all = q_all[order]
        v_all = v_all[order]

        ug, starts, counts = np.unique(gidx_all, return_index=True, return_counts=True)
        for gi, st, cnt in zip(ug, starts, counts):
            if gi < 0 or gi >= N_GAMES or cnt == 0:
                continue
            ed = st + cnt
            ply = ply_all[st:ed]
            act = act_all[st:ed]
            p = np.clip(p_all[st:ed], 1e-6, 1.0)
            q = np.clip(q_all[st:ed], 1e-6, 1.0)
            v = v_all[st:ed]

            lp = np.log(p)
            lq = np.log(q)
            lr = lp - lq
            top1 = (p >= (q - 1e-7)).astype(np.float64)

            m1 = ply <= 60
            m2 = (ply >= 61) & (ply <= 150)
            m3 = ply >= 151

            mean_a = p.mean(axis=0)
            mean_la = lp.mean(axis=0)
            std_la = np.sqrt(np.maximum((lp * lp).mean(axis=0) - mean_la * mean_la, 0.0))
            mean_lr = lr.mean(axis=0)
            mean_top1 = top1.mean(axis=0)

            la_p1 = lp[m1].mean(axis=0) if m1.any() else np.full(N_PROF, np.nan)
            la_p2 = lp[m2].mean(axis=0) if m2.any() else np.full(N_PROF, np.nan)
            la_p3 = lp[m3].mean(axis=0) if m3.any() else np.full(N_PROF, np.nan)

            mean_q = q.mean(axis=0)
            mean_lq = lq.mean(axis=0)
            std_lq = np.sqrt(np.maximum((lq * lq).mean(axis=0) - mean_lq * mean_lq, 0.0))

            p_sum = p.sum(axis=1, keepdims=True)
            q_sum = q.sum(axis=1, keepdims=True)
            mean_pn = (p / np.maximum(p_sum, 1e-12)).mean(axis=0)
            mean_qn = (q / np.maximum(q_sum, 1e-12)).mean(axis=0)

            mean_v = v.mean(axis=0)
            std_v = np.sqrt(np.maximum((v * v).mean(axis=0) - mean_v * mean_v, 0.0))
            v_p1 = v[m1].mean(axis=0) if m1.any() else np.full(N_PROF, np.nan)
            v_p2 = v[m2].mean(axis=0) if m2.any() else np.full(N_PROF, np.nan)
            v_p3 = v[m3].mean(axis=0) if m3.any() else np.full(N_PROF, np.nan)

            if cnt > 1:
                dv_step = v[1:] - v[:-1]
                mean_dv = dv_step.mean(axis=0)
                mean_adv = np.abs(dv_step).mean(axis=0)
            else:
                mean_dv = np.zeros(N_PROF)
                mean_adv = np.zeros(N_PROF)

            v_row_mean = v.mean(axis=1, keepdims=True)
            mean_vrel = (v - v_row_mean).mean(axis=0)
            sm = _softmax1d(mean_la)
            smq = _softmax1d(mean_lq)

            pos = 0
            for arr10 in (
                mean_a, mean_la, std_la, mean_lr, mean_top1,
                la_p1, la_p2, la_p3,
                mean_q, mean_lq, std_lq,
                mean_pn, mean_qn,
                mean_v, std_v, v_p1, v_p2, v_p3,
                mean_dv, mean_adv, mean_vrel,
                sm, smq,
            ):
                out_buf[pos:pos + 10] = arr10
                pos += 10

            sum_la = mean_la * cnt
            for vals in (
                mean_la / 0.05, mean_la / 0.10, mean_la / 0.25, mean_la / 0.50, mean_la / 1.00,
                sum_la / 1.0, sum_la / 3.0, sum_la / 10.0, sum_la / 30.0,
            ):
                w = _softmax1d(vals)
                ek = float(np.sum(w * PROF_IDX))
                stdk = math.sqrt(max(float(np.sum(w * (PROF_IDX - ek) ** 2)), 0.0))
                ent = float(-np.sum(w * np.log(np.clip(w, 1e-12, 1.0))))
                out_buf[pos] = ek
                out_buf[pos + 1] = stdk
                out_buf[pos + 2] = ent
                pos += 3

            s_la = np.sort(mean_la)
            out_buf[pos:pos + 12] = [
                float(np.argmax(mean_la)),
                _parab_peak(mean_la),
                float(s_la[-1]),
                float(s_la[-1] - s_la[-2]),
                float(np.dot(_W_SLOPE, mean_la)),
                float(np.dot(_W_CURV, mean_la)),
                float(np.argmax(mean_lr)),
                _parab_peak(mean_lr),
                float(np.dot(_W_SLOPE, mean_lr)),
                float(np.dot(_W_CURV, mean_lr)),
                float(np.argmax(mean_top1)),
                float(np.dot(_W_SLOPE, mean_top1)),
            ]
            pos += 12

            out_buf[pos:pos + 9] = np.diff(mean_la); pos += 9
            out_buf[pos:pos + 9] = np.diff(mean_lr); pos += 9
            out_buf[pos:pos + 9] = np.diff(mean_top1); pos += 9

            for vec in (mean_la, mean_lr, mean_top1, mean_v):
                out_buf[pos:pos + 4] = [
                    vec[9] - vec[0],
                    vec[9] - vec[5],
                    vec[7] - vec[3],
                    vec[5] - vec[0],
                ]
                pos += 4

            dis = lp.std(axis=1)
            dis_sum = float(dis.sum())
            m_hard = q[:, 9] < 0.5
            m_easy = ~m_hard

            for tau in (1.0, 0.5):
                z_m = lp / tau
                z_m = z_m - z_m.max(axis=1, keepdims=True)
                e_m = np.exp(z_m)
                w_m = e_m / e_m.sum(axis=1, keepdims=True)
                sk = w_m @ PROF_IDX
                qs = np.percentile(sk, [10, 25, 50, 75, 90])
                out_buf[pos:pos + 13] = [
                    float(sk.mean()),
                    float(sk.std()),
                    float(qs[0]), float(qs[1]), float(qs[2]), float(qs[3]), float(qs[4]),
                    float(sk[m1].mean()) if m1.any() else np.nan,
                    float(sk[m2].mean()) if m2.any() else np.nan,
                    float(sk[m3].mean()) if m3.any() else np.nan,
                    float(np.dot(sk, dis) / dis_sum) if dis_sum > 1e-9 else float(sk.mean()),
                    float(sk[m_hard].mean()) if m_hard.any() else np.nan,
                    float(sk[m_easy].mean()) if m_easy.any() else np.nan,
                ]
                pos += 13

            if dis_sum > 1e-9:
                out_buf[pos:pos + 10] = (lp * dis[:, None]).sum(axis=0) / dis_sum
            else:
                out_buf[pos:pos + 10] = mean_la
            pos += 10
            out_buf[pos:pos + 10] = lp[m_hard].mean(axis=0) if m_hard.any() else np.nan
            pos += 10
            out_buf[pos:pos + 10] = lp[m_easy].mean(axis=0) if m_easy.any() else np.nan
            pos += 10

            for k in _KEY_PROFS:
                lr_k = lr[:, k]
                lp_k = lp[:, k]
                q_lr = np.percentile(lr_k, [10, 25, 50])
                out_buf[pos:pos + 5] = [
                    float((lp_k < -4.0).mean()),
                    float((lp_k < -6.0).mean()),
                    float(q_lr[0]), float(q_lr[1]), float(q_lr[2]),
                ]
                pos += 5

            v_sp = v.std(axis=1)
            is_pass = (act == 361)
            non_pass = ~is_pass
            if non_pass.any():
                ap = act[non_pass]
                y_c = ap // 19
                x_c = ap % 19
                edge = np.minimum(np.minimum(x_c, 18 - x_c), np.minimum(y_c, 18 - y_c)) + 1
                l12 = float((edge <= 2).mean())
                l3 = float((edge == 3).mean())
                l4 = float((edge == 4).mean())
                ctr = float((edge >= 5).mean())
                if len(ap) > 1:
                    dist = np.abs(x_c[1:] - x_c[:-1]) + np.abs(y_c[1:] - y_c[:-1])
                    d_mean = float(dist.mean())
                    d_std = float(dist.std())
                    tenuki = float((dist >= 10).mean())
                else:
                    d_mean, d_std, tenuki = np.nan, np.nan, np.nan
            else:
                l12 = l3 = l4 = ctr = d_mean = d_std = tenuki = np.nan

            out_buf[pos:pos + 15] = [
                float(dis.mean()), float(dis.std()), float(np.percentile(dis, 90)),
                float(v_sp.mean()), float(v_sp.std()),
                float(m_hard.mean()),
                l12, l3, l4, ctr,
                float(is_pass.mean()),
                d_mean, d_std, tenuki,
                float(cnt),
            ]
            pos += 15
            assert pos == N_FEATS

            gidx_list.append(int(gi))
            feat_list.append(out_buf.copy())

    if not gidx_list:
        return np.empty(0, dtype=np.int32), np.empty((0, N_FEATS), dtype=np.float32)
    return np.asarray(gidx_list, dtype=np.int32), np.vstack(feat_list)


def get_lfs_download_urls(tok: str, objs: list[tuple[str, str, int]], batch_size: int = 200) -> list[tuple[str, str, int]]:
    """Resolve direct CDN URLs in batches via Git LFS Batch API."""
    resolved = []
    headers = {
        "Authorization": f"Bearer {tok}",
        "Accept": "application/vnd.git-lfs+json",
        "Content-Type": "application/vnd.git-lfs+json",
    }
    for s in range(0, len(objs), batch_size):
        chunk = objs[s:s + batch_size]
        oid_to_paths = {}
        req_objs = []
        for path, oid, sz in chunk:
            oid_to_paths.setdefault(oid, []).append((path, sz))
            req_objs.append({"oid": oid, "size": sz})
        payload = json.dumps({"operation": "download", "transfers": ["basic"], "objects": req_objs}).encode()
        for attempt in range(5):
            try:
                req = urllib.request.Request(LFS_BATCH_URL, data=payload, headers=headers)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    res = json.loads(resp.read().decode())
                for o in res.get("objects", []):
                    oid = o["oid"]
                    href = o.get("actions", {}).get("download", {}).get("href")
                    if href:
                        for path, sz in oid_to_paths.get(oid, []):
                            resolved.append((path, href, sz))
                break
            except Exception as e:
                wait = 2 * (attempt + 1)
                print(f"[LFS batch retry {attempt+1}] {e}, sleeping {wait}s", flush=True)
                time.sleep(wait)
    return resolved


async def download_cdn_batch(items: list[tuple[str, str, int]], concurrency: int = 64):
    sem = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=concurrency, limit_per_host=concurrency, ttl_dns_cache=300)
    timeout = aiohttp.ClientTimeout(total=60)
    done = [0]
    failed = []
    t0 = time.time()
    total = len(items)

    async def fetch_one(session, rel_path, href, expected_sz):
        dest = os.path.join(HF_DIR, rel_path)
        if os.path.exists(dest) and os.path.getsize(dest) == expected_sz:
            done[0] += 1
            return
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp_dest = dest + ".tmp"
        async with sem:
            for attempt in range(4):
                try:
                    async with session.get(href) as r:
                        if r.status == 200:
                            data = await r.read()
                            if len(data) == expected_sz:
                                with open(tmp_dest, "wb") as f:
                                    f.write(data)
                                os.replace(tmp_dest, dest)
                                done[0] += 1
                                if done[0] % 1000 == 0 or done[0] == total:
                                    el = max(time.time() - t0, 1e-3)
                                    print(
                                        f"  [CDN] {done[0]:,}/{total:,} ({100*done[0]/total:.1f}%) "
                                        f"| {done[0]/el:.1f} files/s | elapsed={el:.1f}s",
                                        flush=True,
                                    )
                                return
                except Exception:
                    pass
                await asyncio.sleep(0.5 * (attempt + 1))
        failed.append(rel_path)

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        await asyncio.gather(*(fetch_one(session, p, h, sz) for p, h, sz in items))
    return failed


def main():
    t0 = time.time()
    tok = (Path.home() / ".cache/huggingface/token").read_text().strip()
    print(f"[Step 1-FAST] Starting LFS-Batch CDN download + HumanSL10 aggregation (N_FEATS={N_FEATS})", flush=True)

    # Ensure core files exist (fast no-op if already downloaded)
    core_patterns = [
        "cache/games_meta.parquet",
        "data/test/*",
        "features/se.parquet",
        "features/v2_f35.parquet",
        "features/v2_f35_opponent.parquet",
        "features/v2_m45_snapshot.parquet",
        "runs/opponent_manifests/*",
        "runs/opponent_a1/*",
        "runs/opponent_sel/*",
        "runs/m45se_game/*",
        "runs/m45se_set/*",
        "runs/m45se_set_reg/*",
    ]
    if not os.path.exists(f"{HF_DIR}/features/v2_m45_snapshot.parquet"):
        print("[Step 1A] Downloading core parquets & runs...", flush=True)
        snapshot_download(repo_id=REPO_ID, repo_type="dataset", allow_patterns=core_patterns, local_dir=HF_DIR, max_workers=16)
    else:
        print("[Step 1A] Core parquets already present, skipping.", flush=True)

    # Step 1B: Instant single-call listing of ALL humansl10_target/shard*/*.npz via ?blobs=true (~2s!)
    print("[Step 1B] Listing humansl10_target/shard* LFS objects via single ?blobs=true API call...", flush=True)
    t_list = time.time()
    meta_url = f"https://huggingface.co/api/datasets/{REPO_ID}?blobs=true"
    req = urllib.request.Request(meta_url, headers={"Authorization": f"Bearer {tok}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        repo_data = json.loads(resp.read().decode())
    missing_objs = []
    total_npz = 0
    for s in repo_data.get("siblings", []):
        fn = s["rfilename"]
        if fn.startswith("humansl10_target/shard") and fn.endswith(".npz") and s.get("lfs"):
            total_npz += 1
            lfs = s["lfs"]
            dest = os.path.join(HF_DIR, fn)
            if not (os.path.exists(dest) and os.path.getsize(dest) == lfs["size"]):
                missing_objs.append((fn, lfs["sha256"], lfs["size"]))
    print(f"[Step 1B] Listed {total_npz:,} npz files in {time.time()-t_list:.1f}s (need to download: {len(missing_objs):,})", flush=True)

    # Download in mega-chunks of 4,000 so signed URLs never expire
    t_dl = time.time()
    all_failed = []
    mega = 4000
    for s in range(0, len(missing_objs), mega):
        sub = missing_objs[s:s + mega]
        t_u = time.time()
        resolved = get_lfs_download_urls(tok, sub, batch_size=500)
        print(f"[Step 1B] Resolved {len(resolved):,} CDN URLs in {time.time()-t_u:.1f}s (chunk {s//mega + 1})", flush=True)
        failed = asyncio.run(download_cdn_batch(resolved, concurrency=96))
        all_failed.extend(failed)

    if all_failed:
        print(f"[Step 1B] Retrying {len(all_failed)} failed files...", flush=True)
        retry_map = {p: (p, oid, sz) for p, oid, sz in missing_objs}
        retry_objs = [retry_map[p] for p in all_failed if p in retry_map]
        resolved = get_lfs_download_urls(tok, retry_objs, batch_size=100)
        still_failed = asyncio.run(download_cdn_batch(resolved, concurrency=32))
        print(f"[Step 1B] Still failed after retry: {len(still_failed)}", flush=True)
    print(f"[Step 1B] All CDN downloads finished in {time.time()-t_dl:.1f}s!", flush=True)

    # Step 1C: Parallel aggregation across 12 CPU cores
    npz_files = sorted(glob.glob(f"{HF_DIR}/humansl10_target/shard*/part_*.npz"))
    print(f"[Step 1C] Aggregating {len(npz_files):,} HumanSL npz files into ({N_GAMES}, {N_FEATS}) float32...", flush=True)
    t_c = time.time()

    X_hsl = np.full((N_GAMES, N_FEATS), np.nan, dtype=np.float32)
    has_hsl = np.zeros(N_GAMES, dtype=np.uint8)

    n_workers = min(12, os.cpu_count() or 4)
    batch_size = 128
    batches = [npz_files[i:i + batch_size] for i in range(0, len(npz_files), batch_size)]

    done_files = 0
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for bi, (g_arr, f_arr) in enumerate(ex.map(process_npz_batch, batches)):
            if len(g_arr) > 0:
                X_hsl[g_arr] = f_arr
                has_hsl[g_arr] = 1
            done_files += len(batches[bi])
            if (bi + 1) % 20 == 0 or bi + 1 == len(batches):
                cov_tr = has_hsl[:1_000_000].sum()
                cov_te = has_hsl[1_000_000:].sum()
                print(
                    f"  [agg] {done_files:,}/{len(npz_files):,} files | "
                    f"train={cov_tr:,}/1M ({100*cov_tr/1e6:.2f}%) | "
                    f"test={cov_te:,}/10k ({100*cov_te/1e4:.2f}%) | "
                    f"elapsed={time.time()-t_c:.1f}s",
                    flush=True,
                )

    np.save(f"{CACHE_DIR}/hsl_target_feats.npy", X_hsl)
    np.save(f"{CACHE_DIR}/hsl_target_mask.npy", has_hsl)
    with open(f"{CACHE_DIR}/hsl_target_cols.json", "w") as fp:
        json.dump(FEAT_NAMES, fp, indent=2)

    summary = {
        "n_npz_files": len(npz_files),
        "n_feats": N_FEATS,
        "train_covered": int(has_hsl[:1_000_000].sum()),
        "test_covered": int(has_hsl[1_000_000:].sum()),
        "test_missing": int((has_hsl[1_000_000:] == 0).sum()),
        "nan_rate_among_covered": round(float(np.isnan(X_hsl[has_hsl == 1]).mean()), 5),
        "total_sec": round(time.time() - t0, 1),
    }
    with open(f"{CACHE_DIR}/step1_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)
    print(f"[Step 1 DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
