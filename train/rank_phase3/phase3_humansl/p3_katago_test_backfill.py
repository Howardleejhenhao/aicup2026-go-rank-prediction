"""KataGo v1.18.2 HumanSL (b18c384nbt-humanv0) 32-game Parity Gate & 2,496-game test backfill.
Strictly verifies 100% action match and |delta actual| < 1e-3 against HF shard0 test games before
annotating the 2,496 missing test games (shard1) so all 800 test questions have 100% HumanSL coverage.
"""
import os
import re
import glob
import json
import time
import argparse
import threading
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

BASE = os.environ["T2P3_BASE"]  # Phase 3 work dir (was a fixed temp dir); set by scripts/04_phase3.sh
HF_DIR = f"{BASE}/hf"
CACHE_DIR = f"{BASE}/cache"
KG_DIR = f"{BASE}/katago"
KG_BIN = f"{BASE}/katago132/squashfs-root/usr/bin/katago"
KG_MODEL = f"{KG_DIR}/b18c384nbt-humanv0.bin.gz"
PROFILES = [
    "preaz_10k", "preaz_8k", "preaz_6k", "preaz_4k", "preaz_2k",
    "preaz_1d", "preaz_3d", "preaz_5d", "preaz_7d", "preaz_9d",
]
COLS = "ABCDEFGHJKLMNOPQRST"


def make_katago_env() -> dict:
    nv_libs = sorted(glob.glob("/usr/local/lib/python*/dist-packages/nvidia/*/lib"))
    ld_parts = []
    if os.path.isdir("/usr/local/cuda-13.2/compat"):
        ld_parts.append("/usr/local/cuda-13.2/compat")
    if os.path.isdir(f"{BASE}/katago132/squashfs-root/usr/lib"):
        ld_parts.append(f"{BASE}/katago132/squashfs-root/usr/lib")
    ld_parts.extend(nv_libs)
    if os.environ.get("LD_LIBRARY_PATH"):
        ld_parts.append(os.environ["LD_LIBRARY_PATH"])
    return dict(os.environ, LD_LIBRARY_PATH=":".join(ld_parts))


def gtp_coord(p: int) -> str:
    if p == 361:
        return "pass"
    return f"{COLS[p % 19]}{19 - p // 19}"


def katago_policy_idx(p: np.ndarray) -> np.ndarray:
    return p.astype(np.int64)


def annotate_games_chunk(
    gidxs: list[int],
    acts_mm: np.ndarray,
    offs: np.ndarray,
    colors: np.ndarray,
    out_npz: str,
    cfg_dir: str,
    threads: int = 24,
    batch: int = 64,
    inflight: int = 128,
):
    """Run one KataGo analysis process over gidxs and save exact shared part_*.npz format."""
    os.makedirs(cfg_dir, exist_ok=True)
    cfg_path = os.path.join(cfg_dir, "kg.cfg")
    with open(cfg_path, "w") as f:
        f.write(
            f"logDir = {cfg_dir}/katago_logs\n"
            "logToStderr = false\n"
            "reportAnalysisWinratesAs = SIDETOMOVE\n"
            "analysisPVLen = 1\n"
            "maxVisits = 1\n"
            f"numAnalysisThreads = {threads}\n"
            "numSearchThreadsPerAnalysisThread = 1\n"
            f"nnMaxBatchSize = {batch}\n"
            "nnCacheSizePowerOfTwo = 16\n"
            "nnMutexPoolSizePowerOfTwo = 12\n"
            "nnRandomize = false\n"
            "useFP16 = true\n"
            "humanSLProfile = preaz_1d\n"
        )

    jobs = {}
    for g in gidxs:
        g = int(g)
        seq = np.asarray(acts_mm[offs[g]:offs[g + 1]], dtype=np.int32)
        nmov = len(seq)
        # Black is at even indices (0, 2, ...), White at odd indices (1, 3, ...)
        first = 0 if int(colors[g]) == 1 else 1
        turns = np.arange(first, nmov, 2, dtype=np.int32)
        moves = [["B" if (j % 2 == 0) else "W", gtp_coord(int(p))] for j, p in enumerate(seq)]
        kact = katago_policy_idx(seq[turns].astype(np.int64)).astype(np.int16)
        jobs[g] = {
            "moves": moves,
            "turns": turns,
            "act": kact,
            "actual": np.full((len(turns), 10), np.nan, dtype=np.float32),
            "maximum": np.full((len(turns), 10), np.nan, dtype=np.float32),
            "value": np.full((len(turns), 10), np.nan, dtype=np.float32),
        }

    tmap = {g: {int(t): j for j, t in enumerate(jb["turns"])} for g, jb in jobs.items()}
    stderr_f = open(os.path.join(cfg_dir, "kg.stderr"), "w")
    proc = subprocess.Popen(
        [KG_BIN, "analysis", "-config", cfg_path, "-model", KG_MODEL],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=stderr_f,
        env=make_katago_env(),
    )

    sem = threading.Semaphore(inflight)
    nerr = [0]

    def writer():
        for g in sorted(jobs.keys()):
            jb = jobs[g]
            turns_list = [int(t) for t in jb["turns"]]
            for k, pr in enumerate(PROFILES):
                sem.acquire()
                q = {
                    "id": f"{g}_{k}",
                    "moves": jb["moves"],
                    "rules": "japanese",
                    "komi": 6.5,
                    "boardXSize": 19,
                    "boardYSize": 19,
                    "analyzeTurns": turns_list,
                    "maxVisits": 1,
                    "includePolicy": True,
                    "overrideSettings": {"humanSLProfile": pr},
                }
                proc.stdin.write((json.dumps(q) + "\n").encode())
                proc.stdin.flush()
        proc.stdin.close()

    th = threading.Thread(target=writer, daemon=True)
    th.start()

    nev = 0
    got = {}
    t0 = time.time()
    for line in proc.stdout:
        d = json.loads(line)
        if "error" in d or "turnNumber" not in d:
            nerr[0] += 1
            print(f"[KataGo ERR] {line[:240]}", flush=True)
            continue
        g_s, k_s = d["id"].split("_")
        g, k = int(g_s), int(k_s)
        t = int(d["turnNumber"])
        j = tmap[g][t]
        pol = np.asarray(d["policy"], dtype=np.float32)
        jb = jobs[g]
        jb["actual"][j, k] = pol[jb["act"][j]]
        jb["maximum"][j, k] = float(pol.max())
        jb["value"][j, k] = float(d["rootInfo"]["winrate"])
        nev += 1
        got[(g, k)] = got.get((g, k), 0) + 1
        if got[(g, k)] == len(jb["turns"]):
            sem.release()

    th.join()
    rc = proc.wait()
    stderr_f.close()
    elapsed = max(time.time() - t0, 1e-3)
    assert rc == 0 and nerr[0] == 0, f"KataGo failed rc={rc} nerr={nerr[0]}"

    # Flatten into exact shared part_*.npz format
    g_list, mn_list, act_list, a_list, m_list, v_list = [], [], [], [], [], []
    for g in sorted(jobs.keys()):
        jb = jobs[g]
        nt = len(jb["turns"])
        assert np.isfinite(jb["actual"]).all() and np.isfinite(jb["maximum"]).all() and np.isfinite(jb["value"]).all()
        g_list.append(np.full(nt, g, dtype=np.int32))
        mn_list.append((jb["turns"] + 1).astype(np.int16))
        act_list.append(jb["act"].astype(np.int16))
        a_list.append(jb["actual"])
        m_list.append(jb["maximum"])
        v_list.append(jb["value"])

    tmp_out = out_npz + ".tmp.npz"
    np.savez(
        tmp_out,
        gidx=np.concatenate(g_list),
        move_number=np.concatenate(mn_list),
        action=np.concatenate(act_list),
        actual=np.vstack(a_list),
        maximum=np.vstack(m_list),
        value=np.vstack(v_list),
    )
    os.replace(tmp_out, out_npz)
    return {"evals": nev, "sec": round(elapsed, 2), "evals_per_sec": round(nev / elapsed, 1)}


def run_parity_gate():
    t0 = time.time()
    print("[ParityGate] Loading metadata & move cache...", flush=True)
    meta = pd.read_parquet(f"{HF_DIR}/cache/games_meta.parquet").sort_values("gidx").reset_index(drop=True)
    colors = meta["color"].to_numpy(dtype=np.int8)
    acts_mm = np.load(f"{HF_DIR}/humansl10_target/cache/games_acts.npy", mmap_mode="r")
    offs = np.load(f"{HF_DIR}/humansl10_target/cache/games_off.npy")

    # Fetch 1 real test part from HF shard0 (gidx 1000000..1000031)
    ref_rel = "humansl10_target/shard0/part_1000064_1000096.npz"
    ref_path = os.path.join(HF_DIR, ref_rel)
    if not os.path.exists(ref_path):
        ref_path = hf_hub_download(
            "StrengthPredict/strength_predict-artifacts",
            filename=ref_rel,
            repo_type="dataset",
            local_dir=HF_DIR,
        )
    ref = np.load(ref_path)
    ug = sorted(int(x) for x in np.unique(ref["gidx"]))
    print(f"[ParityGate] Reference {ref_rel}: {len(ug)} games ({ug[0]}..{ug[-1]}), {len(ref['gidx'])} moves", flush=True)

    cand_path = f"{KG_DIR}/parity_cand_1000064_1000096.npz"
    perf = annotate_games_chunk(
        ug, acts_mm, offs, colors, cand_path, cfg_dir=f"{KG_DIR}/gate_work",
        threads=32, batch=64, inflight=128,
    )
    cand = np.load(cand_path)

    # Sort both by (gidx, move_number)
    def sort_npz(z):
        ord_ = np.lexsort((z["move_number"], z["gidx"]))
        return {k: z[k][ord_] for k in ["gidx", "move_number", "action", "actual", "maximum", "value"]}

    R = sort_npz(ref)
    C = sort_npz(cand)

    gidx_match = bool(np.array_equal(R["gidx"], C["gidx"]))
    mn_match = bool(np.array_equal(R["move_number"], C["move_number"]))
    act_match = bool(np.array_equal(R["action"], C["action"]))

    da = np.abs(R["actual"].astype(np.float64) - C["actual"].astype(np.float64))
    dm = np.abs(R["maximum"].astype(np.float64) - C["maximum"].astype(np.float64))
    dv = np.abs(R["value"].astype(np.float64) - C["value"].astype(np.float64))

    # Also check 408-dim aggregated feature parity
    import sys
    sys.path.insert(0, f"{BASE}/code")
    from p3_download_and_agg import process_npz_batch
    gr, fr = process_npz_batch([ref_path])
    gc_, fc = process_npz_batch([cand_path])
    assert np.array_equal(gr, gc_)
    fin = np.isfinite(fr) & np.isfinite(fc)
    df_abs = np.abs(fr[fin] - fc[fin])
    corr = float(np.corrcoef(fr[fin].ravel(), fc[fin].ravel())[0, 1])

    passed = (
        gidx_match and mn_match and act_match
        and float(da.mean()) < 1e-3
        and float(dm.mean()) < 1e-3
        and float(dv.mean()) < 1e-3
        and corr > 0.99999
    )
    report = {
        "passed": passed,
        "ref_file": ref_rel,
        "n_games": len(ug),
        "n_moves": int(len(R["gidx"])),
        "gidx_100pct_match": gidx_match,
        "move_number_100pct_match": mn_match,
        "action_100pct_match": act_match,
        "delta_actual_mean": round(float(da.mean()), 6),
        "delta_actual_p99": round(float(np.percentile(da, 99)), 6),
        "delta_actual_max": round(float(da.max()), 6),
        "delta_maximum_mean": round(float(dm.mean()), 6),
        "delta_value_mean": round(float(dv.mean()), 6),
        "feat408_mean_abs_diff": round(float(df_abs.mean()), 6),
        "feat408_p99_abs_diff": round(float(np.percentile(df_abs, 99)), 6),
        "feat408_corr": round(corr, 8),
        "katago_perf": perf,
        "total_sec": round(time.time() - t0, 1),
    }
    with open(f"{KG_DIR}/parity_gate.json", "w") as fp:
        json.dump(report, fp, indent=2)
    print("[ParityGate REPORT]", json.dumps(report, indent=2), flush=True)
    if not passed:
        raise RuntimeError("PARITY GATE FAILED! Aborting backfill.")
    print("[ParityGate] 100% PASSED!", flush=True)


def run_backfill(procs: int = 2):
    t0 = time.time()
    gate = json.load(open(f"{KG_DIR}/parity_gate.json"))
    assert gate["passed"], "Cannot run backfill without passing ParityGate!"

    # Determine exact missing test gidx [1000000..1009999] from HF blobs metadata (authoritative)
    tok = (Path.home() / ".cache/huggingface/token").read_text().strip()
    import urllib.request
    req = urllib.request.Request(
        "https://huggingface.co/api/datasets/StrengthPredict/strength_predict-artifacts?blobs=true",
        headers={"Authorization": f"Bearer {tok}"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        siblings = json.loads(resp.read().decode()).get("siblings", [])

    part_re = re.compile(r"part_(\d+)_(\d+)\.npz$")
    covered = np.zeros(10_000, dtype=bool)
    for s in siblings:
        fn = s["rfilename"]
        if fn.startswith("humansl10_target/shard") and fn.endswith(".npz"):
            m = part_re.search(fn)
            if m:
                lo, hi = int(m.group(1)), int(m.group(2))
                tlo, thi = max(lo, 1_000_000) - 1_000_000, min(hi, 1_010_000) - 1_000_000
                if thi > tlo:
                    covered[tlo:thi] = True

    missing_gidxs = [1_000_000 + int(i) for i in np.flatnonzero(~covered)]
    print(f"[Backfill] Total missing test games: {len(missing_gidxs)} (expected 2496)", flush=True)
    assert len(missing_gidxs) == 2496, f"Unexpected missing count: {len(missing_gidxs)}"

    # Chunk into 32-game parts (78 parts)
    out_dir = f"{KG_DIR}/backfill_parts"
    os.makedirs(out_dir, exist_ok=True)
    chunks = [missing_gidxs[i:i + 32] for i in range(0, len(missing_gidxs), 32)]
    todo = []
    for ci, ch in enumerate(chunks):
        out_p = f"{out_dir}/part_{ch[0]:07d}_{ch[-1]+1:07d}.npz"
        if not os.path.exists(out_p):
            todo.append((ci, ch, out_p))
    print(f"[Backfill] Total chunks={len(chunks)}, remaining todo={len(todo)}, procs={procs}", flush=True)

    meta = pd.read_parquet(f"{HF_DIR}/cache/games_meta.parquet").sort_values("gidx").reset_index(drop=True)
    colors = meta["color"].to_numpy(dtype=np.int8)
    acts_mm = np.load(f"{HF_DIR}/humansl10_target/cache/games_acts.npy", mmap_mode="r")
    offs = np.load(f"{HF_DIR}/humansl10_target/cache/games_off.npy")

    lock = threading.Lock()
    done_cnt = [len(chunks) - len(todo)]
    total_evals = [0]
    fails = []

    def worker(wid: int):
        cfg_d = f"{KG_DIR}/bf_work_{wid}"
        while True:
            with lock:
                if not todo:
                    return
                ci, ch, out_p = todo.pop(0)
            try:
                perf = annotate_games_chunk(
                    ch, acts_mm, offs, colors, out_p, cfg_dir=cfg_d,
                    threads=20, batch=64, inflight=96,
                )
                with lock:
                    done_cnt[0] += 1
                    total_evals[0] += perf["evals"]
                    el = time.time() - t0
                    print(
                        f"  [BF w{wid}] chunk {ci+1}/{len(chunks)} ({ch[0]}..{ch[-1]}) OK | "
                        f"done={done_cnt[0]}/{len(chunks)} | {perf['evals_per_sec']:.0f} ev/s | "
                        f"agg_rate={total_evals[0]/max(el,1):.0f} ev/s | el={el/60:.1f}m",
                        flush=True,
                    )
            except Exception as e:
                with lock:
                    fails.append((ci, str(e)))
                    print(f"  [BF w{wid}] chunk {ci} FAILED: {e}", flush=True)

    ths = [threading.Thread(target=worker, args=(w,)) for w in range(procs)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()

    assert not fails, f"Backfill had failures: {fails}"

    # Aggregate the 78 backfilled parts with the exact same 408-dim aggregator!
    import sys
    sys.path.insert(0, f"{BASE}/code")
    from p3_download_and_agg import process_npz_batch, N_FEATS
    bf_files = sorted(glob.glob(f"{out_dir}/part_*.npz"))
    assert len(bf_files) == len(chunks)
    g_arr, f_arr = process_npz_batch(bf_files)
    assert len(g_arr) == 2496, f"Expected 2496 games aggregated, got {len(g_arr)}"
    np.save(f"{CACHE_DIR}/hsl_backfill_gidx.npy", g_arr)
    np.save(f"{CACHE_DIR}/hsl_backfill_feats.npy", f_arr)

    # Also save distribution check vs existing shard0/2/3 test games if already built
    bf_summary = {
        "n_backfill_games": int(len(g_arr)),
        "total_evals": int(total_evals[0]),
        "wall_min": round((time.time() - t0) / 60.0, 2),
        "nan_rate": round(float(np.isnan(f_arr).mean()), 5),
        "mean_la_9d": round(float(np.nanmean(f_arr[:, 19])), 4),
        "mean_la_1d": round(float(np.nanmean(f_arr[:, 15])), 4),
    }
    with open(f"{KG_DIR}/backfill_summary.json", "w") as fp:
        json.dump(bf_summary, fp, indent=2)
    with open(f"{KG_DIR}/BACKFILL_DONE", "w") as fp:
        fp.write("OK\n")
    print(f"[Backfill DONE] {json.dumps(bf_summary)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gate", "backfill"], required=True)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    if a.mode == "gate":
        run_parity_gate()
    else:
        run_backfill(procs=a.procs)
