"""Step 1D: Build aligned base caches (f35, opp, se, m45_extra, meta), exact 200k paired val questions,
800 test questions, verify 0/10 cross-fold player overlap, run opponent_a1 & opponent_sel verification
and test inference, and audit HumanSL/m45 coverage across val & test questions.
"""
import os
import gc
import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb

BASE = os.environ["T2P3_BASE"]  # Phase 3 work dir (was a fixed temp dir); set by scripts/04_phase3.sh
HF = f"{BASE}/hf"
CACHE = f"{BASE}/cache"
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
RANK_TO_IDX = {r: i for i, r in enumerate(RANKS)}
N_GAMES = 1_010_000


def build_by_names(X_tgt, X_opp, X_meta, col_names, fnames, qidx, n_arr, use_raw_mean=False):
    Q = len(n_arr)
    tgt_cols = col_names["tgt_cols"]
    opp_cols = col_names["opp_cols"]
    t_map = {c: j for j, c in enumerate(tgt_cols)}
    o_map = {c: j for j, c in enumerate(opp_cols)}
    meta_map = {"color": 0, "hd_mean": 1, "hd": 1, "nmov_mean": 2, "nmov": 2, "nply_mean": 3, "nply": 3, "onply_mean": 4, "onply": 4}
    m_tgt_pos, m_tgt_ci = [], []
    s_tgt_pos, s_tgt_ci = [], []
    cnt_tgt_pos, cnt_tgt_ci = [], []
    om_opp_pos, om_opp_ci = [], []
    os_opp_pos, os_opp_ci = [], []
    ocnt_opp_pos, ocnt_opp_ci = [], []
    meta_pos, meta_ci = [], []
    ng_pos = []

    for p, fn in enumerate(fnames):
        if fn in meta_map:
            meta_pos.append(p); meta_ci.append(meta_map[fn])
        elif fn == "n_games":
            ng_pos.append(p)
        elif fn.startswith("m_") and fn[2:] in t_map:
            m_tgt_pos.append(p); m_tgt_ci.append(t_map[fn[2:]])
        elif fn.startswith("s_") and fn[2:] in t_map:
            s_tgt_pos.append(p); s_tgt_ci.append(t_map[fn[2:]])
        elif fn.startswith("cnt_") and fn[4:] in t_map:
            cnt_tgt_pos.append(p); cnt_tgt_ci.append(t_map[fn[4:]])
        elif fn.startswith("om_") and fn[3:] in o_map:
            om_opp_pos.append(p); om_opp_ci.append(o_map[fn[3:]])
        elif fn.startswith("os_") and fn[3:] in o_map:
            os_opp_pos.append(p); os_opp_ci.append(o_map[fn[3:]])
        elif fn.startswith("ocnt_") and fn[5:] in o_map:
            ocnt_opp_pos.append(p); ocnt_opp_ci.append(o_map[fn[5:]])
        else:
            raise ValueError(f"Unmapped feature {p}: {fn}")

    out = np.empty((Q, len(fnames)), dtype=np.float32)
    m_tgt_pos = np.array(m_tgt_pos); m_tgt_ci = np.array(m_tgt_ci)
    s_tgt_pos = np.array(s_tgt_pos); s_tgt_ci = np.array(s_tgt_ci)
    cnt_tgt_pos = np.array(cnt_tgt_pos); cnt_tgt_ci = np.array(cnt_tgt_ci)
    om_opp_pos = np.array(om_opp_pos); om_opp_ci = np.array(om_opp_ci)
    os_opp_pos = np.array(os_opp_pos); os_opp_ci = np.array(os_opp_ci)
    ocnt_opp_pos = np.array(ocnt_opp_pos); ocnt_opp_ci = np.array(ocnt_opp_ci)

    for i in range(Q):
        k = int(n_arr[i])
        idx = qidx[i, :k]
        vt = X_tgt[idx]
        vo = X_opp[idx]
        vm = X_meta[idx]
        with np.errstate(all="ignore"):
            if use_raw_mean:
                tm = np.mean(vt, axis=0)
                ts = np.std(vt, axis=0, ddof=0)
                om = np.mean(vo, axis=0)
                os_ = np.std(vo, axis=0, ddof=0)
            else:
                tm = np.nanmean(vt, axis=0)
                ts = np.nanstd(vt, axis=0, ddof=0)
                om = np.nanmean(vo, axis=0)
                os_ = np.nanstd(vo, axis=0, ddof=0)
            mm = np.nanmean(vm, axis=0)
        if len(m_tgt_pos): out[i, m_tgt_pos] = tm[m_tgt_ci]
        if len(s_tgt_pos): out[i, s_tgt_pos] = ts[s_tgt_ci]
        if len(cnt_tgt_pos): out[i, cnt_tgt_pos] = np.isfinite(vt[:, cnt_tgt_ci]).sum(axis=0).astype(np.float32)
        if len(om_opp_pos): out[i, om_opp_pos] = om[om_opp_ci]
        if len(os_opp_pos): out[i, os_opp_pos] = os_[os_opp_ci]
        if len(ocnt_opp_pos): out[i, ocnt_opp_pos] = np.isfinite(vo[:, ocnt_opp_ci]).sum(axis=0).astype(np.float32)
        for p, ci in zip(meta_pos, meta_ci):
            out[i, p] = mm[ci]
        for p in ng_pos:
            out[i, p] = float(k)
    return out


def main():
    t0 = time.time()
    print("[BuildCache] Loading games_meta.parquet...", flush=True)
    meta = pd.read_parquet(f"{HF}/cache/games_meta.parquet").sort_values("gidx").reset_index(drop=True)
    assert len(meta) == N_GAMES and (meta["gidx"].to_numpy() == np.arange(N_GAMES)).all()
    meta["rank_idx"] = meta["rank_idx"].astype(np.int32)

    # 1. X_tgt (f35 805 + se 74 = 879) & X_meta (color, hd, nmov, nply, onply)
    print("[BuildCache] Loading v2_f35.parquet + se.parquet...", flush=True)
    f35 = pd.read_parquet(f"{HF}/features/v2_f35.parquet")
    f35_cols = [c for c in f35.columns if c not in ("gidx", "nply")]
    assert len(f35_cols) == 805
    se = pd.read_parquet(f"{HF}/features/se.parquet")
    se_cols = [c for c in se.columns if c != "gidx"]
    assert len(se_cols) == 74

    X_tgt = np.full((N_GAMES, 879), np.nan, dtype=np.float32)
    X_meta = np.full((N_GAMES, 5), np.nan, dtype=np.float32)
    X_meta[:, 0] = meta["color"].to_numpy(dtype=np.float32)
    X_meta[:, 1] = meta["hd"].to_numpy(dtype=np.float32)
    X_meta[:, 2] = meta["nmov"].to_numpy(dtype=np.float32)

    g_f35 = f35["gidx"].to_numpy(dtype=np.int64)
    X_tgt[g_f35, :805] = f35[f35_cols].to_numpy(dtype=np.float32)
    X_meta[g_f35, 3] = f35["nply"].to_numpy(dtype=np.float32)
    del f35; gc.collect()

    g_se = se["gidx"].to_numpy(dtype=np.int64)
    X_tgt[g_se, 805:] = se[se_cols].to_numpy(dtype=np.float32)
    del se; gc.collect()
    np.save(f"{CACHE}/X_tgt.npy", X_tgt)

    # 2. X_opp (v2_f35_opponent 805)
    print("[BuildCache] Loading v2_f35_opponent.parquet...", flush=True)
    opp = pd.read_parquet(f"{HF}/features/v2_f35_opponent.parquet")
    opp_cols = [c for c in opp.columns if c not in ("gidx", "nply")]
    assert len(opp_cols) == 805
    X_opp = np.full((N_GAMES, 805), np.nan, dtype=np.float32)
    g_opp = opp["gidx"].to_numpy(dtype=np.int64)
    X_opp[g_opp] = opp[opp_cols].to_numpy(dtype=np.float32)
    X_meta[g_opp, 4] = opp["nply"].to_numpy(dtype=np.float32)
    del opp; gc.collect()
    np.save(f"{CACHE}/X_opp.npy", X_opp)
    np.save(f"{CACHE}/X_meta.npy", X_meta)

    # 3. X_m45_extra (10 extra strong teachers 7D..16D x 23 stats = 230 cols)
    print("[BuildCache] Loading v2_m45_snapshot.parquet...", flush=True)
    m45 = pd.read_parquet(f"{HF}/features/v2_m45_snapshot.parquet")
    f35_set = set(f35_cols)
    m45_extra_cols = [c for c in m45.columns if c not in ("gidx", "nply") and c not in f35_set]
    print(f"  v2_m45_snapshot rows={len(m45):,}, extra10_cols={len(m45_extra_cols)}", flush=True)
    X_m45 = np.full((N_GAMES, len(m45_extra_cols)), np.nan, dtype=np.float32)
    has_m45 = np.zeros(N_GAMES, dtype=np.uint8)
    g_m45 = m45["gidx"].to_numpy(dtype=np.int64)
    X_m45[g_m45] = m45[m45_extra_cols].to_numpy(dtype=np.float32)
    has_m45[g_m45] = 1
    del m45; gc.collect()
    np.save(f"{CACHE}/X_m45_extra.npy", X_m45)
    np.save(f"{CACHE}/has_m45.npy", has_m45)

    col_names = {
        "tgt_cols": f35_cols + se_cols,
        "opp_cols": opp_cols,
        "m45_extra_cols": m45_extra_cols,
    }
    with open(f"{CACHE}/col_names.json", "w") as fp:
        json.dump(col_names, fp)

    # 4. Exact 200k paired val questions + 0/10 cross-fold player overlap check
    print("[BuildCache] Assembling exact 200k paired val questions & verifying 0/10 fold overlap...", flush=True)
    qidx_l, n_l, y_l, f_l, pid_l, a1_L_l = [], [], [], [], [], []
    fold_pids = []
    for f in range(5):
        zf = np.load(f"{HF}/runs/opponent_a1/fold_{f}/pred_eval.npz", allow_pickle=True)
        qidx_l.append(zf["qidx"].astype(np.int32))
        n_l.append(zf["n"].astype(np.int32))
        y_l.append(zf["y"].astype(np.int64))
        f_l.append(np.full(len(zf["y"]), f, dtype=np.int32))
        a1_L_l.append(zf["L"].astype(np.float64))
        # Recover player_id from first game of each question
        pids = meta["player_id"].to_numpy()[zf["qidx"][:, 0]]
        pid_l.append(pids)
        fold_pids.append(set(pids.tolist()))
    for i in range(5):
        for j in range(i + 1, 5):
            ov = len(fold_pids[i] & fold_pids[j])
            assert ov == 0, f"LEAKAGE! fold {i} & {j} share {ov} players!"
    print(f"  ZERO-LEAKAGE ASSERT PASSED: 0/10 cross-fold player overlaps across {sum(len(s) for s in fold_pids):,} unique val players!", flush=True)

    val_qidx = np.concatenate(qidx_l, axis=0)
    val_n = np.concatenate(n_l, axis=0)
    val_y = np.concatenate(y_l, axis=0)
    val_fold = np.concatenate(f_l, axis=0)
    val_pid = np.concatenate(pid_l, axis=0)
    np.savez(
        f"{CACHE}/val_questions_200k.npz",
        qidx=val_qidx, n=val_n, y=val_y, fold=val_fold, pid=val_pid,
    )

    # 5. Exact 800 test questions aligned to sample_submission_rank.csv
    sample = pd.read_csv(f"{HF}/data/test/sample_submission_rank.csv")
    test_meta = meta[meta["split"] != "train"].copy()
    qid_to_gidx = {}
    for qid, gdf in test_meta.groupby("qid", sort=False):
        qid_to_gidx[str(qid)] = gdf.sort_values("gidx")["gidx"].to_numpy(dtype=np.int32)
    test_qid = sample["question_id"].astype(str).to_numpy()
    test_qidx = np.full((len(test_qid), 20), -1, dtype=np.int32)
    test_n = np.zeros(len(test_qid), dtype=np.int32)
    for i, qid in enumerate(test_qid):
        g = qid_to_gidx[qid]
        test_qidx[i, :len(g)] = g
        test_n[i] = len(g)
    np.savez(f"{CACHE}/test_questions.npz", qid=test_qid, qidx=test_qidx, n=test_n)
    print(f"  Built test_questions.npz: {len(test_qid)} questions, total games={test_n.sum()}", flush=True)

    # 6. Verify & infer opponent_a1 and opponent_sel (bit-exact vs Phase 2)
    for run_name, out_name in [("opponent_a1", "opp_a1_oof_and_test.npz"), ("opponent_sel", "opp_sel_oof_and_test.npz")]:
        oof_list = []
        te_folds = np.zeros((5, len(test_n)), dtype=np.float64)
        diffs = []
        for f in range(5):
            fnames = json.load(open(f"{HF}/runs/{run_name}/fold_{f}/feature_names.json"))
            zf = np.load(f"{HF}/runs/{run_name}/fold_{f}/pred_eval.npz", allow_pickle=True)
            bst = lgb.Booster(model_file=f"{HF}/runs/{run_name}/fold_{f}/model.txt")
            sub = np.arange(0, 1000, 5)
            X_nm = build_by_names(X_tgt, X_opp, X_meta, col_names, fnames, zf["qidx"][sub], zf["n"][sub], use_raw_mean=False)
            d_nm = float(np.abs(bst.predict(X_nm) - zf["L"][sub]).max())
            use_raw = False
            best_d = d_nm
            if d_nm > 1e-4:
                X_rm = build_by_names(X_tgt, X_opp, X_meta, col_names, fnames, zf["qidx"][sub], zf["n"][sub], use_raw_mean=True)
                d_rm = float(np.abs(bst.predict(X_rm) - zf["L"][sub]).max())
                if d_rm < d_nm:
                    use_raw = True
                    best_d = d_rm
            X_te = build_by_names(X_tgt, X_opp, X_meta, col_names, fnames, test_qidx, test_n, use_raw_mean=use_raw)
            te_folds[f] = bst.predict(X_te)
            oof_list.append(zf["L"].astype(np.float64))
            diffs.append(best_d)
            print(f"  {run_name} f{f} (raw={use_raw}): max|diff|={best_d:.3e}", flush=True)
        np.savez(f"{CACHE}/{out_name}", oof_L=np.concatenate(oof_list), test_L_folds=te_folds, max_diffs=np.array(diffs))

    # 7. Coverage audit of HumanSL & m45 on 200k val questions and 800 test questions
    has_hsl = np.load(f"{CACHE}/hsl_target_mask.npy")
    def q_cov_stats(qidx_arr, n_arr, mask_arr, label):
        fracs = np.array([mask_arr[qidx_arr[i, :n_arr[i]]].mean() for i in range(len(n_arr))], dtype=np.float64)
        res = {
            "mean_frac": round(float(fracs.mean()), 4),
            "pct_zero": round(float((fracs == 0).mean() * 100), 2),
            "pct_partial": round(float(((fracs > 0) & (fracs < 1)).mean() * 100), 2),
            "pct_full": round(float((fracs == 1).mean() * 100), 2),
            "n_zero": int((fracs == 0).sum()),
            "n_partial": int(((fracs > 0) & (fracs < 1)).sum()),
            "n_full": int((fracs == 1).sum()),
        }
        print(f"  [Coverage {label}] {res}", flush=True)
        return res

    cov_audit = {
        "hsl_val_200k": q_cov_stats(val_qidx, val_n, has_hsl, "HSL val_200k"),
        "hsl_test_800": q_cov_stats(test_qidx, test_n, has_hsl, "HSL test_800"),
        "m45_val_200k": q_cov_stats(val_qidx, val_n, has_m45, "m45 val_200k"),
        "m45_test_800": q_cov_stats(test_qidx, test_n, has_m45, "m45 test_800"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(f"{CACHE}/coverage_audit.json", "w") as fp:
        json.dump(cov_audit, fp, indent=2)
    print(f"[BuildCache DONE] in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
