"""Create code/patched/p3_fuse_v3_dump.py from the original p3_fuse_v3.py.
Changes (model computation untouched):
  1. cache/test_probs_v2.npz (a Phase 2 artefact that no Phase 3 script produces) becomes optional.
  2. Extra file deliverables/oof_probs_v3.npz with the per-family / meta out-of-fold probabilities.
"""
import sys
src = open(sys.argv[1]).read()

def rep(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old[:60])
    src = src.replace(old, new)

rep('''    v2 = np.load(f"{CACHE}/test_probs_v2.npz", allow_pickle=True)
    v2_map = {str(q): i for i, q in enumerate(v2["qid"])}
    perm_v2 = np.array([v2_map[q] for q in test_qid], dtype=np.int64)
    P_v2_fin = v2["P_final"][perm_v2]
    pred_v2 = bayes_dec(P_v2_fin)
''', '''    HAS_V2 = os.path.exists(f"{CACHE}/test_probs_v2.npz")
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
''')
rep('''        "agreement_vs_phase2_v2_l4": {
            "exact": round(float((test_pred_idx == pred_v2).mean()), 4),
            "pm1": round(float((np.abs(test_pred_idx - pred_v2) <= 1).mean()), 4),
            "mad": round(float(np.abs(test_pred_idx - pred_v2).mean()), 4),
        },
''', '''        "agreement_vs_phase2_v2_l4": ({
            "exact": round(float((test_pred_idx == pred_v2).mean()), 4),
            "pm1": round(float((np.abs(test_pred_idx - pred_v2) <= 1).mean()), 4),
            "mad": round(float(np.abs(test_pred_idx - pred_v2).mean()), 4),
        } if HAS_V2 else None),
''')
rep('''        P_phase2_v2=P_v2_fin.astype(np.float32),
    )
''', '''    )
    if HAS_V2:
        save_dict["P_phase2_v2"] = P_v2_fin.astype(np.float32)
''')
rep('''    out_json = {
        "final_model": fin_name,
''', '''    # [PATCH] out-of-fold dump for later stacking (row order = cache/val_questions_200k.npz)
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
''')
open(sys.argv[2], "w").write(src)
print("patched ok")
