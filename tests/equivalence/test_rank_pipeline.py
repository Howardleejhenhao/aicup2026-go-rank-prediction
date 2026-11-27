"""Task 2 steps after the identifiers: original runs/T2X/*.py vs train.rank_stack_lgbm / rank_tabicl / rank_identifier_votes / twin_prior.

Root: EQ_T2_SMOKE_ROOT = the work root of the reference smoke test (votes of va folds 0 and 1, the real 200k Phase 3 question set and
OOF probabilities, twin embeddings of the 3 Task 1 models on the subset), read only (each test uses a symlink overlay).
  stack_base / stack_per_family / stack_rank_head  t2s.py / t2s2.py --groups 2 / t2s3.py --rlp vs stack.py (va votes, 30 trees, 6 jobs)
  export_features                                  t2tab_feats.py vs export_features.py
  tabicl_member                                    t2tab.py (CPU) vs member.py --device cpu on 3,000 rows of the exported features
                                                   (context 1,000 rows, 1 estimator; TabICL checkpoint from EQ_HF_HOME)
  pseudo_labels                                    probe/pseudo_build.py va:2 vs pseudo_labels.py va
  trank_cache / twin_search                        mk_trank.py, twin_gpu2.py (CPU) vs trank_cache.py, twin_search.py --device cpu
All outputs are compared exactly.
"""
import os

import numpy as np
import pytest

from _common import env_dir, fresh_root, original, record, refactored, same_npz, work

FAM = "va"
VOTES = {k: [f"runs/T2X/{FAM}_{k}_f{i}.npz" for i in (0, 1)] for k in ("train", "test", "ownchk")}
OLD_ARGS = ["--train"] + VOTES["train"] + ["--test"] + VOTES["test"] + ["--calib"] + VOTES["ownchk"]
_ROOT = {}


def root():
    if "r" not in _ROOT: _ROOT["r"] = fresh_root("rank/root", env_dir("EQ_T2_SMOKE_ROOT"))
    return _ROOT["r"]


STACKS = {"stack_base": ("runs/T2X/t2s.py", [], []), "stack_per_family": ("runs/T2X/t2s2.py", ["--groups", "2"], ["--per-family"]),
          "stack_rank_head": ("runs/T2X/t2s3.py", ["--rlp"], ["--rank-head"])}


@pytest.mark.parametrize("case", list(STACKS))
def test_stack(case):
    script, old_x, new_x = STACKS[case]; r = root()
    original(2, script, [f"eqo_{case}", "--avg", "--jobs", "6", "--trees", "30"] + old_x + OLD_ARGS, r, work(f"rank/{case}_old.log"))
    refactored("train.rank_stack_lgbm.stack", [f"eqn_{case}", "--families", FAM, "--jobs", "6", "--trees", "30"] + new_x, r, work(f"rank/{case}_new.log"))
    res = {f: same_npz(f"{r}/runs/T2S/eqo_{case}/{f}", f"{r}/runs/T2S/eqn_{case}/{f}") for f in ("oof.npz", "test_probs.npz")}
    record(f"rank_stack:{case}", **res); assert not any(res.values()), res


def test_export_features():
    r = root()
    original(2, "runs/T2X/t2tab_feats.py", ["eqo", "--avg"] + OLD_ARGS, r, work("rank/feat_old.log"))
    refactored("train.rank_stack_lgbm.export_features", ["eqn", "--families", FAM], r, work("rank/feat_new.log"))
    bad = same_npz(f"{r}/runs/T2TAB/feat_eqo.npz", f"{r}/runs/T2TAB/feat_eqn.npz"); record("rank_stack:export_features", diff=bad); assert not bad, bad


def test_tabicl_member():
    r = root(); f = f"{r}/runs/T2TAB/feat_eqn.npz"
    if not os.path.exists(f): pytest.skip("test_export_features not run")
    z = np.load(f); idx = np.sort(np.random.default_rng(0).choice(len(z["y"]), 3000, replace=False)); small = f"{r}/runs/T2TAB/feat_small.npz"
    np.savez(small, XS=z["XS"][idx], XSt=z["XSt"], y=z["y"][idx], fold=z["fold"][idx], n=z["n"][idx], tn=z["tn"], nvote=z["nvote"], qid=z["qid"])
    env = {"HF_HOME": env_dir("EQ_HF_HOME"), "HF_HUB_OFFLINE": "1"}; com = ["--ntrain", "1000", "--nest", "1", "--seed", "3", "--chunk", "1000"]
    original(2, "runs/T2X/t2tab.py", [small, "eqo_tab", "--folds", "0,1,2,3,4", "--test"] + com, r, work("rank/tab_old.log"), extra_env=env, patched=True)
    refactored("train.rank_tabicl.member", [small, "eqn_tab", "--device", "cpu"] + com, r, work("rank/tab_new.log"), extra_env=env)
    res = {f: same_npz(f"{r}/runs/T2S/eqo_tab/{f}", f"{r}/runs/T2S/eqn_tab/{f}") for f in ("oof.npz", "test_probs.npz")}
    record("rank_tabicl:member", **res); assert not any(res.values()), res


def test_pseudo_labels():
    r = root()
    original(2, "runs/T2X/probe/pseudo_build.py", [f"{r}/runs/T2X/eqo_pseudo.npz", f"{FAM}:2"], r, work("rank/pseudo_old.log"))
    refactored("train.rank_identifier_votes.pseudo_labels", ["runs/T2X/eqn_pseudo.npz", FAM], r, work("rank/pseudo_new.log"))
    bad = same_npz(f"{r}/runs/T2X/eqo_pseudo.npz", f"{r}/runs/T2X/eqn_pseudo.npz"); record("rank_identifier_votes:pseudo_labels", diff=bad); assert not bad, bad


def test_trank_and_twin():
    r = root(); C = f"{r}/runs/HSL3/cache"; W = f"{r}/runs/T2X/twin"
    for x in "g off t x".split():   # outputs of both versions: never write through the overlay's links
        if os.path.lexists(f"{C}/trank_{x}.npy"): os.remove(f"{C}/trank_{x}.npy")
    original(2, "runs/T2X/mk_trank.py", [], r, work("rank/trank_old.log"))
    old = {x: np.load(f"{C}/trank_{x}.npy") for x in "g off t x".split()}
    for x in old: os.remove(f"{C}/trank_{x}.npy")
    refactored("train.twin_prior.trank_cache", [], r, work("rank/trank_new.log"))
    bad = [x for x in old if not (np.array_equal(old[x], np.load(f"{C}/trank_{x}.npy")) and old[x].dtype == np.load(f"{C}/trank_{x}.npy").dtype)]
    record("twin_prior:trank_cache", diff=bad)
    models = ["m10_rw05", "m4_s3L224", "m13_s21"]
    original(2, "runs/T2X/twin_gpu2.py", [f"{W}/eqo_twin.npz"] + models, r, work("rank/twin_old.log"), patched=True)
    refactored("train.twin_prior.twin_search", [f"{W}/eqn_twin.npz"] + models + ["--device", "cpu"], r, work("rank/twin_new.log"))
    bad2 = same_npz(f"{W}/eqo_twin.npz", f"{W}/eqn_twin.npz"); record("twin_prior:twin_search", diff=bad2)
    assert not bad and not bad2, (bad, bad2)
