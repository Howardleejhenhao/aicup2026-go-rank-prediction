"""HSL3 trainer and embedder: original runs/HSL3/hsl3_train*.py / hsl3_embed*.py vs train.hsl3_identifier.{train,embed} on the CPU.

Training cases (tiny model d 32, 2 layers, L 48, bs 16, 2 epochs on the micro roots; same seeds):
  t2_adamw_fold  Task 2 va-style AdamW, moves only, game fold 0 of 2                              (orig hsl3_train.py)
  t2_pseudo_lz   Task 2 vw-style Muon + LZ + pseudo-labelled opponent games, fold 1 of 2          (orig hsl3_train_lz.py)
Compared exactly: every tensor of the checkpoint (model, class vectors W, optimizer and scheduler state), mu / sd, cls_players, the
per-epoch loss / accuracy lines, and the output embeddings.
Embedding cases: the two trained checkpoints (vote files with --side opp / --classes 30 / --gamefold) and the COMPETITION checkpoint
idu_f0 (LZ moves-only identifier) given by EQ_CKPT_DIR.
"""
import os
import re

import numpy as np
import pytest
import torch

from _common import data, env_dir, fresh_root, original, record, refactored, same_npz, work

TINY = ["--d", "32", "--layers", "2", "--heads", "4", "--emb", "32", "--L", "48", "--epochs", "2", "--bs", "16", "--threads", os.environ.get("EQ_THREADS", "6")]
CASES = {
    "t2_adamw_fold": (2, "t2", "runs/HSL3/hsl3_train.py", ["--shards", "nh_own", "--nohsl", "1", "--all_players", "1", "--nfold", "2", "--fold", "0", "--seed", "0"]),
    "t2_pseudo_lz": (2, "t2", "runs/HSL3/hsl3_train_lz.py", ["--shards", "nh_own", "--nohsl", "1", "--all_players", "1", "--nfold", "2", "--fold", "1", "--seed", "17",
                                                             "--optim", "muon", "--muon_lr", "0.02", "--pseudo", "runs/T2X/pseudo_micro.npz", "--pseudo_min", "0.5",
                                                             "--gfeat", "runs/HSL3/cache/lz"]),
}


# The refactored trainer always stores cls_players as int64; the original hsl3_train.py / hsl3_train_mu.py stored player[gid] (int32),
# hsl3_train_lz.py int64.  Same values; it only changes the dtype of the cls_players array copied into the vote files.
KNOWN_DTYPE = "cls_players int32 (orig AdamW / Muon scripts) vs int64 (refactored, = orig LZ script); values identical"


def tensors(o, pre=""):
    """Flatten nested dict / list / tensor / ndarray structures into {path: value}."""
    out = {}
    if isinstance(o, dict):
        for k, v in o.items(): out.update(tensors(v, f"{pre}/{k}"))
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o): out.update(tensors(v, f"{pre}/{i}"))
    else:
        out[pre] = o
    return out


def compare_ckpt(a, b):
    A = torch.load(a, map_location="cpu", weights_only=False); B = torch.load(b, map_location="cpu", weights_only=False); bad = []
    for key in ("model", "W", "opt", "sch", "mu", "sd", "cls_players", "ncls", "npat3", "epoch"):
        ta, tb = tensors(A[key], key), tensors(B[key], key)
        if set(ta) != set(tb): bad.append(f"{key}: keys differ"); continue
        for k in ta:
            x, y = ta[k], tb[k]
            if isinstance(x, torch.Tensor): ok = isinstance(y, torch.Tensor) and x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y)
            elif isinstance(x, np.ndarray): ok = np.array_equal(x, y) and (x.dtype == y.dtype or k == "cls_players")   # see KNOWN_DTYPE
            else: ok = x == y
            if not ok: bad.append(k)
    n = sum(1 for k in ("model", "W", "opt", "sch") for v in tensors(A[k]).values() if isinstance(v, torch.Tensor))
    return bad, n


def epoch_lines(txt):
    return [re.sub(r" \d+s$", "", l) for l in txt.splitlines() if l.startswith("epoch ") or l.startswith("  step ")]


@pytest.mark.parametrize("case", list(CASES))
def test_train(case):
    task, sub, script, args = CASES[case]
    root = fresh_root(f"hsl3/{case}/data", data(sub)); O = os.path.join(root, "runs/HSL3/out"); os.makedirs(O, exist_ok=True)
    lo = original(task, script, [f"{O}/old.npz"] + TINY + args + ["--extras", "1", "--save", f"{O}/old.pt"], root, work(f"hsl3/{case}/old.log"), patched=True)
    ln = refactored("train.hsl3_identifier.train", [f"{O}/new.npz"] + TINY + args + ["--save", f"{O}/new.pt", "--device", "cpu"], root, work(f"hsl3/{case}/new.log"))
    bad, n = compare_ckpt(f"{O}/old.pt", f"{O}/new.pt"); bad_out = same_npz(f"{O}/old.npz", f"{O}/new.npz"); el_o, el_n = epoch_lines(lo), epoch_lines(ln)
    record(f"hsl3_train:{case}", tensors_compared=n, ckpt_diff=bad, out_diff=bad_out, epoch_lines_equal=el_o == el_n, epoch_lines=el_n)
    assert not bad and not bad_out and el_o == el_n and el_o, (bad, bad_out, el_o, el_n)


EMBED_CASES = {   # name -> (task, root, train case or competition ckpt, src, prefix, side, classes, gamefold, original script)
    "t2_adamw_votes_train": (2, "t2", "case:t2_adamw_fold", "train", "runs/HSL3/cache/nh_opp", "opp", 30, "0/2", "runs/HSL3/hsl3_embed.py"),
    "t2_adamw_votes_ownchk": (2, "t2", "case:t2_adamw_fold", "train", "runs/HSL3/cache/nh_own", "own", 30, "0/2", "runs/HSL3/hsl3_embed.py"),
    "t2_adamw_votes_test": (2, "t2", "case:t2_adamw_fold", "test", "runs/HSL3/cache/nht_opp", "opp", 30, "", "runs/HSL3/hsl3_embed.py"),
    "t2_pseudo_lz_votes_train": (2, "t2", "case:t2_pseudo_lz", "train", "runs/HSL3/cache/nh_opp", "opp", 30, "1/2", "runs/HSL3/hsl3_embed_lz.py"),
    "comp_idu_f0_votes_test": (2, "t2", "ckpt:idu_f0.pt", "test", "runs/HSL3/cache/nht_opp", "opp", 30, "", "runs/HSL3/hsl3_embed_lz.py"),
}


@pytest.mark.parametrize("case", list(EMBED_CASES))
def test_embed(case):
    task, sub, ck, src, pre, side, ncls, gfold, script = EMBED_CASES[case]
    if ck.startswith("case:"):
        ckpt = work(f"hsl3/{ck[5:]}/data/runs/HSL3/out/new.pt")
        if not os.path.exists(ckpt): pytest.skip(f"train case {ck[5:]} not run")
    else:
        ckpt = os.path.join(env_dir("EQ_CKPT_DIR"), ck[5:])
    root = fresh_root(f"hsl3_embed/{case}/data", data(sub)); O = os.path.join(root, "runs/HSL3/out"); os.makedirs(O, exist_ok=True)
    old_args = [ckpt, src, pre, f"{O}/old.npz"] + (["flip" if side == "opp" else "x", "cls"] if ncls else [])
    env = {"HSL3_TOPK": str(ncls)} if ncls else {}
    if gfold: env["HSL3_GAMEFOLD"] = gfold
    original(task, script, old_args, root, work(f"hsl3_embed/{case}/old.log"), extra_env=env, patched=True)
    new_args = [ckpt, src, pre, f"{O}/new.npz", "--side", side, "--device", "cpu"] + (["--classes", str(ncls)] if ncls else []) + (["--gamefold", gfold] if gfold else [])
    refactored("train.hsl3_identifier.embed", new_args, root, work(f"hsl3_embed/{case}/new.log"))
    bad = same_npz(f"{O}/old.npz", f"{O}/new.npz"); z = np.load(f"{O}/new.npz")
    record(f"hsl3_embed:{case}", games=int(len(z["games"])), keys=sorted(z.files), diff=bad)
    assert not bad, bad
