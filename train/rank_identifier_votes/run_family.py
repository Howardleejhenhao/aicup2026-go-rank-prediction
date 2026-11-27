"""Train one Task 2 opponent-identifier family fold by fold and write its three vote files per fold (GPU).

Per fold k of family FAM (configs/task2_identifiers.json):
  1. train.hsl3_identifier.train runs/T2X/<prefix>_f<k>.npz <train_args>  --save/--resume runs/T2X/<prefix>_f<k>.pt   (up to 3 attempts)
  2. train.hsl3_identifier.embed ... train runs/HSL3/cache/nh_opp --side opp --classes 30 --gamefold k/K -> runs/T2X/<FAM>_train_f<k>.npz
     (the opponent side of the held-out games: the votes the stacks learn from)
  3. ... train runs/HSL3/cache/nh_own --classes 30 --gamefold k/K -> <FAM>_ownchk_f<k>.npz  (own side, truth known: temperature calibration)
  4. ... test runs/HSL3/cache/nht_opp --side opp --classes 30 -> <FAM>_test_f<k>.npz       (opponent side of every test game)
A fold whose test vote file exists is skipped.  Logs: runs/T2X/log/<prefix>_f<k>.log.
usage: python -m train.rank_identifier_votes.run_family FAM [--folds 0 1 ...] [--vram GB] [--threads N] [--epochs N] [--bs N] [--L N]
--epochs / --bs / --L override the recipe (smoke test only).
"""
import argparse
import os
import subprocess
import sys
import time

from aicup_go.paths import load_config, path

TOPK = 30


def run(cmd, log):
    with open(log, "a") as fh:
        fh.write("$ " + " ".join(cmd) + "\n"); fh.flush()
        return subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("family"); ap.add_argument("--folds", nargs="*", type=int); ap.add_argument("--vram", type=float); ap.add_argument("--threads", type=int)
    ap.add_argument("--epochs", type=int); ap.add_argument("--bs", type=int); ap.add_argument("--L", type=int); ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv); F = load_config("task2_identifiers.json")["families"][a.family]; K = F["nfold"]; pre = F["prefix"]
    os.makedirs(path("t2x_dir") + "/log", exist_ok=True); py = [sys.executable, "-m"]
    for k in (a.folds if a.folds else range(K)):
        fo = F["folds"][str(k)]; log = os.path.join(path("t2x_dir"), "log", f"{pre}_f{k}.log")
        vote = lambda kind: path("t2_votes", fam=a.family, kind=kind, fold=k)
        if os.path.exists(vote("test")): print(a.family, "fold", k, "done"); continue
        args = F["train_args"].format(k=k, vram=a.vram or fo["vram"], threads=a.threads or fo["threads"]).split()
        for opt in ("epochs", "bs", "L"):
            if getattr(a, opt) is not None: args += [f"--{opt}", str(getattr(a, opt))]
        ck = path("t2_identifier_ckpt", prefix=pre, fold=k); out = ck[:-3] + ".npz"
        for attempt in range(3):
            if run(py + ["train.hsl3_identifier.train", out] + args + ["--save", ck, "--resume", ck, "--device", a.device], log) == 0: break
            print(f"{pre}_f{k} failed ({attempt + 1}), retry", flush=True); time.sleep(60)
        else:
            raise SystemExit(f"{pre}_f{k} GAVE_UP")
        emb = py + ["train.hsl3_identifier.embed", ck]
        for kind, src, cache, side, gf in (("train", "train", "nh_opp", "opp", f"{k}/{K}"), ("ownchk", "train", "nh_own", "own", f"{k}/{K}"), ("test", "test", "nht_opp", "opp", "")):
            tmp = vote(kind)[:-4] + ".tmp.npz"
            cmd = emb + [src, path("hsl3_cache", name=cache), tmp, "--side", side, "--classes", str(TOPK), "--device", a.device] + (["--gamefold", gf] if gf else []) + (["--vram", str(a.vram)] if a.vram else [])
            if run(cmd, log) != 0: raise SystemExit(f"{a.family} fold {k}: {kind} votes failed, see {log}")
            os.replace(tmp, vote(kind))
        print(f"{a.family.upper()}_F{k}_DONE", flush=True)


if __name__ == "__main__":
    main()
