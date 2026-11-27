"""One TabICL member of the Task 2 ensemble (17 in the final file; configs/task2_tabicl.json).

TabICL (tabicl 2.2.0, pretrained in-context tabular classifier, checkpoint tabicl-classifier-v2-20260212.ckpt) on the stack features of
train/rank_stack_lgbm/export_features.py.  Out-of-fold over the same 5 player-grouped folds as the stacks: the context of fold f is a
class-balanced random subsample of the other folds (ntrain rows, rng seed = seed * 10 + f); the test context is drawn from all rows
(seed * 10 + 9).  No training: TabICL only conditions on the context.
Outputs runs/T2S/NAME/: oof.npz (P_stack = P_blend = probabilities, y, n, fold), test_probs.npz (P_stack, P_blend, qid), summary.json.
usage: python -m train.rank_tabicl.member FEAT.npz NAME --ntrain 48000 --seed 0 [--chunk 20000] [--device cuda:0] [--frac 0.36]
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from aicup_go.official import rank_score
from aicup_go.paths import ensure_parent, path, resolve

N_FOLDS = 5


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("feat"); ap.add_argument("name"); ap.add_argument("--ntrain", type=int, default=48000, help="context rows (0 = all)")
    ap.add_argument("--nest", type=int, default=8, help="TabICL n_estimators"); ap.add_argument("--bs", type=int, default=2, help="TabICL batch_size")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--chunk", type=int, default=20000, help="query rows per predict_proba call")
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--frac", type=float, default=0.36, help="per-process GPU memory fraction")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv); t0 = time.time(); dev = a.device
    if torch.device(dev).type == "cuda": torch.cuda.set_per_process_memory_fraction(a.frac, torch.device(dev).index or 0)
    from tabicl import TabICLClassifier
    z = np.load(resolve(a.feat)); X, Xt, y, fold, qn = z["XS"], z["XSt"], z["y"].astype(int), z["fold"].astype(int), z["n"].astype(int)
    OUT = path("t2_base", name=a.name); os.makedirs(OUT, exist_ok=True)

    def context(idx, seed):
        """Class-balanced random subsample (ntrain // 10 rows per rank) of the row indices idx, sorted."""
        if a.ntrain <= 0 or a.ntrain >= len(idx): return idx
        rng = np.random.default_rng(seed); per = a.ntrain // 10
        return np.sort(np.concatenate([rng.choice(idx[y[idx] == c], per, replace=False) for c in range(10)]))

    def predict(tr, Xq, seed):
        clf = TabICLClassifier(n_estimators=a.nest, batch_size=a.bs, device=dev, random_state=seed, verbose=False); clf.fit(X[tr], y[tr]); assert list(clf.classes_) == list(range(10))
        return np.concatenate([clf.predict_proba(Xq[i:i + a.chunk]) for i in range(0, len(Xq), a.chunk)], 0)

    P = np.zeros((len(y), 10), np.float32); res = dict(ntrain=a.ntrain, nest=a.nest, seed=a.seed, feat=a.feat)
    for f in range(N_FOLDS):
        t1 = time.time(); te = np.flatnonzero(fold == f); tr = context(np.flatnonzero(fold != f), a.seed * 10 + f); P[te] = predict(tr, X[te], a.seed)
        res[f"fold{f}"] = rank_score(P[te], y[te]); print(f"fold {f}: context {len(tr)} rows x {X.shape[1]} features | TabICL {res[f'fold{f}']:.4f} | {time.time() - t1:.0f} s", flush=True)
    res["oof"] = rank_score(P, y); print("OOF TabICL", round(res["oof"], 4), flush=True)
    np.savez_compressed(ensure_parent(os.path.join(OUT, "oof.npz")), P_stack=P, P_blend=P, y=y, n=qn, fold=fold)
    t1 = time.time(); tr = context(np.arange(len(y)), a.seed * 10 + 9); PT = predict(tr, Xt, a.seed).astype(np.float32); assert PT.shape == (800, 10) and np.isfinite(PT).all()
    np.savez_compressed(ensure_parent(os.path.join(OUT, "test_probs.npz")), P_stack=PT, P_blend=PT, qid=z["qid"]); print(f"test: context {len(tr)} rows | {time.time() - t1:.0f} s", flush=True)
    json.dump(res, open(ensure_parent(os.path.join(OUT, "summary.json")), "w"), indent=1); print("TAB_DONE", a.name, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
