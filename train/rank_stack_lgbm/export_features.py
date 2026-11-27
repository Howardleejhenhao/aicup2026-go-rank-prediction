"""Dump the exact feature matrix of a base stack (vote features + Phase 3 log-probabilities, no per-family / rank-head blocks) for
another tabular learner (train/rank_tabicl).  Same code path as stack.py, so the features are identical to those of s3_<families>.
Output runs/T2TAB/feat_NAME.npz: XS [200000, 143] float32, XSt [800, 143], y, fold, n (question sizes), tn (test sizes), nvote (vote
columns), qid.
usage: python -m train.rank_stack_lgbm.export_features NAME --families vu vw vx
"""
import argparse

import numpy as np

from aicup_go.paths import ensure_parent, path

from .stack import features


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name"); ap.add_argument("--families", nargs="+", required=True)
    a = ap.parse_args(argv); F = features(a.families, log=lambda *x: print(*x, flush=True))
    out = ensure_parent(path("t2_tab_features", name=a.name))
    XS = np.c_[F["XV"], F["XP"]].astype(np.float32); XSt = np.c_[F["XVt"], F["XPt"]].astype(np.float32)
    np.savez(out, XS=XS, XSt=XSt, y=F["y"], fold=F["fold"], n=F["qn"], tn=F["tn"], nvote=F["XV"].shape[1], qid=F["qids"])
    print("saved", out, XS.shape, XSt.shape, "vote columns", F["XV"].shape[1], "nan", int(np.isnan(XS).sum()), int(np.isnan(XSt).sum()))


if __name__ == "__main__":
    main()
