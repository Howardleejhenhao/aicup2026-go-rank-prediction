"""Equal-weight mean of TabICL members -> one "base" directory per family (Task 2 final assembly, part 1).

Each member runs/T2S/<member>/ holds oof.npz (P_stack [200000, 10] out-of-fold probabilities on the 200k validation questions, y, n, fold)
and test_probs.npz (P_stack [800, 10], qid).  The family directory runs/T2S/<family>/ gets the float64 mean of the members cast to
float32, stored as both P_stack and P_blend (so the assembly reads it like a LightGBM stack).
usage: python -m inference.task2.tab_families [FAMILY ...]        (default: both families of configs/task2_final.json)
       python -m inference.task2.tab_families --name NAME --members M1 M2 ...   (any other family, e.g. the smoke test)
"""
import argparse
import os

import numpy as np

from aicup_go.official import rank_score
from aicup_go.paths import ensure_parent, load_config, path

N_VAL_QUESTIONS, N_TEST_QUESTIONS = 200000, 800


def family_mean(name, members):
    """Write runs/T2S/<name>/{oof,test_probs}.npz from the members; -> (member OOF scores, family OOF score)."""
    D = lambda b: path("t2_base", name=b); os.makedirs(D(name), exist_ok=True)
    O = [np.load(os.path.join(D(b), "oof.npz")) for b in members]; T = [np.load(os.path.join(D(b), "test_probs.npz")) for b in members]
    y, n, fold, qid = O[0]["y"], O[0]["n"], O[0]["fold"], T[0]["qid"]
    assert all(np.array_equal(o["y"], y) and np.array_equal(o["fold"], fold) for o in O) and all(np.array_equal(t["qid"], qid) for t in T)
    P = np.mean([o["P_stack"].astype(np.float64) for o in O], 0).astype(np.float32); PT = np.mean([t["P_stack"].astype(np.float64) for t in T], 0).astype(np.float32)
    assert P.shape == (N_VAL_QUESTIONS, 10) and PT.shape == (N_TEST_QUESTIONS, 10) and np.isfinite(P).all() and np.isfinite(PT).all()
    np.savez_compressed(ensure_parent(os.path.join(D(name), "oof.npz")), P_stack=P, P_blend=P, y=y, n=n, fold=fold)
    np.savez_compressed(ensure_parent(os.path.join(D(name), "test_probs.npz")), P_stack=PT, P_blend=PT, qid=qid)
    return [rank_score(o["P_stack"], y) for o in O], rank_score(P, y)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("families", nargs="*"); ap.add_argument("--name", default=""); ap.add_argument("--members", nargs="*", default=[])
    a = ap.parse_args(); fams = load_config("task2_final.json")["tab_families"]
    if a.name: fams = {a.name: a.members}
    for name in a.families or list(fams):
        mem, s = family_mean(name, fams[name])
        print("%s: mean of %d (%s) | stack-level OOF: members %s -> mean %.4f" % (name, len(fams[name]), " ".join(fams[name]), " ".join("%.4f" % x for x in mem), s))


if __name__ == "__main__":
    main()
