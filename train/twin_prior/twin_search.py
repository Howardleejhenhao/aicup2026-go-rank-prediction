"""Twin search: for every validation and rank-test question, the most similar OTHER labelled training players (Task 2 twin prior).

Embedders: several HSL3 checkpoints (Task 1 models m10_rw05, m4_s3L224, m13_s21 in the final file).  Their own-side embeddings of the
training games (runs/T2X/twin/NAME_own_s{0..3}.npz, train.hsl3_identifier.embed on the HumanSL shards) and of the rank-test games
(runs/T2X/twin/NAME_trank.npz) are concatenated per game, each model's block centred and L2-normalised (cosine = mean over models).
Player centroid = normalised sum of the player's game vectors.  Validation question: normalised sum of its games; QS = similarity to its
own player's centroid with the question's games removed; QI / QV = top-50 other players and similarities (own player masked).
Test question: TI / TV top-50 players.  Also GI / GV (player-player top 30), cnt (games per player), qid, names.
usage: python -m train.twin_prior.twin_search OUT.npz NAME [NAME ...] [--device cuda]
"""
import argparse
import glob
import os
import time

import numpy as np
import torch

from aicup_go.games import load_meta, load_test_bundle
from aicup_go.paths import ensure_parent, path, resolve
from aicup_go.scoring import unit

TOP = 50
TOP_PLAYERS = 30
N_RANK_TEST_GAMES = 10000
BATCH = 4096


def load_own(n, n_games):
    """Own-side training embeddings of model n -> (games, emb) of the rows with side_ok."""
    g, e = [], []
    for f in sorted(glob.glob(os.path.join(path("t2_twin_dir"), f"{n}_own_s?.npz"))):
        z = np.load(f); k = z["side_ok"] & (z["games"] < n_games); g.append(z["games"][k].astype(np.int64)); e.append(z["emb"][k])
    return np.concatenate(g), np.concatenate(e)


def load_test(n):
    z = np.load(os.path.join(path("t2_twin_dir"), f"{n}_trank.npz")); k = z["side_ok"] & (z["games"] < N_RANK_TEST_GAMES); return z["games"][k].astype(np.int64), z["emb"][k]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out"); ap.add_argument("names", nargs="+"); ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv); dev = a.device; t0 = time.time(); names = a.names; NT = N_RANK_TEST_GAMES
    player = load_meta()["player"].astype(np.int64); N = len(player); NP = int(player.max()) + 1
    own = [load_own(n, N) for n in names]; tst = [load_test(n) for n in names]; M = len(names)
    have = np.ones(N, bool); thave = np.ones(NT, bool)
    for g, _ in own: h = np.zeros(N, bool); h[g] = True; have &= h
    for g, _ in tst: h = np.zeros(NT, bool); h[g] = True; thave &= h
    go = np.flatnonzero(have); gt = np.flatnonzero(thave); pos = np.full(N, -1, np.int64); pos[go] = np.arange(len(go)); tpos = np.full(NT, -1, np.int64); tpos[gt] = np.arange(len(gt))
    E = np.zeros((len(go), sum(e.shape[1] for _, e in own)), np.float32); Et = np.zeros((len(gt), E.shape[1]), np.float32); c0 = 0
    for (g, e), (g2, e2) in zip(own, tst):   # per model: centre on its training mean, unit, scale 1 / sqrt(models)
        ix = np.full(N, -1, np.int64); ix[g] = np.arange(len(g)); x = unit(e[ix[go]].astype(np.float32)); mu = x.mean(0); d = x.shape[1]
        E[:, c0:c0 + d] = unit(x - mu) / np.sqrt(M); ix2 = np.full(NT, -1, np.int64); ix2[g2] = np.arange(len(g2)); Et[:, c0:c0 + d] = unit(unit(e2[ix2[gt]].astype(np.float32)) - mu) / np.sqrt(M); c0 += d
    del own, tst; print("models", names, "| own rows", len(go), "of", N, "| test rows", len(gt), "| dim", E.shape[1], round(time.time() - t0), "s", flush=True)
    Ssum = torch.zeros(NP, E.shape[1]).index_add_(0, torch.from_numpy(player[go]), torch.from_numpy(E)).numpy(); cnt = np.bincount(player[go], minlength=NP)
    Cg = torch.from_numpy(unit(Ssum)).to(dev)
    VQ = np.load(path("t2_val_questions"), allow_pickle=True); qi, qn = VQ["qidx"], VQ["n"].astype(int); Q = len(qn); tgt = player[qi[:, 0]]
    QI = np.zeros((Q, TOP), np.int16); QV = np.zeros((Q, TOP), np.float16); QS = np.zeros(Q, np.float16); QN = np.zeros(Q, np.int16)
    for b in range(0, Q, BATCH):
        idx = qi[b:b + BATCH]; n = qn[b:b + BATCH]; msk = (np.arange(idx.shape[1])[None, :] < n[:, None]); p = pos[np.where(msk, idx, idx[:, :1])]; msk &= p >= 0; QN[b:b + BATCH] = msk.sum(1)
        s = (E[np.maximum(p, 0)] * msk[:, :, None]).sum(1); cq = unit(s); QS[b:b + BATCH] = (cq * unit(Ssum[tgt[b:b + BATCH]] - s)).sum(1)
        S = torch.from_numpy(cq).to(dev) @ Cg.T; S[torch.arange(len(cq)), torch.from_numpy(tgt[b:b + BATCH]).to(dev)] = -9
        v, i = S.topk(TOP, dim=1); QI[b:b + BATCH] = i.cpu().numpy(); QV[b:b + BATCH] = v.cpu().numpy()
    print("val questions done", round(time.time() - t0), "s | same-id sim mean %.3f | best other id mean %.3f | questions without games %d" % (QS.astype(np.float32).mean(), QV[:, 0].astype(np.float32).mean(), int((QN == 0).sum())), flush=True)
    TQ = load_test_bundle()["rank_q"]; Ct = np.zeros((len(TQ), E.shape[1]), np.float32); TN = np.zeros(len(TQ), np.int16)
    for j, (_, ix) in enumerate(TQ):
        p = tpos[np.asarray(ix)]; p = p[p >= 0]; TN[j] = len(p); Ct[j] = Et[p].sum(0) if len(p) else 0
    v, i = (torch.from_numpy(unit(Ct)).to(dev) @ Cg.T).topk(TOP, dim=1); TI, TV = i.cpu().numpy().astype(np.int16), v.cpu().numpy().astype(np.float16)
    S = Cg @ Cg.T; S.fill_diagonal_(-9); v, i = S.topk(TOP_PLAYERS, dim=1); GI, GV = i.cpu().numpy().astype(np.int16), v.cpu().numpy().astype(np.float16)
    np.savez_compressed(ensure_parent(resolve(a.out)), QI=QI, QV=QV, QS=QS, QN=QN, TI=TI, TV=TV, TN=TN, GI=GI, GV=GV, cnt=cnt.astype(np.int32), qid=np.array([q for q, _ in TQ]), names=np.array(names))
    print("saved", a.out, "| test games per question min %d" % TN.min(), round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
