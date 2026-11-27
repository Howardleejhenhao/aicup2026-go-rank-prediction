"""Build a SMALL smoke-test work root from a full data root (scripts/smoke_test.sh; not part of the competition pipeline).

  python tests/smoke/make_subset.py SRC DST [--seed 0] [--nq 2000]

SRC = a full AICUP_GO_ROOT (layout of README "資料放置"); DST = new small root.  Nothing in SRC is modified; large files that are only
read by game index (meta.npz, val.pkl, test.pkl, extra_test.npz, test caches, LZ35 per-game vectors, ...) are symlinked, and only the
per-move training arrays are cut down to a game subset S:
  data/proc/moves.npy + offs.npy        compact move list of the games in S (offs keeps its 1,000,001 entries; games outside S get length 0)
  runs/HSL3/extra_train.npz             the per-move shape codes of the same compact rows (same indexing as moves.npy)
  runs/HSL3/cache/<prefix>_{g,off,t,x}  the rows of the games in S (shard0..3, nh_own, nh_opp)
The trainers / embedders index moves and shape codes only through offs[game] + move number, so they see exactly the original values for
every game in S.  
S = all games of `--nq` random questions of runs/T2P3/cache/val_questions_200k.npz; shard0..3 also keep the rank-test rows
(game id >= 1,000,000) so that train/twin_prior/trank_cache.py works.
"""
import os, argparse, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--nq", type=int, default=2000)
a = ap.parse_args(); SRC, DST = os.path.abspath(a.src), os.path.abspath(a.dst); NTRAIN = 1_000_000; rng = np.random.default_rng(a.seed)
assert SRC != DST
S_ = lambda p: os.path.join(SRC, p); D_ = lambda p: os.path.join(DST, p)


def link(rel, required=True):
    s, d = S_(rel), D_(rel)
    if not os.path.exists(s):
        assert not required, f"missing input {s}"; return
    os.makedirs(os.path.dirname(d), exist_ok=True)
    if os.path.lexists(d): os.remove(d)
    os.symlink(os.path.realpath(s), d)


for d in ("data/proc", "runs/HSL3/cache", "runs/HSL3/out", "runs/HSL3/log", "runs/T2X/log", "runs/T2S", "runs/T2TAB"):
    os.makedirs(D_(d), exist_ok=True)
for f in ("meta.npz", "val.pkl", "test.pkl"): link("data/proc/" + f)
C = "runs/HSL3/cache"; shards = [f"shard{s}" for s in range(4) if os.path.exists(S_(f"{C}/shard{s}_g.npy"))]

VQ = np.load(S_("runs/T2P3/cache/val_questions_200k.npz"), allow_pickle=True); qi, qn = VQ["qidx"], VQ["n"].astype(int)
sel = rng.choice(len(qn), min(a.nq, len(qn)), replace=False)
S = np.unique(np.concatenate([qi[i, :qn[i]] for i in sel]).astype(np.int64)); keep_test_rows = True
print(f"t2 subset: {len(S)} games of {len(sel)} random questions", flush=True)
inS = np.zeros(NTRAIN, bool); inS[S] = True; np.save(D_("smoke_games.npy"), S)

# ---- compact move list + per-move shape codes (same row indexing)
offs = np.load(S_("data/proc/offs.npy")); moves = np.load(S_("data/proc/moves.npy"), mmap_mode="r"); ln = np.diff(offs)
rows = np.concatenate([np.arange(offs[g], offs[g + 1]) for g in S]); newlen = np.where(inS, ln, 0); noffs = np.r_[0, np.cumsum(newlen)].astype(offs.dtype)
assert noffs[-1] == len(rows)
np.save(D_("data/proc/moves.npy"), np.asarray(moves[rows])); np.save(D_("data/proc/offs.npy"), noffs)
EX = np.load(S_("runs/HSL3/extra_train.npz")); out = {k: (EX[k] if EX[k].ndim == 0 else np.asarray(EX[k])[rows]) for k in EX.files}
np.savez(D_("runs/HSL3/extra_train.npz"), **out); del out, EX
print("compact moves", len(rows), "rows", flush=True)

# ---- per-game row caches restricted to S
def cut(prefix):
    g = np.load(S_(f"{C}/{prefix}_g.npy")); off = np.load(S_(f"{C}/{prefix}_off.npy")); g64 = g.astype(np.int64)
    k = np.where(g64 < NTRAIN, inS[np.minimum(g64, NTRAIN - 1)], keep_test_rows); cnt = np.diff(off)[k]
    r = np.concatenate([np.arange(off[i], off[i + 1]) for i in np.flatnonzero(k)]) if k.any() else np.zeros(0, np.int64)
    np.save(D_(f"{C}/{prefix}_g.npy"), g[k]); np.save(D_(f"{C}/{prefix}_off.npy"), np.r_[0, np.cumsum(cnt)].astype(off.dtype))
    np.save(D_(f"{C}/{prefix}_t.npy"), np.asarray(np.load(S_(f"{C}/{prefix}_t.npy"), mmap_mode="r")[r]))
    if os.path.exists(S_(f"{C}/{prefix}_x.npy")): np.save(D_(f"{C}/{prefix}_x.npy"), np.asarray(np.load(S_(f"{C}/{prefix}_x.npy"), mmap_mode="r")[r]))
    print(f"  {prefix}: {int(k.sum())} games, {len(r)} rows", flush=True)


for nm in shards + ["nh_own", "nh_opp"]:
    if os.path.exists(S_(f"{C}/{nm}_g.npy")): cut(nm)

# ---- read-only inputs: symlinks
link("runs/HSL3/extra_test.npz")
for s in ("g", "off", "t", "x"): link(f"{C}/nht_opp_{s}.npy", required=False)   # (trank is rebuilt by trank_cache.py, never linked: outputs must not be symlinks)
for f in ("lz_own.npy", "lz_opp.npy", "lzt_own.npy", "lzt_opp.npy", "lz_stats.npz"): link(f"{C}/{f}", required=False)
for f in ("cache/val_questions_200k.npz", "cache/test_questions.npz", "deliverables/oof_probs_v3.npz", "deliverables/test_probs_v3.npz"): link("runs/T2P3/" + f)
for n in ("m10_rw05", "m4_s3L224", "m13_s21"): link(f"runs/HSL3/out/{n}.pt", required=False)
print("SMOKE_SUBSET_DONE", DST, flush=True)
