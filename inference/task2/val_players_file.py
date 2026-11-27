"""Helper added after the competition (not part of the original runs).  twin_eval2.py reads runs/HSL3/out/m9_nohsl.npz, a Task 1 output, only for its key "games",
and uses only the set of players of those games (vp = np.unique(player[games])) = the 800 validation players of data/proc/val.pkl.
Checked 11/26 on the saved files: np.unique(player[m9_nohsl games]) == sorted(val.pkl["val_players"]) (800 players), and
the reproduction with this stand-in (SKIP_INPUT_SHA=1) gives the byte-identical CSV and cv.json.
Without the Task 1 file, this writes a stand-in with games = every training game of those 800 players, which gives the same player set and
therefore the same twin_eval2.py result.  It never overwrites an existing file.
usage: python -m inference.task2.val_players_file"""
import os, pickle, numpy as np
from aicup_go.paths import ensure_parent, path
out = path("t2_val_player_file")
if os.path.exists(out):
    raise SystemExit(f"{out} exists, left unchanged")
player = np.load(path("meta"))["player"]
vp = np.asarray(pickle.load(open(path("val_split"), "rb"))["val_players"])
games = np.flatnonzero(np.isin(player, vp)).astype(np.int64)
assert len(np.unique(player[games])) == len(np.unique(vp)) == 800
np.savez(ensure_parent(out), games=games)
print("wrote", out, "games", len(games), "players", len(np.unique(player[games])))
