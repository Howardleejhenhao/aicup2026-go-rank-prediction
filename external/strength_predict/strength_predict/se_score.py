"""Score EVERY position of every game with the pretrained Strength Estimator (TorchScript, e.g. se_go.pt).

Position k = board after k moves (k = 0..n), MiniZero 18-plane features (gofeat.features_many).
-> OUT/part_SSS_of_NNN.npz: gidx (G,), off (G+1,), se (sum(n+1),) float16 = model(x)['score'][:, 0].
The frozen pretrained weights are not trained on competition data, so the scores do not leak across folds.

Experiments used --dtype half on CUDA (batch 4096). CPU needs --dtype float (half conv is not supported there);
float vs half changes the scores slightly.

usage: python -m strength_predict.se_score --cache work/cache --model models/se/se_go.pt --out work/se_allpos \
           --device cuda:0 [--shard i --nshards k] [--limit N]
"""
import argparse
import os
import time

import numpy as np
import torch

from . import gofeat

torch.multiprocessing.set_sharing_strategy('file_system')


class GameDS(torch.utils.data.Dataset):
    def __init__(self, gidx, acts, off, dtype):
        self.g, self.acts, self.off, self.dtype = gidx, acts, off, dtype

    def __len__(self):
        return len(self.g)

    def __getitem__(self, i):
        g = self.g[i]
        a = np.asarray(self.acts[self.off[g]:self.off[g + 1]], np.int16)
        cols = np.where(np.arange(len(a)) % 2 == 0, 1, -1).astype(np.int8)
        boards, _ = gofeat.replay(cols, a)
        f = gofeat.features_many(boards, cols, np.arange(len(a) + 1, dtype=np.int64))
        return int(g), torch.from_numpy(f.reshape(-1, 18, 19, 19)).to(self.dtype)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', required=True, help='output dir of strength_predict.prep')
    ap.add_argument('--model', required=True, help='TorchScript SE model (se_go.pt)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--dtype', choices=['half', 'float'], default='half')
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--batch', type=int, default=4096); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0, help='only the first N games of this shard (smoke tests)')
    a = ap.parse_args(argv)
    if not os.path.isfile(a.model):
        raise FileNotFoundError(f'SE model not found: {a.model} (see docs/assets.md: se_go.pt from go.tar.gz)')
    dtype = torch.float16 if a.dtype == 'half' else torch.float32
    os.makedirs(a.out, exist_ok=True)
    outp = f'{a.out}/part_{a.shard:03d}_of_{a.nshards:03d}.npz'
    if os.path.exists(outp):
        print('exists', outp); return
    off = np.load(f'{a.cache}/games_off.npy'); acts = np.load(f'{a.cache}/games_acts.npy', mmap_mode='r')
    games = np.arange(len(off) - 1)[a.shard::a.nshards]
    if a.limit:
        games = games[:a.limit]
    model = torch.jit.load(a.model, map_location=a.device).eval().to(dtype)
    print(f'shard {a.shard}/{a.nshards} games {len(games)} on {a.device} ({a.dtype})', flush=True)
    dl = torch.utils.data.DataLoader(GameDS(games, acts, off, dtype), batch_size=None, shuffle=False,
                                     num_workers=a.workers, prefetch_factor=8 if a.workers else None)
    res, order, lens, buf = [], [], [], []
    nbuf = 0; npos = 0; t0 = time.time()

    def flush():
        nonlocal buf, nbuf
        if not buf:
            return
        x = torch.cat(buf).to(a.device, non_blocking=True)
        with torch.inference_mode():
            res.append(model(x)['score'][:, 0].half().cpu().numpy())
        buf = []; nbuf = 0

    for i, (g, f) in enumerate(dl):
        buf.append(f); nbuf += len(f); order.append(g); lens.append(len(f)); npos += len(f)
        if nbuf >= a.batch:
            flush()
        if i % 5000 == 0:
            print(f'{i}/{len(games)} games {npos / max(time.time() - t0, 1e-9):.0f} pos/s', flush=True)
    flush()
    o = np.zeros(len(lens) + 1, np.int64); o[1:] = np.cumsum(lens)
    np.savez(outp + '.tmp.npz', gidx=np.array(order), off=o, se=np.concatenate(res))
    os.replace(outp + '.tmp.npz', outp)
    print('done', outp, npos, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
