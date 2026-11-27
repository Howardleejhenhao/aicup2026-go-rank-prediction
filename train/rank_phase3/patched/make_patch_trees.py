"""Create p3_train_trees_lowvram.py from the original p3_train_trees.py (resource-only changes, same maths):
  1. the GPU feature builder's big matrices (4.7 GB) are moved to CPU RAM while a fold's models train and
     moved back for the next fold's feature build;
  2. CatBoost's gpu_ram_part (0.52 = 12 GB of the L4) can be lowered with the env var CB_GPU_RAM_PART.
Needed because the coordinator's own job shares the same L4."""
import sys
src = open(sys.argv[1]).read()

def rep(old, new, count=1):
    global src
    assert src.count(old) == count, (src.count(old), old[:70])
    src = src.replace(old, new)

rep('''def main():
    ap = argparse.ArgumentParser()
''', '''def _fb_offload(self):
    for k in ("Xt", "Xo", "Xh", "Xm45", "Xme", "Hh", "Hm"):
        setattr(self, k, getattr(self, k).cpu())
    gc.collect()
    torch.cuda.empty_cache()


def _fb_reload(self):
    for k in ("Xt", "Xo", "Xh", "Xm45", "Xme", "Hh", "Hm"):
        setattr(self, k, getattr(self, k).to(self.device))


GPUMultiModalFeatureBuilder.offload = _fb_offload
GPUMultiModalFeatureBuilder.reload = _fb_reload
CB_GPU_RAM_PART = float(os.environ.get("CB_GPU_RAM_PART", "0.52"))


def main():
    ap = argparse.ArgumentParser()
''')
rep('''    for f in range(5):
        tf0 = time.time()
        rng = np.random.default_rng(args.seed + f * 313)
''', '''    print(f"[lowvram] CB_GPU_RAM_PART={CB_GPU_RAM_PART}", flush=True)
    for f in range(5):
        tf0 = time.time()
        fb.reload()
        rng = np.random.default_rng(args.seed + f * 313)
''')
rep('''        X_va = fb.build(val_qidx[va_m], val_n[va_m])
        torch.cuda.empty_cache()
''', '''        X_va = fb.build(val_qidx[va_m], val_n[va_m])
        fb.offload()
        torch.cuda.empty_cache()
''')
rep("gpu_ram_part=0.52,", "gpu_ram_part=CB_GPU_RAM_PART,", count=2)
open(sys.argv[2], "w").write(src)
print("patched ok")
