"""Configuration smoke test against a REAL ComfyUI server (any device).

Runs the production loaders (UnetLoaderGGUF, CLIPLoaderGGUF type=wan, VAELoader wan2.2_vae) and the AFS
start/end latent node on a tiny 128x128, 5-frame, 2-step graph. Proves the CLIP/VAE configuration loads and
executes; it is not a quality test.
usage: python smoke_comfy.py <comfy_url> <comfy_dir> <repo_dir>
"""
import os
import sys
import time

import numpy as np
from PIL import Image

url, comfy_dir, repo = sys.argv[1:4]
sys.path.insert(0, repo)
from afs.comfy import ComfyClient, WanModels, preflight_graph, wan_graph  # noqa: E402

c = ComfyClient(url, comfy_dir)
c.wait_ready(600)
m = WanModels()
results = {}

t0 = time.time()
files = c.run(preflight_graph(m, prefix="smoke/t2v"))
results["t2v (no images)"] = (files, time.time() - t0)

tmp = os.path.join(comfy_dir, "input")
a = np.zeros((128, 128, 3), np.uint8); a[:, :64] = (220, 60, 40); a[:, 64:] = (30, 40, 90)
b = np.zeros((128, 128, 3), np.uint8); b[:64] = (40, 160, 220); b[64:] = (230, 210, 120)
Image.fromarray(a).save(os.path.join(tmp, "smoke_start.png"))
Image.fromarray(b).save(os.path.join(tmp, "smoke_end.png"))
g = wan_graph(m, "anime illustration, motion", "blurry", 128, 128, 9, seed=3, steps=2, cfg=1.0,
              prefix="smoke/startend", start_image="smoke_start.png", end_image="smoke_end.png")
t0 = time.time()
files = c.run(g)
results["start+end pinned"] = (files, time.time() - t0)

g = wan_graph(m, "anime illustration", "blurry", 128, 128, 1, seed=4, steps=2, cfg=1.0, prefix="smoke/img2img",
              init_image="smoke_start.png", denoise=0.5)
t0 = time.time()
files = c.run(g)
results["img2img harmonise"] = (files, time.time() - t0)

ok = True
for k, (files, dt) in results.items():
    arrs = [np.asarray(Image.open(f).convert("RGB"), np.float32) for f in files]
    finite = all(np.isfinite(x).all() for x in arrs)
    nonblank = all(x.std() > 1 for x in arrs)
    print(f"{k}: {len(files)} frames, {arrs[0].shape[1]}x{arrs[0].shape[0]}, mean={np.mean([x.mean() for x in arrs]):.1f}, "
          f"std={np.mean([x.std() for x in arrs]):.1f}, {dt:.0f}s, {'OK' if finite and nonblank else 'BAD'}")
    ok &= finite and nonblank
se = results["start+end pinned"][0]
first = np.asarray(Image.open(se[0]).convert("RGB"), np.float32)
last = np.asarray(Image.open(se[-1]).convert("RGB"), np.float32)
print("start frame vs start image MAE:", round(float(np.abs(first - a).mean()), 1),
      "| last frame vs end image MAE:", round(float(np.abs(last - b).mean()), 1),
      "| last frame vs start image MAE:", round(float(np.abs(last - a).mean()), 1))
print("SMOKE TEST", "PASSED" if ok else "FAILED")
