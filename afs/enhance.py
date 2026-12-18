"""Frame interpolation (RIFE 4.7) and resolution enhancement (Real-ESRGAN animevideo v3) for generated shots.

RIFE architecture code is loaded from the pinned ComfyUI-Frame-Interpolation checkout (MIT licence);
upscaling uses spandrel (installed with ComfyUI) to load realesr-animevideov3 (BSD-3).
Both run in the notebook process, frame by frame, so memory stays flat for long shots.
"""
from __future__ import annotations

import os
import types

import numpy as np
import torch
from PIL import Image

_RIFE = {}
_UPS = {}


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_rife(arch_file: str, weights: str):
    key = (arch_file, weights)
    if key in _RIFE:
        return _RIFE[key]
    src = open(arch_file).read().replace("from comfy.model_management import get_torch_device",
                                         "get_torch_device = lambda: __import__('torch').device("
                                         "'cuda' if __import__('torch').cuda.is_available() else 'cpu')")
    mod = types.ModuleType("afs_rife_arch")
    exec(compile(src, arch_file, "exec"), mod.__dict__)
    net = mod.IFNet(arch_ver="4.7")
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=False))
    net.eval().to(_device())
    if _device().type == "cuda":
        net = net.half()
    _RIFE[key] = net
    return net


def _to_t(path, dtype):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1)[None].to(_device(), dtype)


@torch.inference_mode()
def interpolate(paths: list[str], out_dir: str, net, multiplier: int = 2, scale_factor: float = 1.0) -> list[str]:
    """Insert multiplier-1 RIFE frames between each pair. Returns the new ordered frame list."""
    os.makedirs(out_dir, exist_ok=True)
    dtype = next(net.parameters()).dtype
    scale_list = [8 / scale_factor, 4 / scale_factor, 2 / scale_factor, 1 / scale_factor]
    out, k = [], 0

    def save(t):
        nonlocal k
        p = os.path.join(out_dir, f"{k:05d}.png")
        arr = (t[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
        Image.fromarray(arr).save(p)
        out.append(p)
        k += 1

    prev = _to_t(paths[0], dtype)
    h, w = prev.shape[-2:]
    for nxt_path in paths[1:]:
        nxt = _to_t(nxt_path, dtype)
        save(prev)
        for s in range(1, multiplier):
            ts = torch.full((1, 1, 1, 1), s / multiplier, dtype=dtype, device=_device())
            mid = net(prev, nxt, ts, scale_list, fastmode=True, ensemble=False)
            save(mid[..., :h, :w])
        prev = nxt
    save(prev)
    return out


def load_upscaler(weights: str):
    if weights in _UPS:
        return _UPS[weights]
    from spandrel import ModelLoader
    m = ModelLoader().load_from_file(weights)
    m.model.eval().to(_device())
    if _device().type == "cuda" and m.supports_half:
        m.model.half()
    _UPS[weights] = m
    return m


@torch.inference_mode()
def upscale(paths: list[str], out_dir: str, model, out_w: int, out_h: int) -> list[str]:
    """Upscale each frame with the SR model, then Lanczos-resize to exactly out_w x out_h (cover crop)."""
    os.makedirs(out_dir, exist_ok=True)
    dtype = next(model.model.parameters()).dtype
    out = []
    for i, p in enumerate(paths):
        x = _to_t(p, dtype)
        y = model(x).float().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        im = Image.fromarray((y * 255 + 0.5).astype(np.uint8))
        sw, sh = im.size
        s = max(out_w / sw, out_h / sh)
        im = im.resize((max(out_w, round(sw * s)), max(out_h, round(sh * s))), Image.LANCZOS)
        l, t = (im.width - out_w) // 2, (im.height - out_h) // 2
        q = os.path.join(out_dir, f"{i:05d}.png")
        im.crop((l, t, l + out_w, t + out_h)).save(q)
        out.append(q)
    return out


def resize_only(paths: list[str], out_dir: str, out_w: int, out_h: int) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    out = []
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        s = max(out_w / im.width, out_h / im.height)
        im = im.resize((max(out_w, round(im.width * s)), max(out_h, round(im.height * s))), Image.LANCZOS)
        l, t = (im.width - out_w) // 2, (im.height - out_h) // 2
        q = os.path.join(out_dir, f"{i:05d}.png")
        im.crop((l, t, l + out_w, t + out_h)).save(q)
        out.append(q)
    return out
