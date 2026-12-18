"""Automatic quality control for generated shots.

Pixel checks (cheap, deterministic):  black/NaN frames, frozen "moving PNG" clips, flicker / incoherent frames.
CLIP checks (openai/clip-vit-base-patch32, MIT):
  * identity    - frames must stay similar to the character references (relative to the shot's keyframe)
  * distortion  - zero-shot "clean anime illustration" vs "deformed / melted / glitched" score
  * morphing    - consecutive-frame embedding similarity must not collapse
These CLIP checks are heuristics: they catch gross failures (melting bodies, characters swapped for strangers,
scene collapse), not subtle anatomy errors.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

_CLIP = {}

GOOD = ["a clean, well-drawn 2D anime illustration of people fighting", "a sharp anime screenshot with clear characters"]
BAD = ["a distorted, deformed image with melted bodies and broken anatomy", "a glitchy, smeared, noisy corrupted image",
       "a blank or black frame"]


def _clip(cache_dir=None):
    if "m" not in _CLIP:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        mid = "openai/clip-vit-base-patch32"
        _CLIP.update(m=CLIPModel.from_pretrained(mid, cache_dir=cache_dir).to(dev).eval(),
                     p=CLIPProcessor.from_pretrained(mid, cache_dir=cache_dir), dev=dev, torch=torch)
        with torch.inference_mode():
            t = _CLIP["p"](text=GOOD + BAD, return_tensors="pt", padding=True).to(dev)
            te = _CLIP["m"].get_text_features(**t)
            te = te if isinstance(te, torch.Tensor) else te.pooler_output
            _CLIP["text"] = torch.nn.functional.normalize(te, dim=-1)
    return _CLIP


def embed(paths_or_images, cache_dir=None) -> np.ndarray:
    c = _clip(cache_dir)
    torch = c["torch"]
    ims = [p if isinstance(p, Image.Image) else Image.open(p).convert("RGB") for p in paths_or_images]
    out = []
    with torch.inference_mode():
        for i in range(0, len(ims), 16):
            x = c["p"](images=ims[i:i + 16], return_tensors="pt").to(c["dev"])
            f = c["m"].get_image_features(**x)
            f = f if isinstance(f, torch.Tensor) else f.pooler_output
            out.append(torch.nn.functional.normalize(f, dim=-1).float().cpu())
    return torch.cat(out).numpy()


def quality_probs(emb: np.ndarray) -> np.ndarray:
    """P(bad) per frame from zero-shot CLIP."""
    c = _CLIP
    te = c["text"].float().cpu().numpy()
    logits = 100.0 * emb @ te.T
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p[:, len(GOOD):].sum(1)


def unload():
    _CLIP.clear()


# ------------------------------------------------------------------ pixel checks
def _gray(paths, size=(208, 120)):
    return np.stack([np.asarray(Image.open(p).convert("L").resize(size), dtype=np.float32) for p in paths])


def pixel_report(paths: list[str], expected: int) -> dict:
    rep = {"frames": len(paths)}
    if len(paths) < max(2, expected):
        rep["fail"] = f"only {len(paths)}/{expected} frames"
        return rep
    f = _gray(paths)
    d = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))
    rep.update(mean=float(f.mean()), std=float(f.std(axis=(1, 2)).mean()), motion=float(d.mean()),
               motion_max=float(d.max()), changed_area=float((np.abs(f[-1] - f[0]) > 12).mean()),
               frozen_run=int(_longest_run(d < 0.35)), dark_frac=float((f.mean(axis=(1, 2)) < 10).mean()))
    rep["motion_curve"] = [round(float(x), 2) for x in d]
    if rep["dark_frac"] > 0.15 or rep["std"] < 6:
        rep["fail"] = "black/blank frames (fp16 overflow or failed decode)"
    elif rep["motion"] < 1.0 or rep["changed_area"] < 0.03:
        rep["fail"] = "almost no motion (still image / slideshow look)"
    elif rep["frozen_run"] > len(paths) * 0.4:
        rep["fail"] = f"frozen for {rep['frozen_run']} consecutive frames"
    elif rep["motion"] > 38 or (d > 60).mean() > 0.2:
        rep["fail"] = "flicker / incoherent frames"
    return rep


def _longest_run(mask) -> int:
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


# ------------------------------------------------------------------ full shot QC
def shot_qc(paths: list[str], expected: int, ref_embs: np.ndarray | None, key_emb: np.ndarray | None,
            cache_dir=None, n_samples: int = 12) -> tuple[bool, dict]:
    rep = pixel_report(paths, expected)
    if "fail" in rep:
        rep["reason"] = rep["fail"]
        rep["score"] = 0.0
        return False, rep
    idx = np.linspace(0, len(paths) - 1, min(n_samples, len(paths))).round().astype(int)
    emb = embed([paths[i] for i in idx], cache_dir)
    pbad = quality_probs(emb)
    consec = (emb[1:] * emb[:-1]).sum(1)
    rep.update(p_bad=float(pbad.mean()), p_bad_max=float(pbad.max()), consec_min=float(consec.min()))
    if ref_embs is not None and len(ref_embs):
        ident = (emb @ ref_embs.T).max(1)
        rep["identity"] = float(ident.mean())
        rep["identity_min"] = float(ident.min())
        if key_emb is not None:
            key_ident = float((key_emb[None] @ ref_embs.T).max())
            rep["identity_key"] = key_ident
            rep["identity_ratio"] = float(ident.mean() / max(1e-6, key_ident))
    reason = None
    if rep["p_bad"] > 0.55 or rep["p_bad_max"] > 0.9:
        reason = "distorted / corrupted frames (CLIP quality check)"
    elif rep["consec_min"] < 0.72:
        reason = "sudden morph or scene collapse between frames"
    elif rep.get("identity_ratio", 1.0) < 0.88 or rep.get("identity_min", 1.0) < 0.55:
        reason = "characters drift away from the references"
    rep["reason"] = reason or "ok"
    # a single comparable score so the best of several attempts can be kept
    rep["score"] = float(rep.get("identity_ratio", 1.0) - rep["p_bad"] + 0.02 * min(rep["motion"], 15))
    return reason is None, rep


def still_qc(path: str) -> tuple[bool, str]:
    a = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    if a.mean() < 10 or a.mean() > 248:
        return False, f"blank (mean {a.mean():.0f})"
    if a.std() < 8:
        return False, f"flat (std {a.std():.1f})"
    return True, "ok"


def sharpness(path: str) -> float:
    a = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    lap = a[1:-1, 1:-1] * 4 - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    return float(lap.var())


def impact_frames(motion_curve: list[float], fps: float, max_events: int = 4, min_gap_s: float = 0.35,
                  ranked: bool = False) -> list[int]:
    """Frames where motion energy peaks: used to sync hit sounds and impact effects to the actual animation.
    Returned in time order, or strongest first with ranked=True."""
    d = np.asarray(motion_curve, dtype=np.float32)
    if len(d) < 5:
        return []
    k = np.array([1, 2, 3, 2, 1], np.float32)
    s = np.convolve(d, k / k.sum(), mode="same")
    base = np.median(s)
    cand = [i for i in range(2, len(s) - 2) if s[i] >= s[i - 1] and s[i] >= s[i + 1] and s[i] > base * 1.25]
    cand.sort(key=lambda i: -s[i])
    gap = int(min_gap_s * fps)
    out = []
    for i in cand:
        if all(abs(i - j) >= gap for j in out):
            out.append(i + 1)  # diff index i is the change into frame i+1
        if len(out) >= max_events:
            break
    return out if ranked else sorted(out)
