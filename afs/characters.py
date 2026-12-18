"""Character references: names, cut-outs, captions and composited keyframes.

* Cut-outs: rembg with the isnet-anime segmentation model (free, MIT).
* Captions: Florence-2-base (MIT) describes each reference so every shot prompt carries the same identity text.
* Keyframes: cut-outs are composited onto a generated empty background plate with a camera-specific layout,
  then harmonised by a low-denoise Wan img2img pass (done by the pipeline), keeping the uploaded designs.
"""
from __future__ import annotations

import os
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

_REMBG = {}
_FLORENCE = {}


def name_from_file(path: str, idx: int) -> str:
    base = os.path.splitext(os.path.basename(path))[0]
    base = re.sub(r"^(afs|gradio|tmp)[_-]?[0-9a-f]{0,40}[_-]?", "", base, flags=re.I)
    base = re.sub(r"[_\-]+", " ", base).strip()
    base = re.sub(r"(?i)\b(ref|reference|refs|char|character|sheet|art|final|v\d+|\d+)\b", "", base)
    base = re.sub(r"\s{2,}", " ", base).strip()
    if (not base or len(base) < 2 or len(base) > 30
            or re.fullmatch(r"(img|image|dsc|photo|screenshot|ref|reference|file)?\s*\d*", base, re.I)):
        return f"Fighter {idx + 1}"
    return base.title()


def matte_by_background(im: Image.Image, tol: float = 28.0) -> Image.Image:
    """Fallback cut-out for references on a plain background: everything connected to the border that is close to
    the median border colour becomes transparent."""
    from scipy import ndimage
    a = np.asarray(im.convert("RGB"), np.float32)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(border, axis=0)
    close = np.linalg.norm(a - bg, axis=2) < tol
    lab, _ = ndimage.label(close)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    mask = ~np.isin(lab, edge[edge > 0])
    mask = ndimage.binary_opening(mask, iterations=1)
    alpha = ndimage.gaussian_filter(mask.astype(np.float32), 0.8) * 255
    return Image.fromarray(np.dstack([a.astype(np.uint8), alpha.clip(0, 255).astype(np.uint8)]), "RGBA")


def cutout(path: str, out_path: str, cache_dir: str | None = None) -> str:
    """RGBA cut-out cropped to the character's bounding box."""
    if cache_dir:
        os.environ.setdefault("U2NET_HOME", os.path.join(cache_dir, "rembg"))
    im = Image.open(path).convert("RGB")
    try:
        from rembg import new_session, remove
        if "s" not in _REMBG:
            _REMBG["s"] = new_session("isnet-anime")
        rgba = remove(im, session=_REMBG["s"])
    except Exception:  # noqa: BLE001  rembg/onnxruntime unavailable: matte against the background colour instead
        rgba = matte_by_background(im)
    a = np.asarray(rgba)[..., 3]
    ys, xs = np.where(a > 40)
    if len(xs) < 100:  # segmentation failed: keep the full image
        rgba = im.convert("RGBA")
    else:
        pad = 6
        rgba = rgba.crop((max(0, xs.min() - pad), max(0, ys.min() - pad), min(im.width, xs.max() + pad), min(im.height, ys.max() + pad)))
    rgba.save(out_path)
    return out_path


def caption(path: str, cache_dir: str | None = None, max_words: int = 45) -> str:
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if "m" not in _FLORENCE:
        mid = "florence-community/Florence-2-base"
        _FLORENCE["p"] = AutoProcessor.from_pretrained(mid, cache_dir=cache_dir)
        _FLORENCE["m"] = Florence2ForConditionalGeneration.from_pretrained(
            mid, cache_dir=cache_dir, dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    p, m = _FLORENCE["p"], _FLORENCE["m"]
    im = Image.open(path).convert("RGB")
    task = "<MORE_DETAILED_CAPTION>"
    inputs = p(text=task, images=im, return_tensors="pt").to(dev, m.dtype)
    with torch.inference_mode():
        ids = m.generate(**inputs, max_new_tokens=120, num_beams=3, do_sample=False)
    text = p.batch_decode(ids, skip_special_tokens=True)[0]
    return clean_caption(text, max_words)


def clean_caption(text: str, max_words: int = 45) -> str:
    """Keep visual appearance only. Captioners sometimes guess a (wrong) named character or franchise; such guesses
    would steer the video model toward someone else's design, so names and franchise references are removed."""
    drop = re.compile(r"(?i)\b(series|franchise|manga|anime show|cartoon|video game|character named|known as|"
                      r"background|shown from|waist up|name|named|called)\b")
    lead = re.compile(r"(?i)^(?:(?:the|this)\s+(?:image|picture|illustration|drawing|artwork|digital illustration)\s+"
                      r"(?:shows|is|depicts|features)\s+(?:of\s+)?|(?:a|an)\s+(?:digital\s+)?(?:illustration|drawing|"
                      r"artwork|image|portrait)\s+of\s+)")
    keep_caps = {"He", "She", "They", "The", "A", "An", "His", "Her", "Their", "It", "Its", "In", "On", "With", "At",
                 "There", "This", "Both", "Each", "One", "Two", "Overall"}
    out = []
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        s = lead.sub("", s.strip())
        if not s or drop.search(s):
            continue
        words = []
        for w in s.split():
            core = re.sub(r"[^\w'\-]", "", w)
            if core[:1].isupper() and core not in keep_caps:
                w = w.replace(core, "the character" if not words else "the character")
            words.append(w)
        s = re.sub(r"(the character)(\s+the character)+", r"\1", " ".join(words))
        s = s[0].upper() + s[1:]
        if len(" ".join(out + [s]).split()) > max_words:
            break
        out.append(s)
    res = " ".join(out).strip(" ,;")
    return res or "an anime fighter"


def unload_captioner():
    _FLORENCE.clear()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


# camera -> (figure height as fraction of frame, ground line y fraction, horizontal positions)
LAYOUTS = {
    "wide": (0.55, 0.88, (0.30, 0.70)),
    "side": (0.78, 0.95, (0.27, 0.73)),
    "rear": (0.80, 0.98, (0.25, 0.68)),
    "low_angle": (0.88, 1.02, (0.30, 0.70)),
    "high_angle": (0.45, 0.80, (0.36, 0.64)),
    "aerial": (0.30, 0.72, (0.40, 0.60)),
    "tracking": (0.70, 0.95, (0.32, 0.68)),
}


def compose_keyframe(background: str, cutouts: list[str], camera: str, out_path: str, width: int, height: int,
                     flip_second: bool = True) -> str:
    """Place character cut-outs on a background plate in a fighting layout (left one faces right, right one faces left)."""
    bg = Image.open(background).convert("RGB")
    s = max(width / bg.width, height / bg.height)
    bg = bg.resize((round(bg.width * s), round(bg.height * s)), Image.LANCZOS)
    l, t = (bg.width - width) // 2, (bg.height - height) // 2
    canvas = bg.crop((l, t, l + width, t + height)).convert("RGBA")
    h_frac, ground, xs = LAYOUTS.get(camera, LAYOUTS["wide"])
    n = len(cutouts)
    positions = list(xs) if n == 2 else [(i + 1) / (n + 1) for i in range(n)]
    for i, cpath in enumerate(cutouts):
        c = Image.open(cpath).convert("RGBA")
        th = int(height * h_frac)
        tw = int(c.width * th / c.height)
        if tw > width * 0.45:
            tw = int(width * 0.45)
            th = int(c.height * tw / c.width)
        c = c.resize((max(1, tw), max(1, th)), Image.LANCZOS)
        if flip_second and n == 2 and i == 1:
            c = c.transpose(Image.FLIP_LEFT_RIGHT)
        # soft contact shadow so figures sit on the ground
        sw, shh = int(tw * 1.1), max(8, int(th * 0.07))
        shadow = Image.new("RGBA", (sw + 24, shh + 24), (0, 0, 0, 0))
        sh = Image.new("L", shadow.size, 0)
        ImageDraw.Draw(sh).ellipse((12, 12, 12 + sw, 12 + shh), fill=110)
        shadow.putalpha(sh.filter(ImageFilter.GaussianBlur(max(3, shh // 3))))
        cx = int(positions[i] * width)
        top = int(ground * height) - th
        canvas.alpha_composite(shadow, (cx - shadow.width // 2, min(height - 1, top + th - shadow.height // 2)))
        # slight edge feather avoids the "pasted sticker" look before harmonisation
        alpha = c.getchannel("A").filter(ImageFilter.GaussianBlur(0.8))
        c.putalpha(alpha)
        canvas.alpha_composite(c, (cx - tw // 2, top))
    canvas.convert("RGB").save(out_path)
    return out_path


def make_contact(paths: list[str], out: str, w=320):
    ims = [Image.open(p).convert("RGB") for p in paths]
    h = max(int(im.height * w / im.width) for im in ims)
    sheet = Image.new("RGB", (w * len(ims), h), "white")
    for i, im in enumerate(ims):
        sheet.paste(im.resize((w, int(im.height * w / im.width))), (i * w, 0))
    sheet.save(out)
    return out
