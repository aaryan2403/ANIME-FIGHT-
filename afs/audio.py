"""Audio: procedural combat sound effects (no downloads, no licences), sync planning, optional TTS dialogue.

Dialogue uses Kokoro-82M (Apache-2.0) when it is installed, and only speaks lines the user wrote in quotes.
If Kokoro cannot load, dialogue is skipped and reported; the video is still produced.
"""
from __future__ import annotations

import os
import wave

import numpy as np

SR = 48000
SFX_NAMES = ["whoosh", "impact", "big_impact", "block", "lightning", "rumble", "wind", "charge", "slide"]


def _noise(n, rng):
    return rng.standard_normal(n).astype(np.float32)


def _band(x, lo, hi):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, len(x)).astype(np.float32)


def _env(n, attack, decay_pow=1.0):
    t = np.linspace(0, 1, n, dtype=np.float32)
    a = max(1, int(attack * n))
    e = np.ones(n, np.float32)
    e[:a] = np.linspace(0, 1, a)
    e[a:] = (1 - t[a:]) ** decay_pow / max(1e-6, (1 - t[a]) ** decay_pow)
    return e


def _norm(x, peak=0.9):
    m = np.abs(x).max()
    return (x / m * peak).astype(np.float32) if m > 0 else x


def synth(name: str, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if name == "whoosh":
        n = int(0.45 * SR)
        segs = np.array_split(_noise(n, rng), 12)
        out = np.concatenate([_band(s, 300 + 250 * i, 1200 + 500 * i) for i, s in enumerate(segs)])
        return _norm(out * np.sin(np.linspace(0, np.pi, n)) ** 2, 0.7)
    if name in ("impact", "big_impact"):
        dur = 0.6 if name == "impact" else 1.4
        n = int(dur * SR)
        t = np.arange(n) / SR
        f0, f1 = (140, 38) if name == "impact" else (110, 28)
        freq = f1 + (f0 - f1) * np.exp(-t * 18)
        body = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t * (7 if name == "impact" else 3))
        crack = _band(_noise(n, rng), 1500, 9000) * np.exp(-t * 60)
        thump = _band(_noise(n, rng), 40, 300) * np.exp(-t * 14)
        return _norm(np.tanh((body + 0.6 * crack + 0.7 * thump) * 2.5), 0.95)
    if name == "block":
        n = int(0.5 * SR)
        t = np.arange(n) / SR
        ring = sum(np.sin(2 * np.pi * p * t + rng.uniform(0, 6)) * np.exp(-t * (9 + i * 4)) / (i + 1)
                   for i, p in enumerate([523, 1311, 2097, 3271, 4513]))
        hit = _band(_noise(n, rng), 800, 6000) * np.exp(-t * 80)
        thud = np.sin(2 * np.pi * 90 * t) * np.exp(-t * 25)
        return _norm(0.5 * ring + 0.8 * hit + 0.6 * thud, 0.85)
    if name == "lightning":
        n = int(1.0 * SR)
        x = np.zeros(n, np.float32)
        for _ in range(140):
            p = int(abs(rng.normal(0.12, 0.18)) * n) % n
            L = int(rng.integers(30, 900))
            x[p:p + L] += _noise(min(L, n - p), rng) * rng.uniform(0.2, 1.0)
        x = _band(x, 900, 14000) + 0.5 * _band(_noise(n, rng), 50, 400) * np.exp(-np.arange(n) / SR * 4)
        return _norm(x * _env(n, 0.002, 1.5), 0.8)
    if name == "rumble":
        n = int(2.2 * SR)
        return _norm(_band(_noise(n, rng), 25, 160) * _env(n, 0.05, 2.0), 0.9)
    if name == "wind":
        n = int(6.0 * SR)
        x = _band(_noise(n, rng), 200, 1800)
        lfo = 0.6 + 0.4 * np.sin(2 * np.pi * 0.35 * np.arange(n) / SR + 1.0)
        fade = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (0.8 * SR))
        return _norm(x * lfo * fade, 0.45)
    if name == "charge":
        n = int(0.9 * SR)
        t = np.arange(n) / SR
        f = 120 + 900 * (t / t[-1]) ** 2
        tone = np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.4
        hiss = _band(_noise(n, rng), 2000, 9000) * (t / t[-1]) * 0.5
        return _norm((tone + hiss) * (t / t[-1]) ** 1.5, 0.6)
    if name == "slide":
        n = int(0.9 * SR)
        x = _band(_noise(n, rng), 150, 2500)
        grit = ((rng.random(n) < 0.004) * rng.standard_normal(n) * 3).astype(np.float32)
        return _norm((x + _band(grit, 500, 6000)) * _env(n, 0.03, 1.2), 0.7)
    raise ValueError(name)


def write_wav(path: str, x: np.ndarray, sr: int = SR):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def make_sfx_bank(out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for i, n in enumerate(SFX_NAMES):
        p = os.path.join(out_dir, f"{n}.wav")
        if not os.path.exists(p):
            write_wav(p, synth(n, seed=i))
        out[n] = p
    return out


def plan_shot_sfx(shot: dict, impacts: list[int], n_frames: int, fps: float) -> list[dict]:
    """Place sounds on the shot's own timeline (frames). Hits land on detected motion peaks; a whoosh leads each
    hit; charge/lightning/rumble follow the storyboard tags."""
    cues = []
    tags = list(shot.get("sfx") or [])
    hit_kinds = [t for t in tags if t in ("impact", "block", "big_impact")] or (["impact"] if impacts else [])
    for j, f in enumerate(impacts):
        kind = hit_kinds[j % len(hit_kinds)] if hit_kinds else "impact"
        if shot.get("intensity", 2) >= 3 and j == len(impacts) - 1:
            kind = "big_impact"
        cues.append({"sfx": "whoosh", "frame": max(0, f - int(0.18 * fps)), "volume": 0.55})
        cues.append({"sfx": kind, "frame": f, "volume": 1.0 if kind != "block" else 0.85})
    if "charge" in tags:
        first = impacts[0] if impacts else int(n_frames * 0.5)
        cues.append({"sfx": "charge", "frame": max(0, first - int(0.8 * fps)), "volume": 0.6})
    if "lightning" in tags or "lightning" in (shot.get("fx") or []):
        cues.append({"sfx": "lightning", "frame": impacts[-1] if impacts else int(n_frames * 0.4), "volume": 0.8})
    if "rumble" in tags or shot.get("intensity", 2) >= 3:
        cues.append({"sfx": "rumble", "frame": impacts[-1] if impacts else int(n_frames * 0.4), "volume": 0.8})
    if "slide" in tags and impacts:
        cues.append({"sfx": "slide", "frame": min(n_frames - 1, impacts[0] + int(0.2 * fps)), "volume": 0.7})
    if not impacts and "whoosh" in tags:
        cues.append({"sfx": "whoosh", "frame": int(n_frames * 0.3), "volume": 0.6})
    return [c for c in cues if 0 <= c["frame"] < n_frames]


class Voice:
    """Kokoro-82M TTS. Construct lazily; raises if unavailable (caller skips dialogue)."""

    VOICES = ["am_michael", "af_heart", "am_fenrir", "af_bella"]

    def __init__(self, lang="a", cache_dir=None):
        if cache_dir:
            os.environ.setdefault("HF_HOME", cache_dir)
        import torch
        if not hasattr(torch.jit, "script"):  # newer PyTorch dropped it; spaCy's transformer plugin still decorates with it
            torch.jit.script = lambda fn=None, *a, **k: fn if fn is not None else (lambda f: f)
        from kokoro import KPipeline
        self.pipe = KPipeline(lang_code=lang, repo_id="hexgrad/Kokoro-82M")

    def say(self, text: str, out_path: str, voice_idx: int = 0, speed: float = 1.05) -> float:
        chunks = []
        for _, _, audio in self.pipe(text, voice=self.VOICES[voice_idx % len(self.VOICES)], speed=speed):
            chunks.append(np.asarray(audio, dtype=np.float32))
        x = np.concatenate(chunks) if chunks else np.zeros(2400, np.float32)
        write_wav(out_path, _norm(x, 0.9), sr=24000)
        return len(x) / 24000.0
