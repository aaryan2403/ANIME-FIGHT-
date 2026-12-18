"""Storyboard + fight choreography from a free-text description.

Primary: a small local LLM (Qwen2.5-1.5B-Instruct, Apache-2.0) writes a JSON shot list.
Fallback: a deterministic choreography engine. Every LLM output is validated/sanitised, so the
pipeline never depends on the LLM behaving.
"""
from __future__ import annotations

import json
import math
import random
import re

SHOT_SECONDS = 3.0  # one Wan 2.2 TI2V-5B segment: 73 frames @ 24 fps

CAMERAS = {
    "wide": "wide shot, full bodies visible head to toe",
    "side": "side-profile shot, full bodies in profile",
    "rear": "shot from behind one fighter, over-the-back view, full bodies",
    "low_angle": "low-angle shot looking up, full bodies, dramatic perspective",
    "high_angle": "high-angle shot looking down at the fighters, full bodies",
    "aerial": "extreme wide aerial shot, small full-body figures",
    "tracking": "tracking shot moving alongside the action, full bodies",
}
MOVES = {
    "push_in": "slow camera push-in",
    "pull_out": "camera pulls back",
    "pan_left": "camera pans left following the action",
    "pan_right": "camera pans right following the action",
    "orbit": "camera orbits around the fighters",
    "crane_up": "camera cranes upward",
    "shake": "handheld camera shake on impacts",
}
TRANSITIONS = ["cut", "flash", "whip", "fade"]
FX = ["impact", "dust", "speedlines", "lightning", "shockwave", "debris"]
SFX = ["whoosh", "impact", "big_impact", "block", "lightning", "rumble", "wind", "charge", "slide"]

# beats used by the fallback choreographer (and as hints for the LLM)
BEATS = [
    dict(camera="wide", move="push_in", intensity=1, action="the fighters face off, settling into stances as wind blows dust between them",
         fx=["dust"], sfx=["wind"], transition="fade"),
    dict(camera="side", move="pan_right", intensity=2, action="one fighter dashes in with a fast punch, the other slips aside and counters",
         fx=["speedlines", "impact", "dust"], sfx=["whoosh", "impact"], transition="cut"),
    dict(camera="low_angle", move="shake", intensity=2, action="a rapid exchange of punches and kicks, both fighters blocking with forearms, sparks at each block",
         fx=["impact", "dust"], sfx=["block", "block", "impact"], transition="whip"),
    dict(camera="rear", move="pull_out", intensity=2, action="a counterattack flurry drives the opponent backwards, feet sliding and carving a dust trail",
         fx=["impact", "speedlines", "dust"], sfx=["charge", "impact", "slide"], transition="cut"),
    dict(camera="tracking", move="pan_left", intensity=2, action="both fighters sprint across the ground trading blows mid-run, dodging and weaving",
         fx=["speedlines", "dust"], sfx=["whoosh", "whoosh", "impact"], transition="whip"),
    dict(camera="high_angle", move="orbit", intensity=2, action="the fighters circle each other, then lunge, a high kick is ducked and answered with an uppercut",
         fx=["impact", "debris"], sfx=["whoosh", "impact"], transition="cut"),
    dict(camera="aerial", move="crane_up", intensity=3, action="both fighters leap and collide in mid-air, a shockwave of energy and lightning bursts outward",
         fx=["shockwave", "lightning", "impact", "debris"], sfx=["charge", "big_impact", "lightning", "rumble"], transition="flash"),
]


def n_shots_for(seconds: float) -> int:
    return max(2, int(math.ceil(seconds / SHOT_SECONDS)))


def quoted_lines(text: str) -> list[str]:
    """Dialogue is only ever taken verbatim from quotes in the user's description."""
    out = re.findall(r'"([^"]{2,200})"|“([^”]{2,200})”', text)
    return [a or b for a, b in out]


def fallback_storyboard(description: str, seconds: float, names: list[str], seed: int = 0) -> list[dict]:
    n = n_shots_for(seconds)
    rng = random.Random(seed)
    middle = BEATS[1:-1]
    shots = [dict(BEATS[0])]
    while len(shots) < n - 1:
        b = dict(rng.choice(middle))
        if b["camera"] == shots[-1]["camera"]:
            continue
        shots.append(b)
    shots.append(dict(BEATS[-1]))
    shots = shots[:n]
    lines = quoted_lines(description)
    for i, s in enumerate(shots):
        s["continuous"] = i > 0 and s["transition"] == "cut" and i % 3 != 0
        s["dialogue"] = []
    for j, line in enumerate(lines):
        shots[min(len(shots) - 1, j * max(1, len(shots) // max(1, len(lines))))]["dialogue"].append(
            {"speaker": names[j % len(names)] if names else "narrator", "text": line})
    return sanitize(shots, description, seconds, names)


def sanitize(shots: list, description: str, seconds: float, names: list[str]) -> list[dict]:
    n = n_shots_for(seconds)
    clean = []
    for i, s in enumerate(shots[:n]):
        if not isinstance(s, dict):
            continue
        cam = s.get("camera") if s.get("camera") in CAMERAS else BEATS[i % len(BEATS)]["camera"]
        move = s.get("move") if s.get("move") in MOVES else BEATS[i % len(BEATS)]["move"]
        tr = s.get("transition") if s.get("transition") in TRANSITIONS else "cut"
        action = str(s.get("action") or BEATS[i % len(BEATS)]["action"])[:400]
        # no facial close-ups, ever
        action = re.sub(r"(?i)\b(extreme\s+)?close[- ]?up\b|\bportrait\b|\bheadshot\b", "full-body shot", action)
        fx = [f for f in (s.get("fx") or []) if f in FX][:5]
        sfx = [f for f in (s.get("sfx") or []) if f in SFX][:5] or ["whoosh"]
        dlg = []
        allowed = set(quoted_lines(description))
        for d in s.get("dialogue") or []:
            if isinstance(d, dict) and str(d.get("text", "")).strip() in allowed:
                dlg.append({"speaker": str(d.get("speaker") or "narrator")[:40], "text": str(d["text"]).strip()})
        intensity = s.get("intensity", 2)
        intensity = int(intensity) if str(intensity).isdigit() and 1 <= int(intensity) <= 3 else 2
        clean.append(dict(camera=cam, move=move, transition=tr if i else "fade", action=action, fx=fx, sfx=sfx,
                          intensity=intensity, dialogue=dlg, continuous=bool(s.get("continuous")) and i > 0))
    while len(clean) < n:  # pad with fallback beats
        b = dict(BEATS[len(clean) % len(BEATS)])
        b.update(dialogue=[], continuous=False)
        clean.append(sanitize([b], description, SHOT_SECONDS, names)[0])
    clean[-1]["continuous"] = clean[-1]["continuous"] and len(clean) > 1
    # finale: always a climactic, effect-heavy last shot
    last = clean[-1]
    last["intensity"] = 3
    for f in ("impact", "shockwave", "debris"):
        if f not in last["fx"]:
            last["fx"].append(f)
    if "big_impact" not in last["sfx"]:
        last["sfx"].append("big_impact")
    # rhythm: avoid an all-hard-cut edit
    if len(clean) > 2 and all(s["transition"] == "cut" for s in clean[1:]):
        for i in range(2, len(clean), 3):
            clean[i]["transition"] = "whip" if (i // 3) % 2 == 0 else "flash"
        clean[-1]["transition"] = "flash"
    # quoted lines the LLM did not place are distributed evenly, each spoken once
    lines = quoted_lines(description)
    placed = {d["text"] for s in clean for d in s["dialogue"]}
    missing = [l for l in lines if l not in placed]
    for j, line in enumerate(missing):
        k = min(len(clean) - 1, int((j + 1) * len(clean) / (len(missing) + 1)))
        before = description.split(line)[0][-160:].lower()
        hits = [(before.rfind(n.lower()), n) for n in names if before.rfind(n.lower()) >= 0]
        speaker = max(hits)[1] if hits else None
        clean[k]["dialogue"].append({"speaker": speaker or (names[j % len(names)] if names else "narrator"), "text": line})
    for i, s in enumerate(clean):
        s["id"] = f"s{i + 1:02d}"
        s["action"] = re.sub(r"(?i)\b(speed ?lines?|sfx|fx|vfx)\b", "speed", s["action"]).strip().rstrip(".")
    return clean


LLM_SYSTEM = """You are an anime action director. Turn the user's story into a shot list for a {seconds:.0f}-second, \
2D Japanese anime fight scene made of exactly {n} shots of 3 seconds each.
Rules: full-body framing only (never close-ups or faces), fluid martial arts (punches, kicks, dodges, blocks, counters), \
escalate toward a climax in the final shot, vary camera angles, describe visible motion only.
Characters: {chars}
Return ONLY a JSON array of {n} objects with keys:
"camera": one of {cams}; "move": one of {moves}; "transition": one of {trs};
"action": one sentence of visible motion naming the characters; "intensity": 1, 2 or 3;
"fx": subset of {fx}; "sfx": subset of {sfx}; "continuous": true if it continues the previous shot's moment;
"dialogue": list of {{"speaker","text"}} using ONLY these exact quoted lines (or []): {lines}"""


class LLMStoryboarder:
    def __init__(self, model_id="Qwen/Qwen2.5-1.5B-Instruct", cache_dir=None, device=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, cache_dir=cache_dir, dtype=torch.float16 if self.device == "cuda" else torch.float32).to(self.device)
        self.model.eval()

    def unload(self):
        del self.model
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def __call__(self, description: str, seconds: float, characters: list[dict], seed=0, max_new_tokens=1400) -> list | None:
        n = n_shots_for(seconds)
        chars = "; ".join(f"{c['name']}: {c['caption']}" for c in characters) or "two fighters"
        sys_p = LLM_SYSTEM.format(seconds=seconds, n=n, chars=chars, cams=list(CAMERAS), moves=list(MOVES), trs=TRANSITIONS,
                                  fx=FX, sfx=SFX, lines=quoted_lines(description) or "[]")
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": description}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = {k: v.to(self.device) for k, v in ids.items()}
        self.torch.manual_seed(seed)
        with self.torch.inference_mode():
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.9)
        text = self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        return parse_json_list(text)


def parse_json_list(text: str):
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("[")
    if start < 0:
        return None
    depth, end = 0, None
    for i, ch in enumerate(text[start:], start):
        depth += ch == "["
        depth -= ch == "]"
        if depth == 0:
            end = i
            break
    chunk = text[start:end + 1] if end else text[start:] + "]"
    for attempt in (chunk, re.sub(r",\s*([\]}])", r"\1", chunk)):
        try:
            v = json.loads(attempt)
            return v if isinstance(v, list) else None
        except Exception:
            continue
    return None


def make_storyboard(description: str, seconds: float, characters: list[dict], llm: LLMStoryboarder | None = None,
                    seed: int = 0, log=print) -> tuple[list[dict], str]:
    names = [c["name"] for c in characters]
    if llm is not None:
        for attempt in range(2):
            try:
                raw = llm(description, seconds, characters, seed=seed + attempt)
                if raw and len(raw) >= max(1, n_shots_for(seconds) // 2):
                    return sanitize(raw, description, seconds, names), "llm"
                log(f"   storyboard LLM attempt {attempt + 1}: unusable output, retrying")
            except Exception as e:  # noqa: BLE001
                log(f"   storyboard LLM error: {e}")
    return fallback_storyboard(description, seconds, names, seed), "fallback"


STYLE = ("masterpiece Japanese 2D TV anime, cel shading, clean bold lineart, hand-drawn key animation, sakuga action, "
         "vivid flat colors, painted anime background, dynamic composition")
NEGATIVE = ("close-up, face close-up, portrait, headshot, talking head, text, subtitles, watermark, logo, 3D render, CGI, "
            "photorealistic, live action, blurry, low quality, deformed, distorted anatomy, extra limbs, extra fingers, "
            "fused bodies, melting, morphing, static, still image, slideshow, frozen, crowd, duplicate characters")


def shot_prompt(shot: dict, characters: list[dict], setting: str) -> str:
    chars = "; ".join(f"{c['name']}: {c['caption']}" for c in characters)
    return (f"{shot['action']}. {CAMERAS[shot['camera']]}, {MOVES[shot['move']]}. Setting: {setting}. "
            f"Characters: {chars}. {STYLE}")


def keyframe_prompt(shot: dict, characters: list[dict], setting: str) -> str:
    chars = "; ".join(f"{c['name']}: {c['caption']}" for c in characters)
    return (f"{CAMERAS[shot['camera']]} of {', '.join(c['name'] for c in characters)} in fighting stances, "
            f"{shot['action']}. Setting: {setting}. Characters: {chars}. {STYLE}")


def setting_from(description: str) -> str:
    m = re.search(r"(?i)\b(?:in|at|on|inside|atop|across)\s+(?:a|an|the)\s+([^.,;\"]{3,80})", description)
    return m.group(0).strip() if m else "a ruined stone courtyard at dusk with cracked ground and drifting dust"
