"""One genuine 3-second Wan 2.2 clip on the Colab GPU: no storyboard, keyframes, sprites, upscaling or editing.

Two ORIGINAL fighters (not based on any existing franchise) exchange a punch, a deflection and a palm-strike counter.
Text-to-video only, so every pixel of motion comes from the Wan 2.2 diffusion model.
"""
from __future__ import annotations

import base64
import os
import subprocess
import time

from . import setup
from .comfy import ComfyError, wan_graph

PROMPT = (
    "2D Japanese TV anime fight scene, cel shading, clean bold lineart, flat colors, hand-drawn animation, "
    "wide full-body side view of two martial artists on a dusty stone courtyard at sunset. "
    "On the left, Kaede: a young woman with short silver hair in a high ponytail, crimson sleeveless martial-arts top, "
    "black wrapped forearms, grey loose trousers. On the right, Ryo: a tall young man with spiky dark-teal hair, "
    "olive-green sleeveless vest, orange sash, bandaged fists. "
    "Ryo lunges forward and throws a fast right punch, Kaede sidesteps and deflects it with her forearm, then twists "
    "her hips and drives an open-palm strike into his chest, Ryo skids backwards, dust bursts from his feet. "
    "Dynamic full-body motion, fluid martial arts, camera tracks sideways, both fighters fully visible head to toe."
)
NEGATIVE = (
    "static, still image, frozen, slideshow, slow motion, face close-up, portrait, cropped body, extra limbs, "
    "extra arms, missing limbs, deformed hands, fused fingers, distorted body, melting, morphing, duplicate person, "
    "3D render, CGI, photorealistic, realistic photo, blurry, low quality, jpeg artifacts, text, subtitles, watermark, "
    "logo, worst quality"
)
SIZES = [(832, 480), (704, 400), (640, 352)]  # tried in order if the GPU runs out of memory
FRAMES = 73      # 73 frames at 24 fps = 3.04 s (Wan needs 4n+1 frames)
FPS = 24
STEPS = 30
CFG = 5.0


def _frames_to_mp4(files: list[str], out: str):
    lst = out + ".txt"
    with open(lst, "w") as fh:
        for f in files:
            fh.write(f"file '{f}'\nduration {1 / FPS:.6f}\n")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-r", str(FPS),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart", out], check=True)
    os.remove(lst)


def _motion_report(files: list[str]) -> dict:
    """Mean per-frame change and how much of the frame moves: a sprite slide changes few pixels, real animation many."""
    import numpy as np
    from PIL import Image
    prev, diffs, moving = None, [], []
    for f in files:
        a = np.asarray(Image.open(f).convert("L").resize((208, 120)), dtype=np.float32)
        if prev is not None:
            d = np.abs(a - prev)
            diffs.append(float(d.mean()))
            moving.append(float((d > 12).mean()))
        prev = a
    frozen = sum(1 for d in diffs if d < 0.3)
    return {"mean_change": round(sum(diffs) / len(diffs), 2), "moving_area": round(sum(moving) / len(moving), 3),
            "frozen_steps": frozen, "frames": len(files)}


def _sheet(files: list[str], out: str):
    from PIL import Image
    pick = [files[int(i * (len(files) - 1) / 11)] for i in range(12)]
    ims = [Image.open(p).convert("RGB") for p in pick]
    w, h = 416, int(416 * ims[0].height / ims[0].width)
    sheet = Image.new("RGB", (w * 4, h * 3))
    for i, im in enumerate(ims):
        sheet.paste(im.resize((w, h)), ((i % 4) * w, (i // 4) * h))
    sheet.save(out, quality=90)


def run(root: str = "/content", repo_dir: str | None = None, takes: int = 2, log=print) -> list[str]:
    t_start = time.time()
    prof = setup.detect_gpu()  # stops here with the exact menu path if no GPU is attached
    log(f"GPU: {prof.gpu} ({prof.vram_gb} GB)")
    cache, persistent, note = setup.choose_cache(root)
    log(note)
    comfy = setup.install(root, repo_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__))), log)
    setup.fetch_models(cache, os.path.join(comfy, "models"), log)
    env = setup.Env(root=root, cache=cache, persistent=persistent, comfy_dir=comfy, comfy_url="http://127.0.0.1:8188",
                    remotion_dir="", hf_cache=os.path.join(cache, "hf"), outputs=os.path.join(cache, "outputs"),
                    projects=os.path.join(cache, "projects"), profile=prof)
    setup.check_dependencies(comfy, os.path.join(comfy, "models", "text_encoders", env.models.clip), log)
    client = setup.preflight(env, log)  # tries normal, low-VRAM and CPU-offload modes
    out_dir = os.path.join(env.outputs, "wan_3s_test")
    os.makedirs(out_dir, exist_ok=True)
    log(f"setup finished in {(time.time() - t_start) / 60:.1f} min")

    results, size_i, lowvram = [], 0, False
    for take in range(1, takes + 1):
        seed = 20260 + take
        while True:
            w, h = SIZES[size_i]
            log(f"\n🎬 take {take}/{takes}: Wan 2.2 TI2V-5B text-to-video, {w}x{h}, {FRAMES} frames, {STEPS} steps, "
                f"seed {seed}")
            t0 = time.time()
            try:
                files = client.run(wan_graph(env.models, PROMPT, NEGATIVE, w, h, FRAMES, seed, STEPS, CFG,
                                             prefix=f"wan3s_take{take}_{w}"), timeout=5400, log=log)
                break
            except ComfyError as e:
                text = str(e) + setup.comfy_log_tail(env, 30)
                if not setup.is_oom(text):
                    raise
                if not lowvram:
                    log("⚠ GPU out of memory: restarting ComfyUI in low-VRAM mode and retrying")
                    lowvram = True
                elif size_i + 1 < len(SIZES):
                    size_i += 1
                    log(f"⚠ still out of memory: retrying at {SIZES[size_i][0]}x{SIZES[size_i][1]}")
                else:
                    raise
                setup.stop_comfy()
                client = setup.start_comfy(env, "--lowvram", log)
        secs = time.time() - t0
        if len(files) != FRAMES:
            raise RuntimeError(f"Wan returned {len(files)} frames instead of {FRAMES}")
        mp4 = os.path.join(out_dir, f"wan_3s_take{take}_seed{seed}.mp4")
        _frames_to_mp4(files, mp4)
        _sheet(files, mp4.replace(".mp4", "_frames.jpg"))
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp4],
                                   capture_output=True, text=True).stdout.strip() or 0)
        m = _motion_report(files)
        log(f"✔ take {take}: {mp4} ({dur:.2f} s, generated in {secs / 60:.1f} min)\n"
            f"   motion: mean change {m['mean_change']} per frame, {m['moving_area'] * 100:.0f}% of the frame moving, "
            f"{m['frozen_steps']} frozen frame steps")
        results.append(mp4)
    log(f"\nAll takes saved in {out_dir}. Total time {(time.time() - t_start) / 60:.1f} min.\n"
        "These numbers only prove the clip is real moving video; judge the fight quality by watching it.")
    return results


def show(paths: list[str]):
    """Play the clips and show the frame sheets inside the notebook."""
    from IPython.display import HTML, display
    for p in paths:
        data = base64.b64encode(open(p, "rb").read()).decode()
        sheet = base64.b64encode(open(p.replace(".mp4", "_frames.jpg"), "rb").read()).decode()
        display(HTML(f"<h3>{os.path.basename(p)}</h3><video width=832 controls loop autoplay muted>"
                     f"<source src='data:video/mp4;base64,{data}' type='video/mp4'></video>"
                     f"<p>12 evenly spaced frames:</p><img width=832 src='data:image/jpeg;base64,{sheet}'>"))
