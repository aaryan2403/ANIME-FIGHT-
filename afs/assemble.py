"""Final assembly. One edit description ("props"), two renderers:

* Remotion (AnimeCut composition): transitions, virtual camera, impact frames, particles, lightning, audio mix.
* ffmpeg fallback: the same cuts, crossfades/whips/flash cuts and the same synced sound effects, dialogue and ambience,
  without the motion-graphics overlays. Used automatically when Remotion cannot render on the runtime.
"""
from __future__ import annotations

import json
import os
import subprocess


def render_remotion(remotion_dir: str, props: dict, out: str, timeout=3600) -> str:
    props_path = os.path.join(remotion_dir, f"props_{abs(hash(out)) % 10 ** 8}.json")
    json.dump(props, open(props_path, "w"), indent=1)
    cmd = ["npx", "remotion", "render", "src/index.ts", "AnimeCut", out, f"--props={props_path}", "--codec=h264",
           "--crf=17", "--audio-codec=aac", f"--concurrency={max(1, (os.cpu_count() or 2))}"]
    if os.environ.get("REMOTION_BROWSER_EXECUTABLE"):
        cmd.append("--browser-executable=" + os.environ["REMOTION_BROWSER_EXECUTABLE"])
    r = subprocess.run(cmd, cwd=remotion_dir, capture_output=True, text=True, timeout=timeout)
    if r.returncode or not os.path.exists(out):
        raise RuntimeError("Remotion render failed:\n" + (r.stdout + r.stderr)[-3000:])
    return out


def render_ffmpeg(public_dir: str, props: dict, out: str, timeout=3600) -> str:
    """Same edit with plain ffmpeg. Paths in props are relative to the Remotion public/ folder."""
    fps, W, H = props["fps"], props["width"], props["height"]
    shots = props["shots"]
    inputs, fc = [], []
    for i, s in enumerate(shots):
        inputs += ["-i", os.path.join(public_dir, s["src"])]
        dur = s["durationInFrames"] / fps
        rate = s.get("playbackRate", 1.0) or 1.0
        fc.append(f"[{i}:v]setpts=PTS/{rate},fps={fps},scale={W}:{H}:force_original_aspect_ratio=increase,"
                  f"crop={W}:{H},setsar=1,trim=duration={dur:.4f},tpad=stop_mode=clone:stop_duration=1,"
                  f"trim=duration={dur:.4f},setpts=PTS-STARTPTS,format=yuv420p,settb=1/{fps}[v{i}]")
    # chain transitions; xfade offsets are on the running output timeline
    cur, t_end = "v0", shots[0]["durationInFrames"] / fps
    for i in range(1, len(shots)):
        s = shots[i]
        tf = s.get("transitionFrames", 0)
        kind = s.get("transition", "cut")
        if tf > 0:
            td = tf / fps
            effect = {"fade": "fade", "whip": "slideleft"}.get(kind, "fade")
            fc.append(f"[{cur}][v{i}]xfade=transition={effect}:duration={td:.4f}:offset={t_end - td:.4f},"
                      f"settb=1/{fps}[x{i}]")
            t_end += s["durationInFrames"] / fps - td
        else:
            if kind == "flash":  # white pop on the incoming shot
                fc.append(f"[v{i}]fade=t=in:st=0:d={3 / 24:.4f}:color=white,settb=1/{fps}[f{i}]")
                src = f"f{i}"
            else:
                src = f"v{i}"
            # concat resets the timebase; xfade needs both inputs on the same one, so normalise after every join
            fc.append(f"[{cur}][{src}]concat=n=2:v=1:a=0,settb=1/{fps}[x{i}]")
            t_end += s["durationInFrames"] / fps
        cur = f"x{i}"
    total = props["durationInFrames"] / fps
    fc.append(f"[{cur}]trim=duration={total:.4f},setpts=PTS-STARTPTS[vout]")
    # audio: ambience + every cue at its frame
    cues = []
    amb = props.get("ambience")
    if amb:
        cues.append((os.path.join(public_dir, amb["src"]), 0.0, amb.get("volume", 0.25), True))
    for c in props.get("sfx", []) + props.get("dialogue", []):
        cues.append((os.path.join(public_dir, c["src"]), max(0.0, c["from"] / fps), c.get("volume", 1.0), False))
    base = len(shots)
    labels = []
    for k, (path, at, vol, loop) in enumerate(cues):
        if loop:
            inputs += ["-stream_loop", "-1", "-i", path]
        else:
            inputs += ["-i", path]
        ms = int(at * 1000)
        fc.append(f"[{base + k}:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={vol},"
                  f"adelay={ms}|{ms},atrim=duration={total:.4f}[a{k}]")
        labels.append(f"[a{k}]")
    if labels:
        fc.append(f"{''.join(labels)}amix=inputs={len(labels)}:normalize=0:duration=longest,"
                  f"apad,atrim=duration={total:.4f},alimiter=limit=0.95[aout]")
    else:
        inputs += ["-f", "lavfi", "-t", f"{total:.4f}", "-i", "anullsrc=r=48000:cl=stereo"]
        fc.append(f"[{base}:a]anull[aout]")
    graph_file = out + ".filter.txt"
    open(graph_file, "w").write(";\n".join(fc))
    cmd = ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex_script", graph_file, "-map", "[vout]", "-map", "[aout]",
           "-r", str(fps), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-c:a", "aac", "-b:a", "192k",
           "-t", f"{total:.4f}", out]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode or not os.path.exists(out):
        raise RuntimeError("ffmpeg assembly failed:\n" + r.stderr[-3000:])
    return out


def test_props(clips: list[str], public_dir: str, sfx_wav: str | None, fps=24) -> dict:
    """Three clips joined by a flash cut and a crossfade, plus one hit sound: exactly 2.0 s (60 frames - 12 overlap)."""
    os.makedirs(os.path.join(public_dir, "afs_selftest"), exist_ok=True)
    shots = []
    for i, c in enumerate(clips):
        name = f"afs_selftest/clip{i}.mp4"
        dst = os.path.join(public_dir, name)
        if os.path.abspath(c) != os.path.abspath(dst):
            import shutil
            shutil.copy(c, dst)
        kind = ["cut", "flash", "fade"][i % 3]
        shots.append({"src": name, "durationInFrames": 20 * fps // 24, "playbackRate": 1.0, "transition": kind,
                      "transitionFrames": (12 * fps // 24) if kind == "fade" else 0, "move": "static", "fx": ["impact"], "impacts": [10], "strong": [10],
                      "intensity": 2})
    sfx = []
    if sfx_wav:
        import shutil
        shutil.copy(sfx_wav, os.path.join(public_dir, "afs_selftest", "hit.wav"))
        sfx = [{"src": "afs_selftest/hit.wav", "from": 10, "volume": 1.0}]
    total = sum(s["durationInFrames"] for s in shots) - sum(s["transitionFrames"] for s in shots)
    return {"fps": fps, "width": 320, "height": 180, "durationInFrames": total, "shots": shots, "sfx": sfx,
            "dialogue": [], "ambience": None}
