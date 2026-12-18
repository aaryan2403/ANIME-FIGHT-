"""Self-diagnosis and repair.

Every check runs in a fresh Python interpreter (so it sees exactly what ComfyUI and the pipeline will see, never a
stale module already loaded in the notebook kernel), tries known repairs, re-checks, and falls back to a degraded but
working configuration where one exists. Results go to a report on Google Drive that can be pasted back for support.

Status per check: ok · repaired · fallback (works with reduced features) · failed (blocks generation).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
import traceback

OK, REPAIRED, FALLBACK, FAILED = "ok", "repaired", "fallback", "failed"
ICON = {OK: "✔", REPAIRED: "🛠", FALLBACK: "↘", FAILED: "✖"}


class Report:
    def __init__(self, out_dir: str, log=print):
        self.out_dir, self.log = out_dir, log
        self.entries: list[dict] = []
        self.started = time.strftime("%Y-%m-%d %H:%M:%S")
        self.extra: dict = {}

    def add(self, check: str, status: str, detail: str = "", action: str = "") -> dict:
        e = {"check": check, "status": status, "detail": detail.strip(), "action": action.strip(), "time": time.strftime("%H:%M:%S")}
        self.entries.append(e)
        line = f"{ICON[status]} {check}: {status}" + (f" — {e['detail'][:300]}" if e["detail"] else "")
        if e["action"]:
            line += f"\n   ➜ what you need to do: {e['action']}"
        self.log(line)
        self.save()
        return e

    @property
    def failed(self) -> list[dict]:
        return [e for e in self.entries if e["status"] == FAILED]

    def text(self) -> str:
        lines = [f"Anime Fight Studio diagnostic report — started {self.started}", ""]
        for e in self.entries:
            lines.append(f"[{e['time']}] {ICON[e['status']]} {e['check']}: {e['status']}")
            if e["detail"]:
                lines += ["    " + x for x in e["detail"].splitlines()[:40]]
            if e["action"]:
                lines.append("    ➜ " + e["action"])
        for k, v in self.extra.items():
            lines += ["", f"--- {k} ---", str(v)[-6000:]]
        return "\n".join(lines)

    def save(self) -> str:
        try:
            os.makedirs(self.out_dir, exist_ok=True)
            p = os.path.join(self.out_dir, "latest_report.txt")
            open(p, "w").write(self.text())
            json.dump({"started": self.started, "entries": self.entries}, open(os.path.join(self.out_dir, "latest_report.json"), "w"),
                      indent=1)
            return p
        except Exception:  # noqa: BLE001  (reporting must never break the run)
            return ""


def run_py(code: str, *args, timeout=900, cwd=None) -> tuple[bool, str]:
    """Run code in a fresh interpreter; success means exit 0 and a final 'AFS_OK' line."""
    try:
        r = subprocess.run([sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout}s"
    out = (r.stdout + r.stderr)
    return (r.returncode == 0 and "AFS_OK" in r.stdout), out[-4000:]


def sh_ok(cmd: str, timeout=1800, cwd=None) -> tuple[bool, str]:
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout}s: {cmd}"
    return r.returncode == 0, (r.stdout + r.stderr)[-3000:]


# ------------------------------------------------------------------ individual checks
def check_gpu(rep: Report, allow_cpu=False) -> bool:
    code = textwrap.dedent("""
        import torch
        print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
            y = (x @ x).float().sum().item()
            print("gpu", p.name, round(p.total_memory / 2**30, 1), "GB, matmul ok", y == y)
            print("AFS_OK")
        """)
    ok, out = run_py(code, timeout=300)
    if ok:
        rep.add("GPU", OK, out.strip().splitlines()[-2] if len(out.strip().splitlines()) > 1 else out)
        return True
    smi_ok, smi = sh_ok("nvidia-smi", timeout=60)
    if allow_cpu:
        rep.add("GPU", FALLBACK, "no CUDA GPU (test mode: continuing on CPU)\n" + out[-500:])
        return True
    if smi_ok:
        rep.add("GPU", FAILED, "nvidia-smi sees a GPU but PyTorch cannot use it:\n" + out[-1500:],
                "Runtime → Disconnect and delete runtime, then Runtime → Run all (a package install replaced Colab's PyTorch).")
    else:
        rep.add("GPU", FAILED, "no NVIDIA GPU attached to this runtime",
                "Runtime → Change runtime type → T4 GPU → Save, then Runtime → Run all. If Colab says no GPU is available, "
                "your free GPU quota is used up for now: try again later (usually a few hours).")
    return False


# import name → (pip spec, essential?, alternative pip spec used as fallback)
PACKAGES = {
    "numpy": ("numpy", True, None),
    "PIL": ("Pillow", True, None),
    "yaml": ("pyyaml", True, None),
    "safetensors": ("safetensors>=0.4.2", True, None),
    "transformers": ("transformers>=4.50.3", True, None),
    "tokenizers": ("tokenizers>=0.13.3", True, None),
    "sentencepiece": ("sentencepiece==0.2.2", True, None),
    "google.protobuf": ("protobuf>=3.20", True, None),
    "gguf": ("gguf>=0.13.0", True, None),
    "einops": ("einops", True, None),
    "scipy": ("scipy", True, None),
    "av": ("av>=14.2.0", True, None),
    "aiohttp": ("aiohttp>=3.11.8", True, None),
    "spandrel": ("spandrel", True, None),
    "kornia": ("kornia>=0.7.1", True, None),
    "huggingface_hub": ("huggingface_hub", True, None),
    "gradio": ("gradio>=5", True, None),
    "onnxruntime": ("onnxruntime-gpu", False, "onnxruntime"),
    "rembg": ("rembg[gpu]", False, "rembg"),
    "soundfile": ("soundfile", False, None),
}


def _import_probe(names) -> tuple[list[str], str]:
    code = textwrap.dedent("""
        import importlib, sys, traceback
        bad = []
        for n in sys.argv[1:]:
            try:
                importlib.import_module(n)
            except BaseException as e:
                bad.append(n)
                print("FAIL", n, type(e).__name__, str(e)[:300])
        print("BAD=" + ",".join(bad))
        print("AFS_OK")
        """)
    ok, out = run_py(code, *names, timeout=600)
    line = next((x for x in out.splitlines() if x.startswith("BAD=")), None)
    if line is None:
        return list(names), out
    return [x for x in line[4:].split(",") if x], out


def check_packages(rep: Report, pip_install) -> dict:
    """Import every package the pipeline needs in a fresh interpreter; reinstall what fails; alternatives last."""
    bad, out = _import_probe(PACKAGES)
    if not bad:
        rep.add("Python packages", OK, f"{len(PACKAGES)} packages import cleanly")
        return {"rembg": True}
    first = out
    pip_install([PACKAGES[n][0] for n in bad], force=True)
    bad2, out2 = _import_probe(bad)
    for n in list(bad2):
        alt = PACKAGES[n][2]
        if alt:
            pip_install([alt], force=True)
    bad3, out3 = _import_probe(bad2) if bad2 else ([], "")
    fixed = [n for n in bad if n not in bad3]
    essential_left = [n for n in bad3 if PACKAGES[n][1]]
    optional_left = [n for n in bad3 if not PACKAGES[n][1]]
    if fixed:
        rep.add("Python packages", REPAIRED, f"reinstalled: {', '.join(fixed)}\n" + first[-1200:])
    if optional_left:
        rep.add("Optional packages", FALLBACK, f"still unavailable: {', '.join(optional_left)} "
                "(background removal falls back to a simple matte)\n" + out3[-800:])
    if essential_left:
        rep.add("Essential packages", FAILED, f"cannot import: {', '.join(essential_left)}\n" + out3[-1500:],
                "Runtime → Disconnect and delete runtime, then Runtime → Run all. If it fails again, send the report.")
    return {"rembg": "rembg" not in bad3}


def check_tools(rep: Report, install_node) -> bool:
    good = True
    for tool, fix in (("ffmpeg", "apt-get install -y -qq ffmpeg"), ("ffprobe", "apt-get install -y -qq ffmpeg"),
                      ("git", "apt-get install -y -qq git")):
        if shutil.which(tool):
            continue
        ok, out = sh_ok(f"(apt-get update -qq || true) && {fix}", timeout=900)
        if shutil.which(tool):
            rep.add(f"tool {tool}", REPAIRED, "installed with apt")
        else:
            rep.add(f"tool {tool}", FAILED, out, "Runtime → Disconnect and delete runtime, then Runtime → Run all.")
            good = False
    try:
        install_node()
        v = subprocess.run(["node", "-v"], capture_output=True, text=True).stdout.strip()
        rep.add("Node.js", OK, v)
    except Exception as e:  # noqa: BLE001
        rep.add("Node.js", FALLBACK, f"unavailable ({e}); final assembly will use the ffmpeg fallback editor")
    return good


def check_disk(rep: Report, root: str, cache: str, need_local_gb=14.0):
    free = shutil.disk_usage(root).free / 2 ** 30
    if free < need_local_gb:
        for d in (os.path.expanduser("~/.cache/pip"), "/tmp/pip-*", os.path.join(cache, "hf_dl"),
                  os.path.join(root, "ComfyUI", "temp")):
            subprocess.run(f"rm -rf {d}", shell=True)
        free2 = shutil.disk_usage(root).free / 2 ** 30
        status = REPAIRED if free2 >= need_local_gb else FALLBACK
        rep.add("Local disk", status, f"{free:.1f} GB free → {free2:.1f} GB after clearing caches"
                + ("" if status == REPAIRED else "; models will be read from Drive directly (slower)"))
    else:
        rep.add("Local disk", OK, f"{free:.1f} GB free")
    if cache.startswith("/content/drive"):
        try:
            dfree = shutil.disk_usage(cache).free / 2 ** 30
            rep.add("Google Drive", OK if dfree > 2 else FALLBACK, f"{dfree:.1f} GB free"
                    + ("" if dfree > 2 else " — finished videos may not fit; free some Drive space"))
        except Exception as e:  # noqa: BLE001
            rep.add("Google Drive", FALLBACK, f"cannot read free space ({e})")


REQUIRED_NODES = ["UnetLoaderGGUF", "CLIPLoaderGGUF", "VAELoader", "ModelSamplingSD3", "CLIPTextEncode", "KSampler",
                  "VAEDecodeTiled", "VAEEncode", "SaveImage", "LoadImage", "ImageScale", "AFSWanStartEndLatent"]

_NODE_PROBE = textwrap.dedent("""
    import asyncio, os, sys
    comfy_dir, required = sys.argv[1], sys.argv[2].split(","); sys.argv = sys.argv[:1]
    sys.path.insert(0, comfy_dir); os.chdir(comfy_dir)
    import comfy.options; comfy.options.enable_args_parsing()
    from comfy.cli_args import args
    import torch
    args.cpu = not torch.cuda.is_available()
    import nodes
    asyncio.run(nodes.init_extra_nodes())
    print("NODE_COUNT=%d" % len(nodes.NODE_CLASS_MAPPINGS))
    print("MISSING=" + ",".join(n for n in required if n not in nodes.NODE_CLASS_MAPPINGS))
    print("AFS_OK")
    """)


def check_comfy_nodes(rep: Report, comfy_dir: str, reinstall) -> bool:
    def probe():
        ok, out = run_py(_NODE_PROBE, comfy_dir, ",".join(REQUIRED_NODES), timeout=900)
        line = next((x for x in out.splitlines() if x.startswith("MISSING=")), None)
        if line is None:  # the probe itself crashed: treat every node as missing, keep the error for the report
            return list(REQUIRED_NODES), out
        return [n for n in line[8:].split(",") if n], out
    missing, out = probe()
    if not missing:
        rep.add("ComfyUI nodes", OK, f"all {len(REQUIRED_NODES)} required nodes load")
        return True
    first = out
    reinstall()
    missing, out = probe()
    if not missing:
        rep.add("ComfyUI nodes", REPAIRED, "re-fetched pinned ComfyUI / ComfyUI-GGUF and reinstalled requirements\n" + first[-1000:])
        return True
    rep.add("ComfyUI nodes", FAILED, f"missing after repair: {', '.join(missing)}\n" + out[-1500:],
            "Runtime → Disconnect and delete runtime, then Runtime → Run all. If it fails again, send the report.")
    return False


def make_test_clips(d: str, n=2, seconds=1.0, fps=24, w=320, h=180) -> list[str]:
    os.makedirs(d, exist_ok=True)
    out = []
    for i in range(n):
        p = os.path.join(d, f"clip{i}.mp4")
        color = ["0x3355aa", "0xaa5533"][i % 2]
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c={color}:s={w}x{h}:r={fps}:d={seconds}",
                        "-f", "lavfi", "-i", f"testsrc2=s={w // 4}x{h // 4}:r={fps}:d={seconds}",
                        "-filter_complex", "[0][1]overlay=x='t*80':y=40", "-c:v", "libx264", "-pix_fmt", "yuv420p", p],
                       check=True)
        out.append(p)
    return out


def probe_video(path: str) -> dict:
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
                                      "-of", "json", path], capture_output=True, text=True, check=True).stdout)
    return {"duration": float(info["format"]["duration"]), "streams": sorted({s["codec_type"] for s in info["streams"]})}


def check_assembly(rep: Report, remotion_dir: str, work: str, render_remotion, render_ffmpeg, repair_remotion) -> str:
    """Render a 2-second test edit with Remotion; repair it if needed; otherwise prove the ffmpeg fallback works."""
    clips = make_test_clips(os.path.join(work, "clips"), n=3)

    def try_remotion():
        try:
            out = render_remotion(clips, os.path.join(work, "remotion_test.mp4"))
            pv = probe_video(out)
            good = pv["streams"] == ["audio", "video"] and abs(pv["duration"] - 2.0) < 0.3
            return good, json.dumps(pv)
        except Exception as e:  # noqa: BLE001
            return False, f"{type(e).__name__}: {str(e)[-1500:]}"
    ok, info = try_remotion()
    if ok:
        rep.add("Remotion editor", OK, "2-second test edit rendered with audio")
        return "remotion"
    first = info
    try:
        repair_remotion()
        ok, info = try_remotion()
    except Exception as e:  # noqa: BLE001
        info = f"repair failed: {e}"
    if ok:
        rep.add("Remotion editor", REPAIRED, "reinstalled packages / browser\n" + first[-800:])
        return "remotion"
    try:
        out = render_ffmpeg(clips, os.path.join(work, "ffmpeg_test.mp4"))
        pv = probe_video(out)
        if pv["streams"] == ["audio", "video"] and abs(pv["duration"] - 2.0) < 0.3:
            rep.add("Remotion editor", FALLBACK, "Remotion cannot render here; the ffmpeg editor (cuts, crossfades, flashes, "
                    "shake-free, sound effects) will assemble the video instead\n" + info[-1000:])
            return "ffmpeg"
        raise RuntimeError(f"bad test output {pv}")
    except Exception as e:  # noqa: BLE001
        rep.add("Video assembly", FAILED, f"Remotion: {info[-800:]}\nffmpeg fallback: {e}",
                "Runtime → Disconnect and delete runtime, then Runtime → Run all. If it fails again, send the report.")
        return "none"


def write_crash(rep: Report, where: str, exc: BaseException, logs: list[str] | None = None, comfy_log: str = "") -> str:
    rep.add(where, FAILED, f"{type(exc).__name__}: {exc}\n" + traceback.format_exc()[-2500:],
            "Press Generate Video again: finished work is kept and the run resumes. If the same error repeats, send "
            "this report.")
    if logs:
        rep.extra["last progress lines"] = "\n".join(logs[-80:])
    if comfy_log:
        rep.extra["ComfyUI log tail"] = comfy_log
    return rep.save()
