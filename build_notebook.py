"""Builds AnimeFightStudio_v5.ipynb: one cell that sets everything up and shows the one-button UI.
All project files are embedded, so the notebook works without access to the GitHub repository."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = sorted(
    [os.path.join("afs", f) for f in os.listdir(os.path.join(HERE, "afs")) if f.endswith(".py")]
    + [os.path.join("comfy_nodes", f) for f in os.listdir(os.path.join(HERE, "comfy_nodes")) if f.endswith(".py")]
    + ["remotion/package.json", "remotion/package-lock.json", "remotion/remotion.config.ts", "remotion/tsconfig.json"]
    + [os.path.join("remotion/src", f) for f in os.listdir(os.path.join(HERE, "remotion/src"))]
)
EMBED = {f: open(os.path.join(HERE, f)).read() for f in FILES}

INTRO = """# 🎬 Anime Fight Studio — Wan 2.2 + ComfyUI + Remotion on a free Colab T4

**Steps:** `Runtime → Change runtime type → T4 GPU` → **Runtime → Run all** → (approve Google Drive access) →
use the interface that appears: upload character references, describe the fight, choose a length, press **Generate Video**.

Everything after that is automatic: storyboard → keyframes → Wan 2.2 animation per segment → quality checks and automatic
re-generation → RIFE interpolation → Real-ESRGAN upscaling → sound effects (plus optional voiced lines in "quotes" where the runtime supports Kokoro TTS) →
Remotion transitions and effects → verified MP4, saved to Google Drive.

**Self-repairing:** before any GPU work the notebook checks every component (GPU, Python packages, ComfyUI nodes,
models, text-encoder tokenizer, video editor), repairs what it can and switches to fallbacks where needed (low-VRAM
mode and lower resolution on out-of-memory, the ffmpeg editor if Remotion cannot run). A report is written to
`My Drive/AnimeFightStudio/diagnostics/latest_report.txt`; it names any action only you can take.

**Disconnected or reset?** Run all again and press Generate with the same inputs: finished segments are reused.

Free & open tools only: ComfyUI (GPL-3.0), Wan 2.2 TI2V-5B (Apache-2.0, GGUF by QuantStack), UMT5 GGUF (city96),
Qwen2.5-1.5B-Instruct (Apache-2.0), Florence-2 (MIT), CLIP (MIT), rembg isnet-anime (MIT), RIFE (MIT),
Real-ESRGAN (BSD-3), optional Kokoro-82M (Apache-2.0), Remotion (free for individuals and teams of up to 3)."""

CELL = '''#@title ▶ Set up and open Anime Fight Studio { display-mode: "form" }
#@markdown Keep projects, models and finished videos on Google Drive (recommended — survives runtime resets).
USE_GOOGLE_DRIVE = True  #@param {type:"boolean"}
import json, os, sys
if USE_GOOGLE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as e:
        print("Google Drive not mounted (" + str(e) + "): progress will only survive a browser disconnect.")
REPO = "/content/anime-fight-studio"
FILES = json.loads(__FILES__)
for rel, text in FILES.items():
    path = os.path.join(REPO, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)
# forget any studio code an earlier run loaded into this runtime, so the files written above are the ones used
for _m in [m for m in list(sys.modules) if m == "afs" or m.startswith("afs.")]:
    del sys.modules[_m]
if REPO in sys.path:
    sys.path.remove(REPO)
sys.path.insert(0, REPO)
from afs import app, setup as _afs_setup
import afs as _afs
assert _afs.__file__.startswith(REPO), _afs.__file__
assert _afs.__version__ == "__VERSION__", _afs.__version__
assert hasattr(_afs_setup, "install_tts"), "outdated setup module"
print(f"Anime Fight Studio {_afs.__version__} loaded from {os.path.dirname(_afs.__file__)} (TTS optional)")
demo, runner = app.launch(root="/content", repo_dir=REPO, share=True)
'''


def build(out=os.path.join(HERE, "AnimeFightStudio_v5.ipynb")):
    version = EMBED["afs/__init__.py"].split('__version__ = "')[1].split('"')[0]
    src = CELL.replace("__FILES__", repr(json.dumps(EMBED))).replace("__VERSION__", version)
    nb = {
        "nbformat": 4, "nbformat_minor": 0,
        "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": INTRO.splitlines(True)},
            {"cell_type": "code", "metadata": {"cellView": "form"}, "execution_count": None, "outputs": [],
             "source": src.splitlines(True)},
        ],
    }
    json.dump(nb, open(out, "w"), indent=1)
    return out


if __name__ == "__main__":
    print("wrote", build(), f"({len(EMBED)} embedded files)")
