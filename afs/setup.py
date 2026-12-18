"""Environment setup for Colab: GPU profile, persistent cache, pinned installs, verified models, ComfyUI + preflight."""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field, asdict

from .comfy import ComfyClient, ComfyError, WanModels, preflight_graph

COMFY_COMMIT = "a9d0f809a72b3987c2eb14592d2d8911493578fa"
GGUF_COMMIT = "6ea2651e7df66d7585f6ffee804b20e92fb38b8a"
VFI_COMMIT = "1dc610da0a3785753c8746eea1ffda77db1b2665"

# Every model: candidate sources (first that verifies wins) + a verifier.
MODELS = {
    "unet": {"file": "Wan2.2-TI2V-5B-Q6_K.gguf", "dir": "unet", "kind": "gguf_wan",
             "sources": [("QuantStack/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q6_K.gguf"),
                         ("unsloth/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q6_K.gguf")]},
    "clip": {"file": "umt5-xxl-encoder-Q5_K_M.gguf", "dir": "text_encoders", "kind": "gguf_t5",
             "sources": [("city96/umt5-xxl-encoder-gguf", "umt5-xxl-encoder-Q5_K_M.gguf")]},
    "vae": {"file": "wan2.2_vae.safetensors", "dir": "vae", "kind": "wan22_vae",
            "sources": [("Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/vae/wan2.2_vae.safetensors"),
                        ("QuantStack/Wan2.2-TI2V-5B-GGUF", "VAE/Wan2.2_VAE.safetensors")]},
    "esrgan": {"file": "realesr-animevideov3.pth", "dir": "upscale_models", "kind": "torch",
               "urls": ["https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth"]},
    "rife": {"file": "rife47.pth", "dir": "vfi", "kind": "torch",
             "urls": ["https://github.com/styler00dollar/VSGAN-tensorrt-docker/releases/download/models/rife47.pth",
                      "https://huggingface.co/marduk191/rife/resolve/main/rife47.pth",
                      "https://huggingface.co/MachineDelusions/RIFE/resolve/main/rife47.pth"]},
}
HF_AUX = ["Qwen/Qwen2.5-1.5B-Instruct", "florence-community/Florence-2-base", "openai/clip-vit-base-patch32"]


@dataclass
class Profile:
    gpu: str
    vram_gb: float
    width: int = 832
    height: int = 480
    frames: int = 73          # 3.04 s per segment at 24 fps
    steps: int = 20
    cfg: float = 5.0
    max_retries: int = 2
    keyframe_candidates: int = 2
    interpolate: bool = True  # RIFE x2 -> 48 fps output
    upscale: bool = True      # Real-ESRGAN animevideo v3 -> 1080p
    out_w: int = 1920
    out_h: int = 1080


@dataclass
class Env:
    root: str
    cache: str
    persistent: bool
    comfy_dir: str
    comfy_url: str
    remotion_dir: str
    hf_cache: str
    outputs: str
    projects: str
    profile: Profile
    models: WanModels = field(default_factory=WanModels)
    weights: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    assembler: str = "remotion"            # or "ffmpeg" when the startup check falls back
    features: dict = field(default_factory=dict)
    report_dir: str = ""


# ------------------------------------------------------------------ GPU
def detect_gpu() -> Profile:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
        name, mem = [x.strip() for x in out.split(",")]
        vram = float(mem) / 1024
    except Exception:
        raise RuntimeError("No NVIDIA GPU found. In Colab: Runtime → Change runtime type → T4 GPU → Save, then run again.")
    p = Profile(gpu=name, vram_gb=round(vram, 1))
    if vram < 11:
        p.width, p.height, p.steps, p.upscale = 640, 352, 16, True
    elif vram >= 22:  # L4/A100 class: more steps, native 1024x576
        p.width, p.height, p.steps = 1024, 576, 24
    return p


# ------------------------------------------------------------------ cache
def choose_cache(root="/content", need_gb=11.0, drive_root="/content/drive/MyDrive") -> tuple[str, bool, str]:
    if os.path.isdir(drive_root):
        d = os.path.join(drive_root, "AnimeFightStudio")
        os.makedirs(d, exist_ok=True)
        free = shutil.disk_usage(d).free / 2 ** 30
        have = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(os.path.join(d, "models")) for f in fs) / 2 ** 30 \
            if os.path.isdir(os.path.join(d, "models")) else 0.0
        if free + have >= need_gb:
            return d, True, f"Google Drive cache: {d} ({free:.1f} GB free)"
        return d, True, (f"Google Drive has only {free:.1f} GB free (models need ~{need_gb:.0f} GB): models stay on the "
                         f"Colab disk this session; projects and videos are still saved to Drive")
    d = os.path.join(root, "afs_cache")
    os.makedirs(d, exist_ok=True)
    return d, False, "No Google Drive mounted: progress survives a browser disconnect but NOT a runtime reset"


# ------------------------------------------------------------------ verification
def _gguf_arch(path: str) -> str | None:
    try:
        from gguf import GGUFReader
        r = GGUFReader(path)
        f = r.fields.get("general.architecture")
        return bytes(f.parts[f.data[0]]).decode() if f else None
    except Exception:
        return None


def _safetensors_keys(path: str) -> dict:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        if n > 100 * 2 ** 20:
            raise ValueError("bad safetensors header")
        return json.loads(fh.read(n))


def verify_model(kind: str, path: str, expected_size: int | None = None) -> tuple[bool, str]:
    if not os.path.exists(path):
        return False, "missing"
    size = os.path.getsize(path)
    if expected_size and size != expected_size:
        return False, f"size {size} != expected {expected_size} (truncated download)"
    try:
        if kind.startswith("gguf"):
            with open(path, "rb") as fh:
                if fh.read(4) != b"GGUF":
                    return False, "not a GGUF file"
            arch = _gguf_arch(path)
            if kind == "gguf_wan" and arch not in (None, "wan"):
                return False, f"GGUF architecture is '{arch}', expected 'wan'"
            if kind == "gguf_t5" and arch not in (None, "t5", "t5encoder", "umt5"):
                return False, f"text encoder GGUF architecture is '{arch}', expected a T5/UMT5 encoder"
        elif kind == "wan22_vae":
            hdr = _safetensors_keys(path)
            if "decoder.upsamples.0.upsamples.0.residual.2.weight" not in hdr:
                return False, "this is not the Wan 2.2 VAE (likely the Wan 2.1 VAE: 16-channel latents, incompatible with TI2V-5B)"
            conv = hdr.get("encoder.conv1.weight", {}).get("shape")
            if conv and conv[1] != 12:
                return False, f"VAE encoder input channels {conv[1]} != 12 (wrong VAE variant)"
        elif kind == "torch":
            if size < 100_000:
                return False, "file too small"
    except Exception as e:  # noqa: BLE001
        return False, f"unreadable: {e}"
    return True, "ok"


def _hf_size(repo, path):
    from huggingface_hub import HfApi
    return HfApi().get_paths_info(repo, [path])[0].size


def fetch_models(cache: str, local_models: str, log=print) -> dict:
    """Download (or reuse) every model into the persistent cache, verify, then copy to fast local disk."""
    from huggingface_hub import hf_hub_download
    store = os.path.join(cache, "models")
    os.makedirs(store, exist_ok=True)
    paths = {}
    for key, spec in MODELS.items():
        dst_cache = os.path.join(store, spec["file"])
        ok = False
        for src in spec.get("sources", []):
            try:
                expected = _hf_size(*src)
            except Exception as e:  # noqa: BLE001
                log(f"   {key}: cannot query {src[0]} ({e}); trying next source")
                continue
            good, why = verify_model(spec["kind"], dst_cache, expected)
            if not good:
                if os.path.exists(dst_cache):
                    log(f"   {key}: cached copy rejected ({why}); re-downloading")
                    os.remove(dst_cache)
                log(f"↓ {key}: {src[0]}/{src[1]} ({expected / 2 ** 30:.2f} GB)")
                f = hf_hub_download(src[0], src[1], cache_dir=os.path.join(cache, "hf_dl"))
                shutil.copy(f, dst_cache + ".part")
                os.replace(dst_cache + ".part", dst_cache)
                shutil.rmtree(os.path.join(cache, "hf_dl"), ignore_errors=True)
                good, why = verify_model(spec["kind"], dst_cache, expected)
            if good:
                ok = True
                break
            log(f"   {key}: {src[0]} failed verification ({why}); trying next source")
        for url in spec.get("urls", []):
            if ok:
                break
            good, _ = verify_model(spec["kind"], dst_cache)
            if not good:
                log(f"↓ {key}: {url}")
                try:
                    urllib.request.urlretrieve(url, dst_cache + ".part")
                    os.replace(dst_cache + ".part", dst_cache)
                except Exception as e:  # noqa: BLE001
                    log(f"   {key}: download failed ({e})")
                    continue
            ok = verify_model(spec["kind"], dst_cache)[0]
        if not ok:
            raise RuntimeError(f"Could not obtain a verified copy of {spec['file']}")
        # local working copy (Drive FUSE is slow for repeated model loads)
        local_dir = os.path.join(local_models, spec["dir"])
        os.makedirs(local_dir, exist_ok=True)
        local = os.path.join(local_dir, spec["file"])
        if not (os.path.exists(local) and os.path.getsize(local) == os.path.getsize(dst_cache)):
            if os.path.realpath(dst_cache) != os.path.realpath(local):
                shutil.copy(dst_cache, local + ".part")
                os.replace(local + ".part", local)
        paths[key] = local
        log(f"✔ {spec['file']} verified")
    return paths


def prefetch_hf(cache: str, log=print):
    from huggingface_hub import snapshot_download
    for repo in HF_AUX:
        snapshot_download(repo, cache_dir=os.path.join(cache, "hf"),
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.py", "merges.txt", "vocab*"])
        log(f"✔ {repo}")


# ------------------------------------------------------------------ installs
def sh(cmd, log=print, cwd=None):
    log(f"$ {cmd[:150]}")
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"command failed ({r.returncode}): {cmd}\n{(r.stdout + r.stderr)[-3000:]}")
    return r.stdout


def _git_pinned(url, dest, commit, log):
    if not os.path.exists(os.path.join(dest, ".git")):
        sh(f"git clone -q --filter=blob:none {url} {dest}", log)
    sh(f"git -C {dest} fetch -q origin {commit} && git -C {dest} checkout -q {commit}", log)


# sentencepiece 0.2.3 ships protobuf gencode 7.36.1 and refuses to load under an older protobuf runtime (Colab has 6.x,
# which its own Google packages need). 0.2.2 has wheels for CPython 3.9-3.14 and no gencode/runtime check, so it works
# with protobuf 3.20-7.x. Transformers accepts sentencepiece>=0.1.91 and does not constrain protobuf.
PINS = {"sentencepiece": "sentencepiece==0.2.2", "protobuf": "protobuf>=3.20"}
INSTALL_VERSION = "v5"  # bump to force a re-install in a runtime that an older notebook already set up


def core_requirements(comfy: str, gguf_dir: str) -> list[str]:
    """Everything the pipeline needs, minus PyTorch (Colab's CUDA build is kept) and minus optional TTS."""
    skip = {"torch", "torchvision", "torchaudio"}
    reqs = []
    for f in (os.path.join(comfy, "requirements.txt"), os.path.join(gguf_dir, "requirements.txt")):
        for line in open(f):
            line = line.split("#")[0].strip()
            name = line.replace(">", "=").replace("<", "=").replace("~", "=").replace("[", "=").split("=")[0].strip()
            if line and name not in skip:
                reqs.append(PINS.get(name.lower(), line))
    reqs += ["huggingface_hub", "rembg[gpu]", "onnxruntime-gpu", "gradio>=5", "soundfile", "packaging"]
    # TTS is never mandatory: whatever the sources say, keep it out of the required install
    return [r for r in reqs if not any(t in r.lower() for t in ("kokoro", "misaki", "en_core_web", "espeak"))]


# Colab's CUDA PyTorch and the NumPy its compiled packages were built against must never be replaced by a dependency.
PROTECTED = ("torch", "torchvision", "torchaudio", "numpy")


def _installed_version(dist: str) -> str | None:
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception:  # noqa: BLE001
        return None


def constraints_file(root: str, protect=PROTECTED) -> str:
    path = os.path.join(root, "afs_constraints.txt")
    lines = [f"{d}=={v}" for d in protect if (v := _installed_version(d))]
    open(path, "w").write("\n".join(lines) + "\n")
    return path


def pip_install(specs: list[str], root: str = "/content", log=print, force=False) -> bool:
    """Install a few packages without disturbing the protected ones. Never raises; returns success."""
    if not specs:
        return True
    quoted = " ".join("'" + s.replace("'", "") + "'" for s in specs)
    flags = "--force-reinstall --no-deps " if force else ""
    for protect in (PROTECTED, PROTECTED[:3]):
        try:
            sh(f"{sys.executable} -m pip install -q {flags}-c {constraints_file(root, protect)} {quoted}", log)
            if force:  # --no-deps above: now fill in anything missing, still constrained
                sh(f"{sys.executable} -m pip install -q -c {constraints_file(root, protect)} {quoted}", log)
            return True
        except RuntimeError as e:
            log(f"   pip could not install {quoted} with {', '.join(protect)} kept ({str(e)[-300:]})")
    return False


def pip_install_file(req_file: str, root: str, log=print):
    """Whole requirement set, protected versions kept. Fallbacks: relax NumPy only, then one package at a time
    (a package that still fails is reported by the doctor's import check instead of stopping setup here)."""
    for protect in (PROTECTED, PROTECTED[:3]):
        try:
            sh(f"{sys.executable} -m pip install -q -c {constraints_file(root, protect)} -r {req_file}", log)
            return
        except RuntimeError as e:
            log(f"   installing the full requirement set with {', '.join(protect)} kept failed: {str(e)[-500:]}")
    log("   falling back to installing requirements one at a time")
    for line in open(req_file).read().splitlines():
        if line.strip():
            pip_install([line.strip()], root, log)


def reinstall_comfy(root: str, repo_dir: str, log=print):
    """Repair for missing ComfyUI nodes: re-fetch the pinned repos, relink our node, reinstall requirements."""
    comfy = os.path.join(root, "ComfyUI")
    gg = os.path.join(comfy, "custom_nodes", "ComfyUI-GGUF")
    for url, dest, commit in (("https://github.com/comfyanonymous/ComfyUI", comfy, COMFY_COMMIT),
                              ("https://github.com/city96/ComfyUI-GGUF", gg, GGUF_COMMIT)):
        try:
            _git_pinned(url, dest, commit, log)
            sh(f"git -C {dest} checkout -q -- . && git -C {dest} clean -qfd -e models -e input -e output -e user "
               f"-e custom_nodes", log)
        except RuntimeError as e:
            log(f"   re-fetch of {url} failed ({str(e)[-300:]}); cloning fresh")
            shutil.rmtree(dest, ignore_errors=True)
            _git_pinned(url, dest, commit, log)
    node_dst = os.path.join(comfy, "custom_nodes", "AnimeFightStudio")
    if os.path.islink(node_dst) or not os.path.exists(node_dst):
        if os.path.islink(node_dst):
            os.remove(node_dst)
        os.symlink(os.path.join(repo_dir, "comfy_nodes"), node_dst)
    req_file = os.path.join(root, f"afs_requirements_{INSTALL_VERSION}.txt")
    open(req_file, "w").write("\n".join(core_requirements(comfy, gg)))
    pip_install_file(req_file, root, log)


# Out-of-memory fallback ladder: each step trades resolution / segment length for memory.
LADDER = [(832, 480, 73), (704, 400, 73), (640, 352, 57), (512, 288, 49)]


def degrade(profile: Profile) -> bool:
    """Move the profile one rung down the ladder. False when already at the bottom."""
    cur = (profile.width, profile.height, profile.frames)
    smaller = [r for r in LADDER if r[0] * r[1] * r[2] < cur[0] * cur[1] * cur[2]]
    if not smaller:
        return False
    profile.width, profile.height, profile.frames = smaller[0]
    profile.keyframe_candidates = 1
    return True


def is_oom(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in ("out of memory", "outofmemory", "cuda error: out of memory", "allocation on device",
                                "cublas_status_alloc_failed", "cudnn_status_alloc_failed"))


def install(root: str, repo_dir: str, log=print):
    comfy = os.path.join(root, "ComfyUI")
    marker = os.path.join(root, f".afs_installed_{INSTALL_VERSION}_" + COMFY_COMMIT[:8])
    if os.path.exists(marker):
        log("✔ dependencies already installed in this runtime")
        return comfy
    _git_pinned("https://github.com/comfyanonymous/ComfyUI", comfy, COMFY_COMMIT, log)
    gg = os.path.join(comfy, "custom_nodes", "ComfyUI-GGUF")
    _git_pinned("https://github.com/city96/ComfyUI-GGUF", gg, GGUF_COMMIT, log)
    vfi = os.path.join(root, "ComfyUI-Frame-Interpolation")
    _git_pinned("https://github.com/Fannovel16/ComfyUI-Frame-Interpolation", vfi, VFI_COMMIT, log)
    node_dst = os.path.join(comfy, "custom_nodes", "AnimeFightStudio")
    if not os.path.exists(node_dst):
        os.symlink(os.path.join(repo_dir, "comfy_nodes"), node_dst)
    reqs = core_requirements(comfy, gg)
    req_file = os.path.join(root, f"afs_requirements_{INSTALL_VERSION}.txt")  # versioned: an old file is never reused
    open(req_file, "w").write("\n".join(reqs))
    pip_install_file(req_file, root, log)
    install_tts(root, log)  # optional: never stops setup
    _install_node(log)
    for p in ["libnss3", "libdbus-1-3", "libatk1.0-0", "libatk-bridge2.0-0", "libgbm1", "libxkbcommon0", "libxrandr2",
              "libxfixes3", "libxcomposite1", "libxdamage1", "libpango-1.0-0", "libcairo2", "libcups2", "libasound2",
              "libasound2t64"]:
        subprocess.run(f"apt-get install -y -qq {p} > /dev/null 2>&1", shell=True)
    rem = os.path.join(repo_dir, "remotion")
    try:
        repair_remotion(rem, log)
    except Exception as e:  # noqa: BLE001
        log(f"   Remotion setup incomplete ({str(e)[-300:]}); the startup check will repair it or use the ffmpeg editor")
    open(marker, "w").write(time.ctime())
    return comfy


TTS_PACKAGES = ["kokoro>=0.9", "misaki[en]",
                # Kokoro's phonemiser loads this spaCy model on first use; installing it up front avoids a runtime download
                "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/"
                "en_core_web_sm-3.8.0-py3-none-any.whl"]


def tts_supported(log=print) -> tuple[bool, str]:
    """Is there a Kokoro release for this Python? Reads Requires-Python from PyPI (falls back to the known <3.13)."""
    py = ".".join(map(str, sys.version_info[:3]))
    spec = "<3.13,>=3.10"
    try:
        info = json.load(urllib.request.urlopen("https://pypi.org/pypi/kokoro/json", timeout=20))["info"]
        spec = info.get("requires_python") or spec
    except Exception as e:  # noqa: BLE001
        log(f"   (could not reach PyPI to check Kokoro's Python support: {e}; assuming {spec})")
    try:
        from packaging.specifiers import SpecifierSet
        ok = SpecifierSet(spec).contains(py)
    except Exception:  # noqa: BLE001
        ok = sys.version_info[:2] < (3, 13)
    return ok, f"Kokoro needs Python {spec}; this runtime has {py}"


def install_tts(root: str, log=print) -> bool:
    """Optional dialogue voice (Kokoro-82M). Skipped, with a note, when this Python has no Kokoro release or the
    install fails; the rest of the pipeline (animation, combat SFX, assembly) does not depend on it."""
    marker = os.path.join(root, ".afs_tts")
    if os.path.exists(marker):
        return open(marker).read().startswith("ok")
    ok, why = tts_supported(log)
    if not ok:
        log(f"ℹ optional dialogue voice skipped: {why}. Videos are made normally, with sound effects; "
            "quoted lines are not voiced.")
        open(marker, "w").write("skipped: " + why)
        return False
    try:
        if not pip_install(TTS_PACKAGES, root, log):
            raise RuntimeError("pip could not install the TTS packages without replacing protected packages")
        subprocess.run("apt-get install -y -qq espeak-ng > /dev/null 2>&1", shell=True)  # Kokoro fallback phonemiser
        open(marker, "w").write("ok")
        log("✔ optional dialogue voice (Kokoro-82M) installed")
        return True
    except Exception as e:  # noqa: BLE001
        log(f"ℹ optional dialogue voice skipped: install failed ({str(e)[-300:]}). Videos are made normally.")
        open(marker, "w").write(f"skipped: {e}")
        return False


def repair_remotion(rem: str, log=print, clean=False):
    if clean:
        shutil.rmtree(os.path.join(rem, "node_modules"), ignore_errors=True)
    _install_node(log)
    sh("npm install --no-audit --no-fund --loglevel=error", log, cwd=rem)
    if not os.environ.get("REMOTION_BROWSER_EXECUTABLE"):
        sh("npx remotion browser ensure", log, cwd=rem)


def _install_node(log):
    def ok():
        try:
            v = subprocess.run(["node", "-v"], capture_output=True, text=True).stdout.strip().lstrip("v").split(".")
            a, b = int(v[0]), int(v[1])
            return (a == 20 and b >= 19) or (a == 22 and b >= 13) or a >= 24
        except Exception:
            return False
    if ok():
        return
    idx = json.load(urllib.request.urlopen("https://nodejs.org/dist/index.json"))
    ver = next(r["version"] for r in idx if r["version"].startswith("v22."))
    sh(f"mkdir -p /opt/node && curl -fsSL https://nodejs.org/dist/{ver}/node-{ver}-linux-x64.tar.xz | "
       f"tar -xJ -C /opt/node --strip-components=1", log)
    os.environ["PATH"] = "/opt/node/bin:" + os.environ["PATH"]


# ------------------------------------------------------------------ dependency compatibility check
_DEP_CHECK = r"""
import importlib, json, sys, types
comfy_dir, gguf_dir, clip_path = sys.argv[1:4]
out = {}
import google.protobuf, sentencepiece, transformers, gguf, torch
out["versions"] = {"python": sys.version.split()[0], "protobuf": google.protobuf.__version__,
                   "sentencepiece": sentencepiece.__version__, "transformers": transformers.__version__,
                   "gguf": getattr(gguf, "__version__", "?"), "torch": torch.__version__}
from sentencepiece import sentencepiece_model_pb2  # raises VersionError when gencode > protobuf runtime
sys.path.insert(0, comfy_dir)
from comfy.cli_args import args as comfy_args
comfy_args.cpu = not torch.cuda.is_available()  # the check itself needs no GPU
pkg = types.ModuleType("afs_gguf"); pkg.__path__ = [gguf_dir]; sys.modules["afs_gguf"] = pkg
loader = importlib.import_module("afs_gguf.loader")
reader = gguf.GGUFReader(clip_path)
shape = tuple(int(x) for x in reversed(reader.get_tensor([t.name for t in reader.tensors].index("token_embd.weight")).shape))
del reader
proto = loader.gguf_tokenizer_loader(clip_path, shape)  # the exact code CLIPLoaderGGUF runs for UMT5
from comfy.text_encoders.spiece_tokenizer import SPieceTokenizer
tok = SPieceTokenizer(proto, add_eos=True)
ids = tok("full-body anime fighter, side view, dynamic kick")["input_ids"]
assert len(ids) > 5 and all(isinstance(i, int) for i in ids), ids
out["tokenizer"] = {"vocab": tok.tokenizer.get_piece_size(), "sample_ids": ids[:8]}
print("AFS_DEPCHECK " + json.dumps(out))
"""


def _dep_check_once(comfy_dir: str, clip_path: str) -> tuple[bool, str]:
    gguf_dir = os.path.join(comfy_dir, "custom_nodes", "ComfyUI-GGUF")
    r = subprocess.run([sys.executable, "-c", _DEP_CHECK, comfy_dir, gguf_dir, clip_path], capture_output=True,
                       text=True, timeout=900)  # a fresh interpreter: sees exactly what ComfyUI will see
    line = next((x for x in r.stdout.splitlines() if x.startswith("AFS_DEPCHECK ")), None)
    if r.returncode == 0 and line:
        return True, line[len("AFS_DEPCHECK "):]
    return False, (r.stdout + r.stderr)[-2500:]


def check_dependencies(comfy_dir: str, clip_path: str, log=print) -> dict:
    """Before any GPU work: protobuf/sentencepiece/transformers/gguf must load the real UMT5 GGUF tokenizer the way
    CLIPLoaderGGUF does. Repairs the known incompatibilities automatically, then re-checks."""
    ok, info = _dep_check_once(comfy_dir, clip_path)
    if not ok:
        log("⚠ dependency check failed; repairing protobuf/sentencepiece:\n" + info[-800:])
        pip_install([PINS["sentencepiece"]], os.path.dirname(comfy_dir), log, force=True)
        ok, info = _dep_check_once(comfy_dir, clip_path)
        import re
        m = re.search(r"gencode (\d+)\.(\d+)\.(\d+)", info) if not ok else None
        if m:  # last resort, only for the same protobuf mismatch: raise protobuf to the gencode version it asks for
            pip_install([f"protobuf>={m.group(1)}.{m.group(2)}.{m.group(3)}"], os.path.dirname(comfy_dir), log)
            ok, info = _dep_check_once(comfy_dir, clip_path)
    if not ok:
        raise RuntimeError("Dependency check failed after automatic repair (text-encoder tokenizer cannot load):\n"
                           + info[-1500:])
    data = json.loads(info)
    v = data["versions"]
    log(f"✔ dependency check: Python {v['python']}, torch {v['torch']}, transformers {v['transformers']}, "
        f"protobuf {v['protobuf']}, sentencepiece {v['sentencepiece']}, gguf {v['gguf']}; UMT5 tokenizer from GGUF "
        f"loads ({data['tokenizer']['vocab']} pieces)")
    return data


# ------------------------------------------------------------------ ComfyUI process
_PROC = {}


def start_comfy(env: Env, extra_args: str = "", log=print) -> ComfyClient:
    client = ComfyClient(env.comfy_url, env.comfy_dir)
    if client.alive():
        if "p" in _PROC:
            return client
        # started by an earlier run of the notebook (possibly before a dependency repair): replace it
        port = env.comfy_url.rsplit(":", 1)[1]
        subprocess.run(f"pkill -f 'main.py --listen 127.0.0.1 --port {port}'", shell=True)
        time.sleep(3)
    port = env.comfy_url.rsplit(":", 1)[1]
    extra_args = f"{extra_args} {os.environ.get('AFS_COMFY_EXTRA', '')}".strip()  # tests: --cpu
    args = f"--listen 127.0.0.1 --port {port} --preview-method none --fp32-vae {extra_args}".strip()
    logf = open(os.path.join(env.root, "comfyui.log"), "a")
    _PROC["p"] = subprocess.Popen([sys.executable, "main.py", *args.split()], cwd=env.comfy_dir, stdout=logf,
                                  stderr=subprocess.STDOUT)
    log(f"starting ComfyUI ({args})")
    client.wait_ready(900)
    return client


def stop_comfy():
    p = _PROC.pop("p", None)
    if p:
        p.terminate()
        try:
            p.wait(30)
        except Exception:
            p.kill()


def comfy_log_tail(env: Env, n=40) -> str:
    try:
        return "".join(open(os.path.join(env.root, "comfyui.log")).readlines()[-n:])
    except Exception:
        return ""


def preflight(env: Env, log=print) -> ComfyClient:
    """Load UNet + text encoder + VAE and run a tiny generation. Auto-repair on failure."""
    attempts = [("", "default"), ("--lowvram", "low-VRAM mode"), ("--novram", "CPU-offload mode")]
    last_err = None
    for extra, label in attempts:
        client = start_comfy(env, extra, log)
        try:
            t0 = time.time()
            files = client.run(preflight_graph(env.models), timeout=1800, log=log)
            from .qc import still_qc
            good, why = still_qc(files[0])
            if not good:
                raise ComfyError(f"preflight produced a {why} frame")
            log(f"✔ preflight passed in {label} ({time.time() - t0:.0f}s): UNet, text encoder and VAE all working")
            if extra:
                env.notes.append(f"ComfyUI is running in {label} because the default mode failed: {last_err}")
            return client
        except Exception as e:  # noqa: BLE001
            last_err = str(e)[:600]
            log(f"✖ preflight failed in {label}: {last_err}\n{comfy_log_tail(env, 15)}")
            stop_comfy()
            time.sleep(3)
    raise RuntimeError(f"ComfyUI preflight failed in every mode. Last error: {last_err}")


def build_env(root: str = "/content", repo_dir: str | None = None, log=print, skip_install=False, report=None) -> Env:
    """Set up everything, checking and repairing each component before any GPU work. Raises only when something that
    cannot be repaired automatically blocks generation; the report then says exactly what to do."""
    from . import doctor
    repo_dir = repo_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache, persistent, note = choose_cache(root)
    log(note)
    rep = report or doctor.Report(os.path.join(cache, "diagnostics"), log)
    allow_cpu = os.environ.get("AFS_ALLOW_CPU") == "1"  # tests only
    if not doctor.check_gpu(rep, allow_cpu=allow_cpu):
        raise RuntimeError(rep.failed[-1]["action"])
    try:
        prof = detect_gpu()
    except RuntimeError:
        if not allow_cpu:
            raise
        prof = Profile(gpu="cpu-test", vram_gb=0)
    log(f"GPU: {prof.gpu} ({prof.vram_gb} GB) → {prof.width}x{prof.height}, {prof.frames} frames/segment, {prof.steps} steps")
    comfy = os.path.join(root, "ComfyUI") if skip_install else install(root, repo_dir, log)
    env = Env(root=root, cache=cache, persistent=persistent, comfy_dir=comfy, comfy_url="http://127.0.0.1:8188",
              remotion_dir=os.path.join(repo_dir, "remotion"), hf_cache=os.path.join(cache, "hf"),
              outputs=os.path.join(cache, "outputs"), projects=os.path.join(cache, "projects"), profile=prof,
              report_dir=rep.out_dir)
    env.notes.append(note)
    os.makedirs(env.outputs, exist_ok=True)
    os.makedirs(env.projects, exist_ok=True)
    os.environ["HF_HOME"] = os.path.join(cache, "hf_home")

    env.features.update(doctor.check_packages(rep, lambda specs, force=False: pip_install(specs, root, log, force)))
    doctor.check_tools(rep, lambda: _install_node(log))
    doctor.check_disk(rep, root, cache)
    doctor.check_comfy_nodes(rep, comfy, lambda: reinstall_comfy(root, repo_dir, log))
    if rep.failed:
        raise RuntimeError(rep.failed[-1]["action"] or rep.failed[-1]["detail"][:300])
    try:
        paths = fetch_models(cache, os.path.join(comfy, "models"), log)
        rep.add("Models", doctor.OK, "UNet, text encoder, VAE, Real-ESRGAN and RIFE present and verified (size + content)")
    except Exception as e:  # noqa: BLE001
        rep.add("Models", doctor.FAILED, str(e), "Check that Google Drive has ~11 GB free, then Runtime → Run all. "
                "Already-downloaded models are kept and reused.")
        raise
    env.weights = {"esrgan": paths["esrgan"], "rife": paths["rife"],
                   "rife_arch": os.path.join(root, "ComfyUI-Frame-Interpolation", "vfi_models", "rife", "rife_arch.py")}
    prefetch_hf(cache, log)
    try:
        d = check_dependencies(comfy, os.path.join(comfy, "models", "text_encoders", env.models.clip), log)
        rep.add("Text-encoder tokenizer", doctor.OK, json.dumps(d["versions"]))
    except Exception as e:  # noqa: BLE001
        rep.add("Text-encoder tokenizer", doctor.FAILED, str(e)[-2000:], "Send this report.")
        raise
    env.assembler = doctor.check_assembly(
        rep, env.remotion_dir, os.path.join(root, "afs_selftest"),
        lambda clips, out: _test_render(env, clips, out, "remotion"),
        lambda clips, out: _test_render(env, clips, out, "ffmpeg"),
        lambda: repair_remotion(env.remotion_dir, log, clean=True))
    if env.assembler == "none":
        raise RuntimeError(rep.failed[-1]["action"])
    if env.assembler == "ffmpeg":
        env.notes.append("Final assembly uses the ffmpeg editor (Remotion is unavailable on this runtime).")
    rep.extra["environment"] = env_to_json(env)
    rep.save()
    return env


def _test_render(env: Env, clips: list[str], out: str, which: str) -> str:
    from . import assemble
    pub = os.path.join(env.remotion_dir, "public")
    wav = os.path.join(os.path.dirname(out), "hit.wav")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=f=180:d=0.3", "-ar", "48000", wav], check=True)
    props = assemble.test_props(clips, pub, wav)
    if which == "remotion":
        return assemble.render_remotion(env.remotion_dir, props, out, timeout=900)
    return assemble.render_ffmpeg(pub, props, out, timeout=600)


def env_to_json(env: Env) -> str:
    d = asdict(env)
    return json.dumps(d, indent=1)
