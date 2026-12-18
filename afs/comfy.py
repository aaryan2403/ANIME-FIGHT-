"""ComfyUI graphs and HTTP client for Wan 2.2 TI2V-5B (GGUF) on a T4."""
from __future__ import annotations

import json
import os
import shutil
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass


@dataclass
class WanModels:
    unet: str = "Wan2.2-TI2V-5B-Q6_K.gguf"
    clip: str = "umt5-xxl-encoder-Q5_K_M.gguf"  # GGUF text encoder: ~half the RAM of the fp8 safetensors
    vae: str = "wan2.2_vae.safetensors"
    clip_device: str = "default"  # "cpu" is the automatic fallback if the encoder fails on GPU
    tiled_vae: bool = True        # tiled decode avoids VAE out-of-memory on 15 GB T4


def _clip_loader(m: WanModels) -> dict:
    if m.clip.endswith(".gguf"):
        return {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": m.clip, "type": "wan"}}
    return {"class_type": "CLIPLoader", "inputs": {"clip_name": m.clip, "type": "wan", "device": m.clip_device}}


def wan_graph(m: WanModels, prompt: str, negative: str, width: int, height: int, length: int, seed: int,
              steps: int, cfg: float, prefix: str, shift: float = 8.0, start_image: str | None = None,
              end_image: str | None = None, init_image: str | None = None, denoise: float = 1.0,
              sampler: str = "uni_pc", scheduler: str = "simple") -> dict:
    """Text/image(+end image)-to-video, or single-frame img2img harmonisation when init_image is set."""
    g = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": m.unet}},
        "2": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": shift}},
        "3": _clip_loader(m),
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": m.vae}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["3", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["3", 0]}},
    }
    if init_image:
        g["7"] = {"class_type": "LoadImage", "inputs": {"image": init_image}}
        g["13"] = {"class_type": "ImageScale", "inputs": {"image": ["7", 0], "upscale_method": "lanczos",
                                                           "width": width, "height": height, "crop": "center"}}
        g["8"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["13", 0], "vae": ["4", 0]}}
    else:
        g["8"] = {"class_type": "AFSWanStartEndLatent",
                  "inputs": {"vae": ["4", 0], "width": width, "height": height, "length": length}}
        if start_image:
            g["7"] = {"class_type": "LoadImage", "inputs": {"image": start_image}}
            g["8"]["inputs"]["start_image"] = ["7", 0]
        if end_image:
            g["12"] = {"class_type": "LoadImage", "inputs": {"image": end_image}}
            g["8"]["inputs"]["end_image"] = ["12", 0]
    g["9"] = {"class_type": "KSampler", "inputs": {
        "model": ["2", 0], "seed": int(seed) % (2 ** 63), "steps": int(steps), "cfg": float(cfg),
        "sampler_name": sampler, "scheduler": scheduler, "positive": ["5", 0], "negative": ["6", 0],
        "latent_image": ["8", 0], "denoise": float(denoise)}}
    if m.tiled_vae:
        g["10"] = {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["9", 0], "vae": ["4", 0], "tile_size": 512,
                                                               "overlap": 64, "temporal_size": 64, "temporal_overlap": 8}}
    else:
        g["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["4", 0]}}
    g["11"] = {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": prefix}}
    return g


def preflight_graph(m: WanModels, prefix="afs_preflight") -> dict:
    """Smallest graph that loads and exercises the UNet, text encoder and VAE (encode + decode)."""
    return wan_graph(m, "anime illustration, a lone fighter standing in a courtyard", "blurry", 128, 128, 5,
                     seed=1, steps=2, cfg=1.0, prefix=prefix)


class ComfyError(RuntimeError):
    pass


class ComfyClient:
    def __init__(self, url: str = "http://127.0.0.1:8188", comfy_dir: str = "/content/ComfyUI"):
        self.url = url.rstrip("/")
        self.comfy_dir = comfy_dir
        self.client_id = uuid.uuid4().hex

    def _req(self, path, data=None, timeout=60):
        req = urllib.request.Request(self.url + path, data=json.dumps(data).encode() if data is not None else None,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read()
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as e:
            raise ComfyError(f"{path}: HTTP {e.code}: {e.read().decode(errors='replace')[:3000]}") from e

    def alive(self) -> bool:
        try:
            self._req("/system_stats", timeout=5)
            return True
        except Exception:
            return False

    def wait_ready(self, timeout=900):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.alive():
                return True
            time.sleep(3)
        raise ComfyError("ComfyUI did not start (see comfyui.log)")

    def free(self):
        try:
            self._req("/free", {"unload_models": True, "free_memory": True})
        except Exception:
            pass

    def put_image(self, path: str) -> str:
        name = f"afs_{uuid.uuid4().hex[:8]}_{os.path.basename(path)}"
        shutil.copy(path, os.path.join(self.comfy_dir, "input", name))
        return name

    def run(self, graph: dict, timeout=5400, poll=3.0, log=print) -> list[str]:
        resp = self._req("/prompt", {"prompt": graph, "client_id": self.client_id})
        if resp.get("node_errors"):
            raise ComfyError(f"node errors: {json.dumps(resp['node_errors'])[:3000]}")
        pid = resp["prompt_id"]
        t0, last = time.time(), time.time()
        while True:
            hist = self._req(f"/history/{pid}")
            if pid in hist:
                st = hist[pid].get("status", {})
                if st.get("status_str") == "error":
                    msgs = [x for x in st.get("messages", []) if x and x[0] == "execution_error"]
                    raise ComfyError(f"execution error: {json.dumps(msgs)[:4000]}")
                files = []
                for out in hist[pid].get("outputs", {}).values():
                    for im in out.get("images", []):
                        files.append(os.path.join(self.comfy_dir, im.get("type", "output"), im.get("subfolder", ""),
                                                  im["filename"]))
                return sorted(files)
            if time.time() - t0 > timeout:
                raise ComfyError(f"timed out after {timeout}s")
            if time.time() - last > 60:
                log(f"   ... still generating ({int(time.time() - t0)}s)")
                last = time.time()
            time.sleep(poll)
