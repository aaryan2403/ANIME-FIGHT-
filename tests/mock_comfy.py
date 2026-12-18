"""Mock ComfyUI server for pipeline tests on machines without a GPU.

It accepts the real API graphs built by afs.comfy.wan_graph and answers with synthetic frames:
  * img2img (VAEEncode)      -> the input image, lightly colour-graded
  * text-to-image, 1 frame   -> a painted gradient plate
  * image(+end)-to-video     -> the start image with camera drift and periodic 'impact' jolts, cross-fading to the
                                end image when one is pinned
It is a stand-in for Wan sampling ONLY; it does not produce anime animation.
usage: python mock_comfy.py <port> <comfy_dir> [fail_first_n_video_calls]
env MOCK_OOM_ABOVE=<pixels*frames>: video requests larger than this fail like a CUDA out-of-memory error
env MOCK_ERROR_ONCE=1: the first video request fails with a generic execution error
"""
import json
import os
import sys
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image, ImageEnhance

port, comfy = int(sys.argv[1]), sys.argv[2]
fail_first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
os.makedirs(os.path.join(comfy, "input"), exist_ok=True)
os.makedirs(os.path.join(comfy, "output"), exist_ok=True)
hist, counter = {}, {"video": 0, "all": 0, "errors": 0}
OOM_ABOVE = int(os.environ.get("MOCK_OOM_ABOVE", "0"))
ERROR_ONCE = os.environ.get("MOCK_ERROR_ONCE") == "1"


def injected_error(g):
    n8 = g.get("8", {})
    if n8.get("class_type") != "AFSWanStartEndLatent":
        return None
    if "start_image" not in n8.get("inputs", {}) and os.environ.get("MOCK_FAULTS_T2V") != "1":
        return None
    w, h, L = n8["inputs"]["width"], n8["inputs"]["height"], n8["inputs"]["length"]
    if ERROR_ONCE and not counter.get("error_done"):
        counter["error_done"] = 1
        return ("RuntimeError", "simulated sampler failure")
    if OOM_ABOVE and w * h * L > OOM_ABOVE:
        counter["errors"] += 1
        return ("torch.OutOfMemoryError", f"CUDA out of memory. Tried to allocate 2.31 GiB (request {w}x{h}x{L})")
    return None


def fit(im, w, h):
    s = max(w / im.width, h / im.height)
    im = im.resize((round(im.width * s), round(im.height * s)))
    l, t = (im.width - w) // 2, (im.height - h) // 2
    return im.crop((l, t, l + w, t + h))


def render(g):
    counter["all"] += 1
    out_dir = os.path.join(comfy, "output", os.path.dirname(g["11"]["inputs"]["filename_prefix"]))
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.basename(g["11"]["inputs"]["filename_prefix"])
    n8 = g["8"]
    frames = []
    if n8["class_type"] == "VAEEncode":
        w, h = g["13"]["inputs"]["width"], g["13"]["inputs"]["height"]
        im = fit(Image.open(os.path.join(comfy, "input", g["7"]["inputs"]["image"])).convert("RGB"), w, h)
        frames = [ImageEnhance.Color(im).enhance(1.15)]
    else:
        w, h, L = n8["inputs"]["width"], n8["inputs"]["height"], n8["inputs"]["length"]
        if "start_image" not in n8["inputs"]:
            y = np.linspace(0, 1, h)[:, None, None]
            sky = np.array([240, 160, 110]) * (1 - y) + np.array([70, 60, 100]) * y
            frames = [Image.fromarray((sky * np.ones((1, w, 1))).astype(np.uint8))] * L
        else:
            counter["video"] += 1
            start = fit(Image.open(os.path.join(comfy, "input", g["7"]["inputs"]["image"])).convert("RGB"), w + 80, h + 50)
            end = None
            if "end_image" in n8["inputs"]:
                end = fit(Image.open(os.path.join(comfy, "input", g["12"]["inputs"]["image"])).convert("RGB"), w + 80, h + 50)
            frozen = counter["video"] <= fail_first
            for i in range(L):
                t = i / max(1, L - 1)
                jolt = 0 if frozen else (14 if i % 24 in (10, 11) else 0)
                dx = 0 if frozen else int(40 + 35 * np.sin(t * 3.1) + jolt)
                dy = 0 if frozen else int(25 + 10 * np.cos(t * 5) + jolt * 0.5)
                fr = start.crop((dx, dy, dx + w, dy + h))
                if end is not None and t > 0.6:
                    fr = Image.blend(fr, end.crop((40, 25, 40 + w, 25 + h)), min(1.0, (t - 0.6) / 0.4))
                frames.append(fr)
    files = []
    for i, fr in enumerate(frames):
        fn = f"{base}_{i:05d}_.png"
        fr.save(os.path.join(out_dir, fn))
        files.append({"filename": fn, "subfolder": os.path.dirname(g["11"]["inputs"]["filename_prefix"]), "type": "output"})
    return files


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, o):
        b = json.dumps(o).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/system_stats":
            return self._send({"mock": True})
        pid = self.path.split("/")[-1]
        self._send({pid: hist[pid]} if pid in hist else {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        if self.path == "/free":
            return self._send({})
        pid = uuid.uuid4().hex
        err = injected_error(body["prompt"])
        if err:
            hist[pid] = {"status": {"status_str": "error", "messages": [["execution_error", {
                "node_id": "9", "node_type": "KSampler", "exception_type": err[0], "exception_message": err[1]}]]},
                "outputs": {}}
        else:
            hist[pid] = {"status": {"status_str": "success"}, "outputs": {"11": {"images": render(body["prompt"])}}}
        self._send({"prompt_id": pid, "node_errors": {}})


ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
