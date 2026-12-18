"""End-to-end pipeline test without a GPU.

Real: reference cut-outs (rembg), captions (Florence-2), storyboard (Qwen2.5-1.5B or fallback), CLIP QC and re-tries,
RIFE interpolation, Real-ESRGAN upscaling, SFX synthesis + sync, Kokoro TTS (if installed), Remotion assembly with
transitions, final-video verification, and resume after a simulated crash.
Mocked: Wan 2.2 sampling (tests/mock_comfy.py).
usage: python e2e_pipeline.py <work_dir> <comfy_url> <comfy_dir> <ref1> <ref2> [seconds] [use_llm 0/1]
"""
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from afs import setup  # noqa: E402
from afs.comfy import ComfyClient, WanModels  # noqa: E402
from afs.pipeline import Job  # noqa: E402

work, url, comfy_dir, ref1, ref2 = sys.argv[1:6]
seconds = int(sys.argv[6]) if len(sys.argv) > 6 else 15
use_llm = (sys.argv[7] == "1") if len(sys.argv) > 7 else True
W = os.environ.get("AFS_TEST_OUT", "1280x720").split("x")
S = os.environ.get("AFS_TEST_ASSETS", os.path.join(REPO, ".test_assets"))  # weights, HF cache, RIFE arch file

prof = setup.Profile(gpu="mock", vram_gb=0, out_w=int(W[0]), out_h=int(W[1]))
env = setup.Env(root=work, cache=work, persistent=False, comfy_dir=comfy_dir, comfy_url=url,
                remotion_dir=os.path.join(REPO, "remotion"), hf_cache=os.path.join(S, "hf"),
                outputs=os.path.join(work, "outputs"), projects=os.path.join(work, "projects"), profile=prof,
                models=WanModels(),
                weights={"esrgan": f"{S}/weights/realesr-animevideov3.pth", "rife": f"{S}/weights/rife47.pth",
                         "rife_arch": f"{S}/ComfyUI-Frame-Interpolation/vfi_models/rife/rife_arch.py"})
env.assembler = os.environ.get("AFS_TEST_ASSEMBLER", "remotion")
os.makedirs(env.outputs, exist_ok=True)
os.makedirs(env.projects, exist_ok=True)
desc = ('Kaito and Rena duel in a ruined temple courtyard at dusk. Kaito fights with fast open-palm strikes and '
        'evasive footwork, Rena with explosive kicks. Rena shouts "Is that all you have?" before the final mid-air clash.')
log = lambda m: print(m, flush=True)  # noqa: E731

# 1) crash after 2 shots, 2) resume
job = Job(env, [ref1, ref2], desc, seconds, log=log, client=ComfyClient(url, comfy_dir), use_llm=use_llm,
          restart_comfy=lambda lowvram=False: ComfyClient(url, comfy_dir))
job.prepare_characters()
job.make_storyboard()
for i in range(2):
    job.make_shot(i)
print("\n--- simulated runtime crash after 2 shots; new Job object with the same inputs ---\n", flush=True)
t0 = time.time()
job2 = Job(env, [ref1, ref2], desc, seconds, log=log, client=ComfyClient(url, comfy_dir), use_llm=use_llm,
          restart_comfy=lambda lowvram=False: ComfyClient(url, comfy_dir))
assert job2.id == job.id, "same inputs must map to the same project"
res = job2.run()
print("\nRESULT", json.dumps({k: v for k, v in res.items() if k != "sheet"}, indent=1))
st = json.load(open(job2.state_path))
print("storyboard source:", st["storyboard_source"], "| shots:", len(st["shots"]))
print("characters:", [(c["name"], c["caption"][:80]) for c in st["characters"]])
for sid, d in st["done"].items():
    print(sid, "ok" if d["ok"] else "WARN", d["qc"]["reason"], "attempts", d["qc"]["attempt"], "impacts", d["impacts"], d["post"])
print("E2E", "PASSED" if not res["problems"] else "FAILED: " + "; ".join(res["problems"]))
