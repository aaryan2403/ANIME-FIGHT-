"""Serve the real Gradio UI + real pipeline locally, with only Wan sampling mocked (tests/mock_comfy.py).
usage: python ui_harness.py <work_dir> <mock_comfy_url> <mock_comfy_dir> <port> [setup_delay_s]"""
import os
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from afs import setup  # noqa: E402
from afs.comfy import ComfyClient, WanModels  # noqa: E402
from afs.pipeline import Job  # noqa: E402
from afs.ui import CSS, Runner, build_app  # noqa: E402

work, url, comfy_dir, port = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
delay = float(sys.argv[5]) if len(sys.argv) > 5 else 20
S = os.environ.get("AFS_TEST_ASSETS", os.path.join(REPO, ".test_assets"))  # weights, HF cache, RIFE arch file
STATE = {"status": "⏳ Setting up (test harness)…", "env": None, "ready": threading.Event()}


def fake_setup():
    time.sleep(delay)  # lets the test press Generate before setup is finished
    prof = setup.Profile(gpu="mock", vram_gb=0, out_w=1280, out_h=720)
    STATE["env"] = setup.Env(root=work, cache=work, persistent=False, comfy_dir=comfy_dir, comfy_url=url,
                             remotion_dir=os.path.join(REPO, "remotion"), hf_cache=os.path.join(S, "hf"),
                             outputs=os.path.join(work, "outputs"), projects=os.path.join(work, "projects"), profile=prof,
                             models=WanModels(),
                             weights={"esrgan": f"{S}/weights/realesr-animevideov3.pth", "rife": f"{S}/weights/rife47.pth",
                                      "rife_arch": f"{S}/ComfyUI-Frame-Interpolation/vfi_models/rife/rife_arch.py"})
    os.makedirs(STATE["env"].outputs, exist_ok=True)
    os.makedirs(STATE["env"].projects, exist_ok=True)
    STATE["status"] = "✅ Ready (test harness: Wan sampling is mocked)"
    STATE["ready"].set()


def wait_env():
    STATE["ready"].wait()
    return STATE["env"]


def make_job(env, refs, description, seconds, start, end, log):
    return Job(env, refs, description, seconds, start, end, log=log, client=ComfyClient(url, comfy_dir),
               use_llm=os.environ.get("AFS_TEST_LLM", "0") == "1")


threading.Thread(target=fake_setup, daemon=True).start()
runner = Runner(wait_env, make_job)
demo = build_app(runner, lambda: STATE["status"])
demo.queue().launch(server_name="127.0.0.1", server_port=port, share=False, prevent_thread_lock=False, css=CSS,
                    allowed_paths=[work, S])
