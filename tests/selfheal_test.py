"""Fault-injection test for the self-repair layer (no GPU needed).

Each section breaks one component the way it breaks on Colab, runs the real check/repair code, and asserts the
outcome. Uses the current interpreter's environment and a local ComfyUI checkout.
usage: python selfheal_test.py <work_dir> <comfy_root_containing_ComfyUI> [sections, e.g. A,B,C,D,E,F,G]
"""
import importlib
import json
import os
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from afs import doctor, setup  # noqa: E402

work, root = sys.argv[1], sys.argv[2]
only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else set("ABCDEFG")
comfy = os.path.join(root, "ComfyUI")
os.makedirs(work, exist_ok=True)
logs = []
log = lambda m: (logs.append(str(m)), print(m, flush=True))  # noqa: E731
rep = doctor.Report(os.path.join(work, "diagnostics"), log)
results = {}
PY = sys.executable


def pip(*a):
    subprocess.run([PY, "-m", "pip", "install", "-q", *a], check=True)


def ver(dist):
    out = subprocess.run([PY, "-c", f"from importlib.metadata import version; print(version('{dist}'))"],
                         capture_output=True, text=True)
    return out.stdout.strip() or None


def section(name, fn):
    if name[0] not in only:
        return
    print(f"\n===== {name} =====", flush=True)
    t0 = time.time()
    try:
        fn()
        results[name] = f"PASS ({time.time() - t0:.0f}s)"
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        results[name] = f"FAIL: {type(e).__name__}: {str(e)[:300]}"


def A():
    """A package the pipeline imports is missing → reinstalled, protected packages untouched."""
    torch_before, numpy_before = ver("torch"), ver("numpy")
    subprocess.run([PY, "-m", "pip", "uninstall", "-y", "-q", "spandrel", "einops"], check=True)
    feats = doctor.check_packages(rep, lambda specs, force=False: setup.pip_install(specs, work, log, force))
    assert doctor._import_probe(["spandrel", "einops"])[0] == [], "packages still missing"
    assert rep.entries[-1]["status"] == doctor.REPAIRED, rep.entries[-1]
    assert (ver("torch"), ver("numpy")) == (torch_before, numpy_before), "protected packages changed"
    assert feats["rembg"]


def B():
    """sentencepiece 0.2.3 + protobuf 6.33.6 (Colab) → tokenizer check repairs to 0.2.2, protobuf kept."""
    pip("protobuf==6.33.6", "sentencepiece==0.2.3")
    clip = os.path.join(comfy, "models", "text_encoders", "umt5-xxl-encoder-Q5_K_M.gguf")
    d = setup.check_dependencies(comfy, clip, log)
    assert d["versions"]["sentencepiece"] == "0.2.2" and d["versions"]["protobuf"] == "6.33.6", d["versions"]
    assert d["tokenizer"]["vocab"] == 256384


def C():
    """ComfyUI-GGUF custom node folder deleted → nodes check re-fetches the pinned repo."""
    gg = os.path.join(comfy, "custom_nodes", "ComfyUI-GGUF")
    bak = os.path.join(work, "ComfyUI-GGUF.removed_by_test")  # outside custom_nodes, or ComfyUI would still load it
    shutil.rmtree(bak, ignore_errors=True)
    os.rename(gg, bak)
    try:
        ok = doctor.check_comfy_nodes(rep, comfy, lambda: setup.reinstall_comfy(root, REPO, log))
        assert ok and rep.entries[-1]["status"] == doctor.REPAIRED, rep.entries[-1]
        assert os.path.exists(os.path.join(gg, "nodes.py"))
    finally:
        if not os.path.exists(gg):
            os.rename(bak, gg)
        else:
            shutil.rmtree(bak, ignore_errors=True)


def _env():
    return setup.Env(root=work, cache=work, persistent=False, comfy_dir=comfy, comfy_url="http://127.0.0.1:1",
                     remotion_dir=os.path.join(REPO, "remotion"), hf_cache=work, outputs=work, projects=work,
                     profile=setup.Profile(gpu="test", vram_gb=0))


def D():
    """Healthy Remotion → startup assembly test renders a 2 s edit with audio."""
    env = _env()
    how = doctor.check_assembly(rep, env.remotion_dir, os.path.join(work, "asm_ok"),
                                lambda c, o: setup._test_render(env, c, o, "remotion"),
                                lambda c, o: setup._test_render(env, c, o, "ffmpeg"),
                                lambda: setup.repair_remotion(env.remotion_dir, log))
    assert how == "remotion", how


def E():
    """Remotion cannot launch its browser → repair attempted → ffmpeg editor proven and selected."""
    env = _env()
    good = os.environ.get("REMOTION_BROWSER_EXECUTABLE")
    os.environ["REMOTION_BROWSER_EXECUTABLE"] = "/nonexistent/chrome"
    try:
        how = doctor.check_assembly(rep, env.remotion_dir, os.path.join(work, "asm_bad"),
                                    lambda c, o: setup._test_render(env, c, o, "remotion"),
                                    lambda c, o: setup._test_render(env, c, o, "ffmpeg"),
                                    lambda: setup.repair_remotion(env.remotion_dir, log))
        assert how == "ffmpeg", how
        pv = doctor.probe_video(os.path.join(work, "asm_bad", "ffmpeg_test.mp4"))
        assert pv["streams"] == ["audio", "video"] and abs(pv["duration"] - 2.0) < 0.3, pv
    finally:
        if good:
            os.environ["REMOTION_BROWSER_EXECUTABLE"] = good
        else:
            os.environ.pop("REMOTION_BROWSER_EXECUTABLE", None)


def F():
    """rembg unavailable → cut-out falls back to the background matte."""
    from afs import characters
    saved = sys.modules.get("rembg")
    sys.modules["rembg"] = None  # makes `from rembg import ...` raise ImportError
    try:
        characters._REMBG.clear()
        ref = os.environ["AFS_TEST_REF"]
        out = characters.cutout(ref, os.path.join(work, "fallback_cut.png"), work)
        from PIL import Image
        import numpy as np
        a = np.asarray(Image.open(out))[..., 3]
        assert 0.1 < (a > 128).mean() < 0.95, (a > 128).mean()
    finally:
        if saved is not None:
            sys.modules["rembg"] = saved
        else:
            sys.modules.pop("rembg", None)


def G():
    """A job that crashes once → report written, ComfyUI restarted, job resumed and finished."""
    from afs import app
    calls = {"n": 0}

    class FakeJob:
        def run(self):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("simulated crash in the middle of generation")
            return {"final": "x.mp4", "problems": []}
    app.STATE["report"] = rep
    restarts = []
    orig = (setup.stop_comfy, setup.start_comfy)
    setup.stop_comfy = lambda: restarts.append("stop")
    setup.start_comfy = lambda env, extra="", log=print: restarts.append("start") or "client"
    app.time.sleep = lambda s: None
    try:
        job, res = app.run_with_recovery(_env(), FakeJob, log, lambda: logs)
    finally:
        setup.stop_comfy, setup.start_comfy = orig
    assert res["final"] == "x.mp4" and calls["n"] == 2 and restarts == ["stop", "start"], (calls, restarts)
    txt = open(os.path.join(work, "diagnostics", "latest_report.txt")).read()
    assert "simulated crash" in txt, "crash not in report"


for name, fn in [("A packages", A), ("B tokenizer", B), ("C comfy nodes", C), ("D remotion ok", D),
                 ("E remotion broken", E), ("F cutout fallback", F), ("G job recovery", G)]:
    section(name, fn)
print("\nRESULTS", json.dumps(results, indent=1))
print("report:", rep.save())
print("SELFHEAL PASSED" if results and all(v.startswith("PASS") for v in results.values()) else "SELFHEAL FAILED")
