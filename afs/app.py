"""Colab entry point: install → self-check/repair → one-button UI → generation with automatic recovery.

Only the standard library and afs.setup are imported before the install step, so the notebook kernel never holds a
module that the install is about to replace.
"""
from __future__ import annotations

import os
import threading
import time
import traceback

from . import setup

STATE = {"env": None, "error": None, "status": "⏳ Setting up: GPU check → installs → self-check → model downloads → preflight…",
         "ready": threading.Event(), "report": None, "client": None}
JOB_RETRIES = 2  # whole-job automatic retries (each resumes from saved progress)


def _setup(root, repo_dir, log):
    from . import doctor
    try:
        env = setup.build_env(root, repo_dir, log=log, skip_install=True, report=STATE["report"])
        STATE["client"] = setup.preflight(env, log=log)
        STATE["report"].add("GPU preflight", doctor.OK, "UNet, text encoder and VAE generated a test frame")
        STATE["env"] = env
        notes = " ".join(f"ℹ️ {n}" for n in env.notes)
        STATE["status"] = (f"✅ Ready — {env.profile.gpu} ({env.profile.vram_gb} GB). Output {env.profile.out_w}x{env.profile.out_h}, "
                           f"{'48' if env.profile.interpolate else '24'} fps. Videos are saved to `{env.outputs}`. "
                           f"Self-check report: `{env.report_dir}/latest_report.txt`. {notes}")
    except Exception as e:  # noqa: BLE001
        STATE["error"] = f"{type(e).__name__}: {e}"
        path = doctor.write_crash(STATE["report"], "Setup", e, comfy_log=_comfy_tail(root))
        STATE["status"] = f"❌ Setup could not finish: {e}\n\nFull report: `{path}`"
        log(traceback.format_exc())
    finally:
        STATE["ready"].set()


def _comfy_tail(root) -> str:
    try:
        return open(os.path.join(root, "comfyui.log")).read()[-5000:]
    except OSError:
        return ""


def wait_env():
    STATE["ready"].wait()
    if STATE["error"]:
        raise RuntimeError("setup failed: " + STATE["error"])
    return STATE["env"]


def make_job(env, refs, description, seconds, start, end, log):
    from .pipeline import Job

    def restart(lowvram=False):
        setup.stop_comfy()
        return setup.start_comfy(env, "--lowvram" if lowvram else "", log=log)
    return Job(env, refs, description, seconds, start, end, log=log, client=STATE.get("client"), restart_comfy=restart)


def run_with_recovery(env, make, log, lines_ref=lambda: []):
    """Run a job; on failure write a report, restart ComfyUI and resume (finished shots are kept)."""
    from . import doctor
    last = None
    for attempt in range(JOB_RETRIES + 1):
        try:
            job = make()
            return job, job.run()
        except Exception as e:  # noqa: BLE001
            last = e
            rep = STATE["report"] or doctor.Report(os.path.join(env.cache, "diagnostics"), log)
            path = doctor.write_crash(rep, f"Generation (try {attempt + 1})", e, lines_ref(), _comfy_tail(env.root))
            if isinstance(e, ValueError) or attempt == JOB_RETRIES:
                raise
            log(f"↻ recovering automatically (try {attempt + 2}/{JOB_RETRIES + 1}): restarting ComfyUI and resuming; "
                f"report saved to {path}")
            try:
                setup.stop_comfy()
                time.sleep(5)
                STATE["client"] = setup.start_comfy(env, log=log)
            except Exception as e2:  # noqa: BLE001
                log(f"   ComfyUI restart failed ({e2}); trying low-VRAM mode")
                STATE["client"] = setup.start_comfy(env, "--lowvram", log=log)
    raise last


def launch(root="/content", repo_dir=None, share=True):
    from . import doctor
    repo_dir = repo_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache, _, _ = setup.choose_cache(root)
    STATE["report"] = doctor.Report(os.path.join(cache, "diagnostics"), print)
    # 1) install synchronously, before anything heavy is imported into this kernel
    print("Installing / verifying dependencies (first run on a fresh runtime: ~5–10 minutes)…", flush=True)
    try:
        setup.install(root, repo_dir, log=lambda m: print(m, flush=True))
    except Exception as e:  # noqa: BLE001  (the self-check below repairs what it can)
        print(f"⚠ install step reported a problem; the self-check will repair it: {str(e)[-500:]}", flush=True)
    # 2) now the UI (gradio and friends are installed and fresh)
    from .ui import CSS, Runner, build_app
    runner = Runner(wait_env, make_job, recover=run_with_recovery)
    STATE["report"].log = runner.log
    threading.Thread(target=_setup, args=(root, repo_dir, runner.log), daemon=True).start()
    demo = build_app(runner, lambda: STATE["status"])
    demo.queue(default_concurrency_limit=4).launch(share=share, inline=True, height=1100, prevent_thread_lock=True,
                                                    show_error=True, css=CSS)
    return demo, runner
