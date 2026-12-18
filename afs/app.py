"""Colab entry point: background setup + one-button UI."""
from __future__ import annotations

import os
import threading
import traceback

from . import setup
from .pipeline import Job
from .ui import Runner, build_app

STATE = {"env": None, "error": None, "status": "⏳ Setting up: GPU check → installs → model downloads → preflight test…",
         "ready": threading.Event()}


def _setup(root, repo_dir, log):
    try:
        env = setup.build_env(root, repo_dir, log=log)
        setup.preflight(env, log=log)
        STATE["env"] = env
        notes = " ".join(f"ℹ️ {n}" for n in env.notes)
        STATE["status"] = (f"✅ Ready — {env.profile.gpu} ({env.profile.vram_gb} GB). Output {env.profile.out_w}x{env.profile.out_h}, "
                           f"{'48' if env.profile.interpolate else '24'} fps. Videos are saved to `{env.outputs}`. {notes}")
    except Exception as e:  # noqa: BLE001
        STATE["error"] = f"{type(e).__name__}: {e}"
        STATE["status"] = f"❌ Setup failed: {STATE['error']}"
        log(traceback.format_exc())
    finally:
        STATE["ready"].set()


def wait_env():
    STATE["ready"].wait()
    if STATE["error"]:
        raise RuntimeError("setup failed: " + STATE["error"])
    return STATE["env"]


def make_job(env, refs, description, seconds, start, end, log):
    def restart():
        setup.stop_comfy()
        return setup.start_comfy(env, log=log)
    return Job(env, refs, description, seconds, start, end, log=log, restart_comfy=restart)


def launch(root="/content", repo_dir=None, share=True):
    repo_dir = repo_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    runner = Runner(wait_env, make_job)
    t = threading.Thread(target=_setup, args=(root, repo_dir, runner.log), daemon=True)
    t.start()
    demo = build_app(runner, lambda: STATE["status"])
    demo.queue(default_concurrency_limit=4).launch(share=share, inline=True, height=1100, prevent_thread_lock=True,
                                                    show_error=True, css=__import__("afs.ui", fromlist=["CSS"]).CSS)
    return demo, runner
