"""One-button Gradio interface. The heavy work runs in a background thread, so a closed browser tab or a
dropped Colab websocket does not stop generation; pressing Generate again re-attaches to the running job."""
from __future__ import annotations

import glob
import os
import threading
import time
import traceback

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage pings; must be set before gradio is imported
import gradio as gr  # noqa: E402


class Runner:
    def __init__(self, wait_env, make_job, recover=None):
        self.wait_env = wait_env      # () -> env, blocks until setup is finished (raises on setup failure)
        self.make_job = make_job      # (env, refs, description, seconds, start, end, log) -> Job
        self.recover = recover        # (env, make, log, lines) -> (job, result): retries + resume + crash report
        self.lock = threading.Lock()
        self.thread = None
        self.lines: list[str] = []
        self.result = None
        self.error = None
        self.key = None
        self.job_dir = None

    def log(self, msg: str):
        stamp = time.strftime("%H:%M:%S")
        for line in str(msg).splitlines() or [""]:
            self.lines.append(f"[{stamp}] {line}")
        self.lines = self.lines[-400:]
        print(msg, flush=True)

    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, refs, description, seconds, start_img, end_img) -> str:
        key = (tuple(sorted(os.path.basename(r) for r in refs)), description.strip(), int(seconds), bool(start_img), bool(end_img))
        with self.lock:
            if self.busy():
                return "attached" if key == self.key else "busy"
            self.lines, self.result, self.error, self.key, self.job_dir = [], None, None, key, None
            self.thread = threading.Thread(target=self._work, args=(refs, description, seconds, start_img, end_img), daemon=True)
            self.thread.start()
            return "started"

    def _work(self, refs, description, seconds, start_img, end_img):
        try:
            self.log("Waiting for setup (GPU check, installs, model downloads, preflight)…")
            env = self.wait_env()

            def make():
                job = self.make_job(env, refs, description, int(seconds), start_img, end_img, self.log)
                self.job_dir = job.dir
                self.log(f"Project {job.id} — progress is saved to {job.dir}")
                return job
            if self.recover:
                _, self.result = self.recover(env, make, self.log, lambda: self.lines)
            else:
                self.result = make().run()
            r = self.result
            if r["problems"]:
                self.log("⚠ Final video check found problems: " + "; ".join(r["problems"]))
            else:
                self.log(f"✅ Final video verified: {r['duration']}s, {r['width']}x{r['height']} @ {r['fps']} fps, "
                         f"audio {r['audio_mean_db']} dB, motion {r['motion']} → {r['final']}")
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            self.log("✖ " + self.error)
            self.log(traceback.format_exc()[-2500:])

    def gallery(self):
        if not self.job_dir:
            return []
        imgs = sorted(glob.glob(os.path.join(self.job_dir, "sheets", "s*.jpg")))
        kfs = sorted(glob.glob(os.path.join(self.job_dir, "keyframes", "s??.png")))
        return kfs[-8:] + imgs[-8:]


CSS = """
#gen {font-size: 1.15em; min-height: 54px}
footer {display: none !important}
"""


def build_app(runner: Runner, setup_status=lambda: "") -> gr.Blocks:
    with gr.Blocks(title="Anime Fight Studio") as demo:
        gr.Markdown("# 🎬 Anime Fight Studio\nUpload your character references, describe the fight, pick a length, press **Generate Video**.")
        status = gr.Markdown(setup_status())
        with gr.Row():
            with gr.Column(scale=5):
                refs = gr.File(label="Character reference images (one per character)", file_count="multiple",
                               file_types=["image"], type="filepath")
                prompt = gr.Textbox(label="Fight / story description", lines=5,
                                    placeholder='Who fights whom, where, and how. Put any spoken lines in "quotes".')
                duration = gr.Radio(["15", "30", "45", "60"], value="15", label="Duration (seconds)")
                with gr.Row():
                    start_img = gr.Image(label="Optional starting image", type="filepath", height=180)
                    end_img = gr.Image(label="Optional ending image", type="filepath", height=180)
                go = gr.Button("Generate Video", variant="primary", elem_id="gen")
            with gr.Column(scale=6):
                video = gr.Video(label="Final video", height=360)
                logbox = gr.Textbox(label="Progress", lines=16, max_lines=16, autoscroll=True)
                gallery = gr.Gallery(label="Keyframes and shot contact sheets", columns=4, height=260)

        def follow():
            """Stream the running job's progress; finish with its video (shared by Generate and page reloads)."""
            last_n = -1
            while runner.busy():
                if len(runner.lines) != last_n:
                    last_n = len(runner.lines)
                    yield None, "\n".join(runner.lines[-200:]), runner.gallery(), setup_status()
                time.sleep(2)
            final = runner.result["final"] if runner.result else None
            yield final, "\n".join(runner.lines[-200:]), runner.gallery(), setup_status()

        def generate(r, d, secs, s, e):
            refs_paths = [x if isinstance(x, str) else getattr(x, "name", None) for x in (r or [])]
            refs_paths = [p for p in refs_paths if p]
            if runner.busy() and (not refs_paths or not (d or "").strip()):
                runner.log("(re-attached to the running job)")  # e.g. the page was reloaded after a disconnect
                yield from follow()
                return
            if not refs_paths:
                yield None, "Please upload at least one character reference image.", [], setup_status()
                return
            if not (d or "").strip():
                yield None, "Please describe the fight or story.", [], setup_status()
                return
            mode = runner.start(refs_paths, d, int(secs), s, e)
            if mode == "busy":
                yield None, "Another video is being generated right now; wait for it to finish.\n" + "\n".join(runner.lines[-30:]), runner.gallery(), setup_status()
                return
            if mode == "attached":
                runner.log("(re-attached to the running job)")
            yield from follow()

        def on_load():
            # reopening the page (new tab, Colab reconnect) shows the current or last job without pressing anything
            if runner.busy() or runner.result or runner.lines:
                yield from follow()
            else:
                yield None, "", [], setup_status()

        go.click(generate, [refs, prompt, duration, start_img, end_img], [video, logbox, gallery, status],
                 concurrency_limit=4)
        demo.load(on_load, None, [video, logbox, gallery, status])
    return demo
