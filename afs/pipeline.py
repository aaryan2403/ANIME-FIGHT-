"""End-to-end orchestration with persistent, resumable state.

Every stage writes its results into <projects>/<project_id>/ (Google Drive when mounted) and records them in
state.json, so a disconnected or reset runtime resumes from the last finished shot when Generate is pressed again
with the same inputs.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
import traceback

import numpy as np
from PIL import Image

from . import assemble as editors
from . import audio, characters, enhance, qc, storyboard
from .comfy import ComfyClient, ComfyError, wan_graph

GEN_FPS = 24


def project_id(refs: list[str], description: str, seconds: int, start: str | None, end: str | None) -> str:
    h = hashlib.sha1()
    for p in refs + [start or "", end or ""]:
        if p and os.path.exists(p):
            h.update(open(p, "rb").read())
        h.update(b"|")
    h.update(description.strip().encode())
    h.update(str(int(seconds)).encode())
    return h.hexdigest()[:12]


class Job:
    def __init__(self, env, refs, description, seconds, start_image=None, end_image=None, log=print,
                 client: ComfyClient | None = None, restart_comfy=None, use_llm=True):
        if not refs:
            raise ValueError("Upload at least one character reference image.")
        if not description.strip():
            raise ValueError("Describe the fight or story in the prompt box.")
        self.env, self.log = env, log
        self.p = env.profile
        self.seconds = int(seconds)
        self.description = description.strip()
        self.id = project_id(refs, description, seconds, start_image, end_image)
        self.dir = os.path.join(env.projects, self.id)
        for sub in ("inputs", "chars", "plates", "keyframes", "shots", "sheets", "audio", "work"):
            os.makedirs(os.path.join(self.dir, sub), exist_ok=True)
        self.state_path = os.path.join(self.dir, "state.json")
        self.state = json.load(open(self.state_path)) if os.path.exists(self.state_path) else {}
        if not self.state.get("inputs"):
            ins = {"refs": [], "start": None, "end": None}
            for i, r in enumerate(refs):
                d = os.path.join(self.dir, "inputs", f"ref{i}_{os.path.basename(r)}")
                Image.open(r).convert("RGB").save(d + ".png")
                ins["refs"].append({"path": d + ".png", "orig": os.path.basename(r)})
            for k, src in (("start", start_image), ("end", end_image)):
                if src:
                    d = os.path.join(self.dir, "inputs", f"{k}.png")
                    Image.open(src).convert("RGB").save(d)
                    ins[k] = d
            self.state.update(inputs=ins, description=self.description, seconds=self.seconds, created=time.ctime())
            self.save()
        ov = self.state.get("profile_override")
        if ov:  # an earlier run had to lower resolution to fit in GPU memory: keep shots consistent
            self.p.width, self.p.height, self.p.frames = ov["width"], ov["height"], ov["frames"]
        self.client = client or ComfyClient(env.comfy_url, env.comfy_dir)
        self.restart_comfy = restart_comfy
        self.use_llm = use_llm
        self._ref_embs = None

    # -------------------------------------------------------------- helpers
    def save(self):
        tmp = self.state_path + ".tmp"
        json.dump(self.state, open(tmp, "w"), indent=1)
        os.replace(tmp, self.state_path)

    def P(self, *a):
        return os.path.join(self.dir, *a)

    def _run(self, graph, what):
        """Run a ComfyUI graph; if the server died, restart it once and retry. Out-of-memory is raised as OOMError so
        the caller can rebuild the graph at a lower resolution."""
        from .setup import is_oom
        try:
            return self.client.run(graph, log=self.log)
        except (ComfyError, OSError, ConnectionError) as e:
            died = not self.client.alive()
            if is_oom(str(e)) or (died and is_oom(self._comfy_tail())):
                raise OOMError(str(e)) from e
            if self.restart_comfy and died:
                self.log(f"   ComfyUI stopped during {what} ({str(e)[:200]}); restarting and retrying")
                self.client = self.restart_comfy()
                return self.client.run(graph, log=self.log)
            raise

    def _comfy_tail(self) -> str:
        try:
            return open(os.path.join(self.env.root, "comfyui.log")).read()[-4000:]
        except OSError:
            return ""

    def _recover_oom(self, what: str) -> bool:
        """Free memory and step down: low-VRAM ComfyUI first, then the resolution ladder. Persisted for resume."""
        from .setup import degrade
        self.oom_count = getattr(self, "oom_count", 0) + 1
        if self.oom_count > 6:
            return False
        if self.restart_comfy:
            self.client = self.restart_comfy(lowvram=True)
        if self.oom_count == 1 and not self.state.get("profile_override"):
            self.log(f"   ⚠ out of GPU memory during {what}: restarted ComfyUI in low-VRAM mode, retrying")
            return True
        if not degrade(self.p):
            return False
        self.state["profile_override"] = {"width": self.p.width, "height": self.p.height, "frames": self.p.frames}
        self.state.setdefault("warnings", []).append(f"GPU memory: lowered to {self.p.width}x{self.p.height}, "
                                                     f"{self.p.frames} frames per segment")
        self.save()
        self.log(f"   ⚠ out of GPU memory during {what}: continuing at {self.p.width}x{self.p.height}, "
                 f"{self.p.frames} frames/segment (upscaled to the same output size)")
        return True

    # -------------------------------------------------------------- stage 1: characters
    def prepare_characters(self):
        if self.state.get("characters"):
            return self.state["characters"]
        self.log("① Analysing character references (cut-outs + captions)")
        chars = []
        for i, r in enumerate(self.state["inputs"]["refs"]):
            name = characters.name_from_file(r["orig"], i)
            cut = characters.cutout(r["path"], self.P("chars", f"cut{i}.png"), self.env.cache)
            try:
                cap = characters.caption(r["path"], self.env.hf_cache)
            except Exception as e:  # noqa: BLE001
                self.log(f"   caption model unavailable ({e}); using a generic description")
                cap = "an anime fighter"
            chars.append({"name": name, "ref": r["path"], "cutout": cut, "caption": cap})
            self.log(f"   {name}: {cap}")
        characters.unload_captioner()
        self.state["characters"] = chars
        self.save()
        return chars

    def ref_embs(self):
        if self._ref_embs is None:
            self._ref_embs = qc.embed([c["ref"] for c in self.state["characters"]], self.env.hf_cache)
        return self._ref_embs

    # -------------------------------------------------------------- stage 2: storyboard
    def make_storyboard(self):
        if self.state.get("shots"):
            return self.state["shots"]
        self.log("② Writing storyboard and fight choreography")
        llm = None
        if self.use_llm:
            try:
                llm = storyboard.LLMStoryboarder(cache_dir=self.env.hf_cache)
            except Exception as e:  # noqa: BLE001
                self.log(f"   storyboard LLM unavailable ({e}); using the built-in choreographer")
        shots, src = storyboard.make_storyboard(self.description, self.seconds, self.state["characters"], llm,
                                                seed=int(self.id, 16) % 1000, log=self.log)
        if llm:
            llm.unload()
        self.state.update(shots=shots, storyboard_source=src, setting=storyboard.setting_from(self.description))
        self.save()
        for s in shots:
            self.log(f"   {s['id']} [{s['camera']}, {s['move']}, {s['transition']}] {s['action'][:120]}")
        return shots

    # -------------------------------------------------------------- stage 3: keyframes
    def plate(self, camera: str) -> str:
        path = self.P("plates", f"{camera}.png")
        if os.path.exists(path):
            return path
        p = self.p
        prompt = (f"empty background art, no people, no characters, {storyboard.CAMERAS[camera].split(',')[0]} of "
                  f"{self.state['setting']}, {storyboard.STYLE}")
        files = self._run(wan_graph(self.env.models, prompt, storyboard.NEGATIVE + ", person, character, people",
                                    p.width, p.height, 1, seed=hash(camera) % 10 ** 6, steps=p.steps, cfg=p.cfg,
                                    prefix=f"afs/{self.id}/plate_{camera}"), "background plate")
        shutil.copy(files[0], path)
        return path

    def keyframe(self, i: int) -> tuple[str, str]:
        shots = self.state["shots"]
        shot = shots[i]
        dst = self.P("keyframes", f"{shot['id']}.png")
        rec = self.state.setdefault("kf", {}).get(shot["id"])
        if rec and os.path.exists(dst):
            return dst, rec
        ins = self.state["inputs"]
        prev = self.state.get("done", {}).get(shots[i - 1]["id"]) if i else None
        if i == 0 and ins.get("start"):
            shutil.copy(ins["start"], dst)
            how = "your start image"
        elif shot.get("continuous") and prev and os.path.exists(prev["last_frame"]):
            shutil.copy(prev["last_frame"], dst)
            how = "continues from the previous shot's last frame"
        else:
            how = self._harmonised_keyframe(shot, dst)
        self.state["kf"][shot["id"]] = how
        self.save()
        return dst, how

    def _harmonised_keyframe(self, shot, dst) -> str:
        p = self.p
        chars = self.state["characters"]
        plate = self.plate(shot["camera"])
        comp = characters.compose_keyframe(plate, [c["cutout"] for c in chars], shot["camera"],
                                           self.P("work", f"{shot['id']}_comp.png"), p.width, p.height)
        name = self.client.put_image(comp)
        prompt = storyboard.keyframe_prompt(shot, chars, self.state["setting"])
        cands = []
        for k in range(p.keyframe_candidates + 1):
            denoise = [0.5, 0.42, 0.58][k % 3]
            files = self._run(wan_graph(self.env.models, prompt, storyboard.NEGATIVE, p.width, p.height, 1,
                                        seed=int(self.id, 16) % 10 ** 6 + 31 * k, steps=p.steps, cfg=p.cfg,
                                        prefix=f"afs/{self.id}/kf_{shot['id']}_{k}", init_image=name, denoise=denoise),
                              "keyframe")
            ok, why = qc.still_qc(files[0])
            if not ok:
                self.log(f"   keyframe candidate {k}: rejected ({why})")
                continue
            ident = float((qc.embed([files[0]], self.env.hf_cache) @ self.ref_embs().T).max())
            cands.append((ident + 0.00002 * min(qc.sharpness(files[0]), 4000), files[0], denoise, ident))
            if len(cands) >= p.keyframe_candidates:
                break
        if not cands:
            shutil.copy(comp, dst)
            return "raw composite (harmonisation failed QC)"
        best = max(cands)
        shutil.copy(best[1], dst)
        return f"references composited on a generated {shot['camera']} background, harmonised (denoise {best[2]}, identity {best[3]:.2f})"

    # -------------------------------------------------------------- stage 4: shots
    def make_shot(self, i: int, force=False) -> dict:
        shots = self.state["shots"]
        shot = shots[i]
        done = self.state.setdefault("done", {})
        if not force and shot["id"] in done and os.path.exists(done[shot["id"]]["mp4"]):
            return done[shot["id"]]
        p = self.p
        key, how = self.keyframe(i)
        self.log(f"③ {shot['id']} ({i + 1}/{len(shots)}): keyframe = {how}")
        key_name = self.client.put_image(key)
        end_name = None
        if i == len(shots) - 1 and self.state["inputs"].get("end"):
            end_name = self.client.put_image(self.state["inputs"]["end"])
            self.log("   pinning your end image as the final frame (experimental with the 5B model)")
        prompt = storyboard.shot_prompt(shot, self.state["characters"], self.state["setting"])
        key_emb = qc.embed([key], self.env.hf_cache)[0]
        best = None
        errors = []
        attempt = 0
        while attempt < p.max_retries + 1:
            seed = int(self.id, 16) % 10 ** 6 + 1000 * (i + 1) + 7919 * attempt
            cfg = p.cfg + (0.5 * attempt if best and "motion" in best[1].get("reason", "") else 0)
            self.log(f"   animating attempt {attempt + 1}/{p.max_retries + 1} (seed {seed}, cfg {cfg})")
            t0 = time.time()
            try:
                files = self._run(wan_graph(self.env.models, prompt, storyboard.NEGATIVE, p.width, p.height, p.frames,
                                            seed=seed, steps=p.steps, cfg=cfg,
                                            prefix=f"afs/{self.id}/{shot['id']}_a{attempt}",
                                            start_image=key_name, end_image=end_name), "shot")
            except OOMError as e:
                if self._recover_oom(f"{shot['id']}"):
                    key_name = self.client.put_image(key)
                    end_name = self.client.put_image(self.state["inputs"]["end"]) if end_name else None
                    continue  # same attempt, smaller footprint
                raise RuntimeError(f"out of GPU memory even at the smallest setting: {e}") from e
            except Exception as e:  # noqa: BLE001  (a failed generation counts as a failed attempt)
                errors.append(f"{type(e).__name__}: {str(e)[:300]}")
                self.log(f"   attempt {attempt + 1} failed: {errors[-1]}")
                attempt += 1
                if self.restart_comfy and not self.client.alive():
                    self.client = self.restart_comfy()
                continue
            ok, rep = qc.shot_qc(files, p.frames, self.ref_embs(), key_emb, self.env.hf_cache)
            rep.update(seed=seed, attempt=attempt + 1, seconds=round(time.time() - t0))
            self.log(f"   QC: {rep['reason']} | motion {rep.get('motion', 0):.1f}, identity "
                     f"{rep.get('identity_ratio', 1):.2f}, distortion {rep.get('p_bad', 0):.2f}, {rep['seconds']}s")
            if best is None or rep["score"] > best[1]["score"]:
                best = (files, rep, ok)
            if ok:
                break
            attempt += 1
        if best is None:
            raise RuntimeError(f"{shot['id']}: every generation attempt failed: " + " | ".join(errors[-3:]))
        files, rep, ok = best
        if not ok:
            self.log(f"   ⚠ {shot['id']}: kept the best of {p.max_retries + 1} attempts ({rep['reason']})")
        rec = self._finish_shot(shot, files, rep, ok)
        done[shot["id"]] = rec
        self.save()
        return rec

    def _finish_shot(self, shot, files, rep, ok) -> dict:
        p = self.p
        sid = shot["id"]
        sheet = characters.make_contact([files[int(k)] for k in np.linspace(0, len(files) - 1, 6)], self.P("sheets", f"{sid}.jpg"))
        last = self.P("keyframes", f"{sid}_last.png")
        shutil.copy(files[-1], last)
        strong = qc.impact_frames(rep.get("motion_curve", []), GEN_FPS, ranked=True)  # strongest first
        impacts = sorted(strong)
        frames, fps = files, GEN_FPS
        work = self.P("work", sid)
        shutil.rmtree(work, ignore_errors=True)
        notes = []
        if p.interpolate:
            try:
                net = enhance.load_rife(self.env.weights["rife_arch"], self.env.weights["rife"])
                frames = enhance.interpolate(frames, os.path.join(work, "rife"), net, 2)
                fps = GEN_FPS * 2
                impacts = [f * 2 for f in impacts]
                strong = [f * 2 for f in strong]
                notes.append("RIFE x2")
            except Exception as e:  # noqa: BLE001
                self.log(f"   frame interpolation skipped: {e}")
        try:
            if p.upscale:
                up = enhance.load_upscaler(self.env.weights["esrgan"])
                frames = enhance.upscale(frames, os.path.join(work, "up"), up, p.out_w, p.out_h)
                notes.append(f"Real-ESRGAN → {p.out_w}x{p.out_h}")
            else:
                frames = enhance.resize_only(frames, os.path.join(work, "up"), p.out_w, p.out_h)
        except Exception as e:  # noqa: BLE001
            self.log(f"   upscaling failed ({e}); using Lanczos resize")
            frames = enhance.resize_only(frames, os.path.join(work, "up2"), p.out_w, p.out_h)
        mp4 = self.P("shots", f"{sid}.mp4")
        encode(frames, mp4, fps)
        shutil.rmtree(work, ignore_errors=True)
        return {"mp4": mp4, "fps": fps, "frames": len(frames), "impacts": impacts, "strong": strong, "sheet": sheet, "last_frame": last,
                "qc": {k: v for k, v in rep.items() if k != "motion_curve"}, "ok": bool(ok), "post": notes}

    # -------------------------------------------------------------- stage 5: audio + assembly
    def dialogue(self) -> list[dict]:
        if "dialogue" in self.state:
            return self.state["dialogue"]
        lines = []
        for s in self.state["shots"]:
            for d in s.get("dialogue", []):
                lines.append((s["id"], d))
        out = []
        if lines:
            try:
                voice = audio.Voice(cache_dir=self.env.hf_cache)
                speakers = {}
                for k, (sid, d) in enumerate(lines):
                    vi = speakers.setdefault(d["speaker"], len(speakers))
                    path = self.P("audio", f"line{k}.wav")
                    dur = voice.say(d["text"], path, voice_idx=vi)
                    out.append({"shot": sid, "path": path, "seconds": dur, "text": d["text"], "speaker": d["speaker"]})
                self.log(f"   dialogue: {len(out)} line(s) voiced with Kokoro-82M")
            except Exception as e:  # noqa: BLE001
                self.log(f"   dialogue skipped: TTS unavailable ({e})")
                self.state.setdefault("warnings", []).append(f"dialogue skipped: {e}")
        self.state["dialogue"] = out
        self.save()
        return out

    def assemble(self) -> str:
        p = self.p
        shots = self.state["shots"]
        done = self.state["done"]
        rem = self.env.remotion_dir
        pub = os.path.join(rem, "public", self.id)
        shutil.rmtree(pub, ignore_errors=True)
        os.makedirs(os.path.join(pub, "sfx"), exist_ok=True)
        bank = audio.make_sfx_bank(os.path.join(pub, "sfx"))
        fps = max(done[s["id"]]["fps"] for s in shots)
        total = int(round(self.seconds * fps))
        trans = {"cut": 0, "flash": 0, "whip": int(0.25 * fps), "fade": int(0.4 * fps)}
        tlen = [trans[s["transition"]] if i else 0 for i, s in enumerate(shots)]
        avail = [done[s["id"]]["frames"] * fps / done[s["id"]]["fps"] for s in shots]
        need = total + sum(tlen)
        stretch = need / sum(avail)  # >1: play slightly slower; <1: trim
        rate = 1.0 / stretch if stretch > 1 else 1.0
        durs = [int(a * min(stretch, 1.25) if stretch > 1 else a * stretch) for a in avail]
        durs[-1] += need - sum(durs)
        props = {"fps": fps, "width": p.out_w, "height": p.out_h, "durationInFrames": total, "shots": [], "sfx": [],
                 "dialogue": [], "ambience": {"src": f"{self.id}/sfx/wind.wav", "volume": 0.25}}
        start = 0
        for i, s in enumerate(shots):
            d = done[s["id"]]
            name = f"{s['id']}.mp4"
            shutil.copy(d["mp4"], os.path.join(pub, name))
            local_rate = rate * (d["fps"] / fps) if d["fps"] != fps else rate
            impacts = [int(f / local_rate) for f in d["impacts"] if f / local_rate < durs[i]]
            # full anime impact frames (white flash + inverted frames) only on the strongest hit(s); other hits shake
            n_strong = 2 if s["intensity"] >= 3 else 1
            strong = [int(f / local_rate) for f in d.get("strong", d["impacts"]) if f / local_rate < durs[i]][:n_strong]
            start += -tlen[i]
            props["shots"].append({"src": f"{self.id}/{name}", "durationInFrames": durs[i], "playbackRate": round(local_rate, 4),
                                   "transition": s["transition"], "transitionFrames": tlen[i], "move": s["move"],
                                   "fx": s["fx"], "impacts": impacts, "strong": strong, "intensity": s["intensity"]})
            for c in audio.plan_shot_sfx(s, impacts, durs[i], fps):
                props["sfx"].append({"src": f"{self.id}/sfx/{c['sfx']}.wav", "from": start + c["frame"], "volume": c["volume"]})
            for dl in [x for x in self.state.get("dialogue", []) if x["shot"] == s["id"]]:
                dst = os.path.join(pub, os.path.basename(dl["path"]))
                shutil.copy(dl["path"], dst)
                props["dialogue"].append({"src": f"{self.id}/{os.path.basename(dl['path'])}", "from": start + int(0.2 * fps),
                                          "volume": 1.0})
            start += durs[i]
        json.dump(props, open(self.P("edit_props.json"), "w"), indent=1)
        out_local = self.P("final.mp4")
        if getattr(self.env, "assembler", "remotion") == "remotion":
            self.log(f"⑤ Rendering final video with Remotion ({total} frames @ {fps} fps, {p.out_w}x{p.out_h})")
            try:
                return editors.render_remotion(rem, props, out_local)
            except Exception as e:  # noqa: BLE001
                self.log(f"   Remotion failed ({str(e)[-400:]}); switching to the ffmpeg editor")
                self.state.setdefault("warnings", []).append("assembled with the ffmpeg editor (Remotion failed)")
        self.log(f"⑤ Rendering final video with the ffmpeg editor ({total} frames @ {fps} fps, {p.out_w}x{p.out_h})")
        return editors.render_ffmpeg(os.path.join(rem, "public"), props, out_local)

    # -------------------------------------------------------------- verification
    def verify(self, path: str) -> dict:
        info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                                          "format=duration:stream=codec_type,width,height,avg_frame_rate", "-of", "json", path],
                                         capture_output=True, text=True, check=True).stdout)
        dur = float(info["format"]["duration"])
        kinds = sorted({s["codec_type"] for s in info["streams"]})
        v = next(s for s in info["streams"] if s["codec_type"] == "video")
        probe_dir = self.P("work", "verify")
        shutil.rmtree(probe_dir, ignore_errors=True)
        os.makedirs(probe_dir)
        subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", "fps=2,scale=320:-1", os.path.join(probe_dir, "%04d.png")], check=True)
        samples = sorted(glob.glob(os.path.join(probe_dir, "*.png")))
        g = np.stack([np.asarray(Image.open(s).convert("L"), np.float32) for s in samples])
        black = float((g.mean(axis=(1, 2)) < 12).mean())
        motion = float(np.abs(np.diff(g, axis=0)).mean())
        vol = subprocess.run(["ffmpeg", "-hide_banner", "-i", path, "-af", "volumedetect", "-vn", "-f", "null", "-"],
                             capture_output=True, text=True).stderr
        mean_db = float(vol.split("mean_volume:")[1].split("dB")[0]) if "mean_volume:" in vol else -99.0
        res = {"duration": round(dur, 3), "streams": kinds, "width": v["width"], "height": v["height"],
               "fps": v["avg_frame_rate"], "black_fraction": round(black, 3), "motion": round(motion, 2),
               "audio_mean_db": mean_db}
        problems = []
        if abs(dur - self.seconds) > 0.3:
            problems.append(f"duration {dur:.2f}s != {self.seconds}s")
        if kinds != ["audio", "video"]:
            problems.append(f"streams {kinds}")
        if black > 0.15:
            problems.append(f"{black:.0%} black frames")
        if motion < 1.0:
            problems.append("no visible motion")
        if mean_db < -60:
            problems.append("silent audio")
        res["problems"] = problems
        res["sheet"] = characters.make_contact(samples[:: max(1, len(samples) // 6)][:6], self.P("sheets", "final.jpg"))
        return res

    # -------------------------------------------------------------- run
    def run(self) -> dict:
        t0 = time.time()
        self.prepare_characters()
        self.make_storyboard()
        shots = self.state["shots"]
        done = self.state.get("done", {})
        if done:
            self.log(f"↻ resuming project {self.id}: {sum(s['id'] in done for s in shots)}/{len(shots)} shots already finished")
        for i in range(len(shots)):
            self.make_shot(i)
        qc.unload()
        self.log("④ Sound design" + (" + dialogue" if any(s.get("dialogue") for s in shots) else ""))
        self.dialogue()
        out = self.assemble()
        res = self.verify(out)
        final = os.path.join(self.env.outputs, f"anime_{self.id}_{self.seconds}s.mp4")
        shutil.copy(out, final)
        res.update(final=final, project=self.id, minutes=round((time.time() - t0) / 60, 1),
                   warnings=self.state.get("warnings", []) + [f"{sid}: {d['qc']['reason']}" for sid, d in
                                                              self.state["done"].items() if not d["ok"]])
        self.state["result"] = res
        self.save()
        return res


class OOMError(RuntimeError):
    pass


def encode(frames: list[str], out: str, fps: int):
    tmp = out + "_frames"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for i, p in enumerate(frames):
        os.symlink(os.path.abspath(p), os.path.join(tmp, f"{i:05d}.png"))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(fps), "-i", os.path.join(tmp, "%05d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "14", "-g", str(max(1, fps // 2)), out], check=True)
    shutil.rmtree(tmp)
