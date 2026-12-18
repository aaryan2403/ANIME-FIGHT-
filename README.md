# Anime Fight Studio 2

Automated 2D-anime fight/story video generator for a **free Google Colab T4**, built only on free, open tools:
ComfyUI + Wan 2.2 TI2V-5B (GGUF) for animation, Remotion for editing.

**Your inputs:** character reference images · a description of the fight/story · duration (15/30/45/60 s) ·
optional start and end images. Then press **Generate Video**.

## First: a 3-second Wan 2.2 test

Before a full film, run **[Wan_3s_Test.ipynb](https://colab.research.google.com/github/aaryan2403/ANIME-FIGHT-/blob/main/Wan_3s_Test.ipynb)**
(T4 GPU → Run all). It generates two takes of one 3-second shot directly with Wan 2.2 TI2V-5B (text-to-video,
832×480, 73 frames, 30 steps): two original fighters trading a punch, a deflection and a palm-strike counter. No
storyboard, sprites, zooms, upscaling or editing, so what you see is raw model output. Clips go to
`My Drive/AnimeFightStudio/outputs/wan_3s_test/`.

## Run it

1. Open `AnimeFightStudio_v5.ipynb` in Google Colab:
   https://colab.research.google.com/github/aaryan2403/ANIME-FIGHT-/blob/main/AnimeFightStudio_v5.ipynb
2. `Runtime → Change runtime type → T4 GPU → Save`.
3. `Runtime → Run all`, approve Google Drive access.
4. In the interface that appears: upload references, write the description (spoken lines go in `"quotes"`), pick a
   duration, press **Generate Video**. The finished MP4 appears in the interface and in
   `My Drive/AnimeFightStudio/outputs/`.

If the browser tab drops but the runtime is alive, reopen the interface: it re-attaches to the running job by itself.
If Colab disconnects or resets the runtime: Run all again and press Generate with the same inputs. Finished
segments, keyframes, captions and the storyboard are reused from Drive; work resumes at the first unfinished segment.

## Self-repair (one launch)

Before any GPU work, `afs/doctor.py` checks each component in a fresh Python process, repairs it, re-checks, and
falls back where a working alternative exists. Results go to `My Drive/AnimeFightStudio/diagnostics/latest_report.txt`.

| Check | Automatic repair | Fallback |
|---|---|---|
| GPU visible to PyTorch | — (only you can attach a GPU) | report names the exact menu steps |
| Python packages import | reinstall; Colab's torch / torchvision / torchaudio / NumPy are never replaced (pip constraints) | onnxruntime-gpu → onnxruntime; rembg → background matte |
| Tools (ffmpeg, git, Node.js) | apt / Node download | without Node: ffmpeg editor |
| Local disk / Drive space | clear pip / download caches | report |
| ComfyUI nodes (GGUF loaders, Wan nodes, start/end node) | re-fetch pinned commits, reinstall requirements | report |
| Models | re-download any copy that fails size/content checks (good Drive copies are kept) | alternative sources |
| Text-encoder tokenizer | sentencepiece 0.2.2; protobuf raised only for the same error | report |
| Video editor | reinstall Remotion packages / browser | ffmpeg editor (cuts, crossfades, flash cuts, synced SFX) |
| During generation | failed attempt → next seed; ComfyUI crash → restart; out-of-memory → low-VRAM mode, then 832×480 → 704×400 → 640×352 → 512×288 (saved, so resumed runs match) | whole job retried twice, resuming from saved shots |

## What happens after you press Generate

| Stage | How |
|---|---|
| GPU detection, installs, downloads | `afs/setup.py`: pinned ComfyUI / ComfyUI-GGUF / Frame-Interpolation commits; models verified by size **and content** (GGUF header/architecture, Wan 2.2 VAE tensor layout) with fallback sources |
| Persistent cache + recovery | models, projects, progress (`state.json`) and outputs on Google Drive; models copied to local disk for speed; project id = hash of inputs |
| Dependency check (before GPU) | in a fresh interpreter: protobuf, sentencepiece (pinned 0.2.2: works with Colab's protobuf 6.x), transformers, gguf, and the exact UMT5 tokenizer rebuild that `CLIPLoaderGGUF` performs, on the real downloaded encoder; repaired automatically if incompatible |
| CLIP / VAE configuration | GGUF UMT5 text encoder (half the RAM of the fp8 file), the 48-channel Wan 2.2 VAE enforced by verification, tiled VAE decode, fp32 VAE (no fp16 black frames), automatic preflight with low-VRAM / CPU-offload fallbacks |
| Storyboard + choreography | local Qwen2.5-1.5B-Instruct writes a JSON shot list (camera, move, action, fx, sfx, transition); validated, and full-body framing enforced; deterministic choreographer fallback |
| Character consistency | Florence-2 captions (names/franchise guesses stripped) are put in every prompt; keyframes are composited from your reference cut-outs (rembg isnet-anime) onto generated backgrounds, then harmonised with Wan img2img; continuous shots chain from the previous last frame; CLIP identity check rejects drift |
| Intermediate keyframes | one per cut (composite + harmonise, 2 candidates, best by identity and sharpness) |
| Start → end animation | custom node `AFSWanStartEndLatent` pins your start image on the first latent frame and your end image on the last |
| Camera + combat motion | Wan prompt camera directions + subtle virtual camera and shake on every detected hit; the full white-flash/inverted impact frame only on the strongest hit(s) of a shot (≈1% of frames) |
| Quality checks + regeneration | black/NaN, frozen, flicker, CLIP distortion score, CLIP morph check, CLIP identity drift → up to 3 attempts per segment, best kept |
| Frame interpolation | RIFE 4.7 ×2 → 48 fps |
| Resolution enhancement | Real-ESRGAN animevideo-v3 ×4 → 1920×1080 |
| Sound | procedural SFX (whoosh, impact, block, lightning, rumble, wind, charge, slide) placed on detected motion peaks; optional dialogue with Kokoro-82M TTS for lines in quotes (installed only where the Python version supports it) |
| Transitions | Remotion TransitionSeries: fade, whip-slide, flash-cut, hard cut |
| Assembly + verification | Remotion H.264/AAC MP4; checked for duration, streams, black frames, motion and audio level before it is reported as done |

## Honest limitations

* **Not run on a real T4 by the author.** The development machine had no GPU. The ComfyUI graphs (GGUF UNet, GGUF text
  encoder, Wan 2.2 VAE, start/end node, img2img) were executed for real on CPU at tiny size; everything else was tested
  end-to-end with the Wan sampler mocked. Speed and visual quality on a T4 are unmeasured.
* **The original CLIP/VAE error messages were never available to the author.** The fixes are structural (GGUF text
  encoder loaded with `CLIPLoaderGGUF type=wan`, the correct 48-channel Wan 2.2 VAE enforced by content checks,
  pinned node versions, fp32 VAE, and a preflight generation that must pass before Generate runs). If a new error
  appears it is shown in the Progress box.
* **End-frame pinning is experimental.** Wan 2.2 TI2V-5B was trained with a start frame only; pinning the last latent
  frame works mechanically (verified) but motion into the end pose may look abrupt.
* **Character consistency is approximate.** There is no identity LoRA/adapter for the 5B model; consistency comes from
  composited keyframes, captions, chaining and the identity check. Rear/side views cannot be derived from a front
  reference, so those angles rely on the model.
* **Distortion detection is heuristic** (CLIP zero-shot); it catches melted/corrupted frames, not every anatomy error.
  QC thresholds were calibrated on synthetic damage, not on real Wan output, so they may need tuning after a first
  real run (a segment that fails every attempt is kept with a warning rather than stopping the video).
* **Time.** Estimate (unmeasured): several minutes per 3-second segment on a T4, so 15 s ≈ 30–45 min, 60 s ≈ 2–3 h,
  possibly across several Colab sessions (resume handles this).
* **Drive space.** ~10 GB of models; with less free space models are re-downloaded each session.
* Uses a Gradio public share link (free, unguessable, expires) so the UI works inside Colab.
* **Dialogue voice is optional.** Kokoro-82M only publishes releases for Python 3.10–3.12. Setup reads Kokoro's
  supported Python range from PyPI and skips it on newer runtimes (Colab currently runs 3.13+), with a note in the
  log; quoted lines are then not voiced. Animation, combat sound effects and assembly do not depend on it. When it is
  available, dialogue is English voice-over without lip sync (shots are full-body by design).
* Only use characters you have the rights to.

## Layout

```
afs/            pipeline package (setup, comfy, storyboard, characters, qc, enhance, audio, pipeline, ui, app)
comfy_nodes/    AFSWanStartEndLatent ComfyUI node
remotion/       AnimeCut composition (transitions, effects, audio)
tests/          smoke test against real ComfyUI, mock ComfyUI, end-to-end pipeline test
build_notebook.py → AnimeFightStudio_v5.ipynb
```
