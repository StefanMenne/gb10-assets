# gb10-assets

Self-hosted generative asset pipeline (image, 3D, video, speech, sound effects, music) for NVIDIA DGX Spark,
ASUS Ascent GX10 and other GB10 systems.

## Description

A GB10 system generates images, videos, 3D assets for games and more, triggered remotely from a client machine.

1. **Server (GB10):** clone this repo, build the Docker image, start the container.
2. **Server (GB10):** install the tools you want to use (their Python environment and model weights).
3. **Client (your workstation):** install the client, submit jobs and receive the generated assets.

Clients talk to the server via REST API, MCP or the Claude Code plugin (skills). The models are chosen mainly
for their free licenses.

![Architecture: GitHub repository, client with Claude Code plugin and MCP server, GB10 system with Docker container](docs/architecture.png)

The server's [dashboard](#dashboard) shows GPU, memory and tool state and an event log of the jobs:

![Dashboard: GPU utilization, unified memory, CPU, swap and disk, the installed tools with their memory and jobs, and the event log](docs/dashboard.png)

## Models

| Tool | Model | Task | License | Weights | Client |
|---|---|---|---|---|---|
| `qwen-image` | [Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) with the 4-step [Lightning LoRA](https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning) | text to image, also legible text and photorealism | Apache-2.0 | ~59 GB | `gb10-assets image` |
| `qwen-image-edit` | [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) with the 4-step [Lightning LoRA](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning) | edit 1-3 images with an instruction | Apache-2.0 | ~59 GB | `gb10-assets edit` |
| `qwen-tts` | [Qwen3-TTS 1.7B VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) and [Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | speech with a voice designed from a description or cloned from a recording; de, en, es, fr, it, ja, ko, pt, ru, zh | Apache-2.0 | ~9 GB | `gb10-assets voice`, `speak` |
| `confucius-tts` | [Confucius4-TTS](https://huggingface.co/netease-youdao/Confucius4-TTS) | cross-lingual voice cloning (e.g. a German voice speaking Thai); 14 languages incl. th, vi, id, ms | Apache-2.0 | ~6 GB | `gb10-assets speak-multilingual` |
| `moss-sfx` | [MOSS-SoundEffect v2.0](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0) | sound effects and ambience from an English or Chinese prompt, 48 kHz mono, up to 30 s; every clip takes ~37 s, whatever its length | Apache-2.0 | ~11 GB | `gb10-assets sfx` |
| `ltx-video` | [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) 22B distilled, NVFP4 | video with sound from text or keyframe images, video for an audio track, motion from a control video (depth, edges, pose; Union Control IC-LoRA), retake of a time range | [LTX-2.x Community](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x)¹ | ~50 GB | `gb10-assets video`, `audio-to-video`, `control-video`, `retake` |
| `pixal3d` | [Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) (on TRELLIS.2), run by [ComfyUI](https://github.com/Comfy-Org/ComfyUI) with Comfy-Org's template "Pixal3D & TRELLIS.2: Image to Model" | one image to a textured 3D model: GLB with PBR maps (base color, metallic, roughness, normal, occlusion); `--left/--back/--right`: further views (Pixal3D multi-view); `--model trellis2`: the template's TRELLIS.2 path | MIT² | ~19 GB | `gb10-assets 3d` |
| `birefnet` | [BiRefNet-matting](https://huggingface.co/ZhengPeng7/BiRefNet-matting), run by [ComfyUI](https://github.com/Comfy-Org/ComfyUI) | remove the background: PNG with soft alpha (hair, fur, motion blur) at the image's full resolution, optionally the mask | MIT² | ~0.9 GB | `gb10-assets cutout` |
| `tapnet` | [TAPNet BootsTAPIR](https://github.com/google-deepmind/tapnet) (Google DeepMind) | track points through video frames, also through short occlusions: root motion of walk cycles (sprite-animation skill) | Apache-2.0 | ~0.2 GB | `gb10-assets track` |
| `blender` | [Blender](https://www.blender.org) 5.2 as a Python module (bpy), Cycles and EEVEE on the GPU | Python scripts on 3D models: bundled ones for rigging and animating figures, texture and eye fixes, previews, depth videos and videos of talking figures, or own code | GPL-3.0³ | none (1.9 GB installed) | `gb10-assets blender` |

¹ Not an open-source license: free, also commercially, for companies under $10M annual revenue; the model is
gated, so downloading it needs `HF_TOKEN` and the license accepted on its Hugging Face page.

² Pixal3D, TRELLIS.2, BiRefNet and MoGe are MIT; the DINOv3 image encoder it uses is under Meta's
[DINOv3 License](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m). ComfyUI (GPL-3.0) is
downloaded at installation and runs as a separate process; its native 3D nodes need none of the
non-commercial NVIDIA libraries (nvdiffrast, nvdiffrec) of the original TRELLIS.2 code. The workflow of
`pixal3d` is Comfy-Org's template from [workflow_templates](https://github.com/Comfy-Org/workflow_templates)
(MIT, [tools/pixal3d/workflow.LICENSE](tools/pixal3d/workflow.LICENSE)).

³ There is no bpy for Linux ARM64 on PyPI: the first installation builds Blender from source (about 15 minutes
and 10 GB of temporary space; later installations reuse the built wheel). It runs in its own worker process.
Jobs of this tool may run their own Python code, see [Blender code](#blender-code).

The server keeps one model in memory at a time and switches when a job for another tool arrives.

**Video length:** `ltx-video` needs about 51 GB plus memory that grows with width x height x frames, so the
size limits the length (measured on a GB10 with 128 GB): 1536x1024 6 s, 1280x832 9 s, 1024x704 13 s, 1024x576
16 s, 768x512 20 s at 24 fps. Without a size the server picks one that fits; an explicit size with a too long
duration is rejected at submission.

## Commands and skills

Every job runs one server tool from the [Models](#models) table. The command line client and the MCP server (and
with it the Claude Code plugin) offer the same jobs:

| Job | Command line (`gb10-assets ...`) | MCP tool | Server tool |
|---|---|---|---|
| text to image, also with a reference image | `image` | `generate_image` | `qwen-image` |
| edit 1-3 images with an instruction, img2img, inpainting | `edit` | `edit_image` | `qwen-image-edit` |
| design a voice from a description | `voice` | `design_voice` | `qwen-tts` |
| speak lines with a cloned voice | `speak` | `speak` | `qwen-tts` |
| saved voices for `speak --voice` and the audio studio: list, save, delete | `voices` [`save` \| `delete`] | `list_voices`, `save_voice` | |
| cloned voice in other languages (Thai, Vietnamese, ...) | `speak-multilingual` | `speak_multilingual` | `confucius-tts` |
| sound effects and ambience | `sfx` | `generate_sound` | `moss-sfx` |
| video with sound from text or keyframes | `video` | `generate_video` | `ltx-video` |
| video whose motion follows a depth, edge or pose video | `control-video` | `control_video` | `ltx-video` |
| video for an audio track (singing, talking) | `audio-to-video` | `audio_to_video` | `ltx-video` |
| regenerate a time range of a video | `retake` | `retake_video` | `ltx-video` |
| image to textured 3D model (GLB) | `3d` | `image_to_3d` | `pixal3d` |
| remove the background (PNG with alpha) | `cutout` | `remove_background` | `birefnet` |
| track points through video frames | `track` | `track_points` | `tapnet` |
| Blender script on files: bundled (below) or own code | `blender` | `blender` | `blender` |
| state of a job / download its results / cancel it | `status` / `fetch` / `cancel` | `job_status` / `fetch_result` / `cancel_job` | |
| log of a failed job | `log` | | |
| server version and queue | `health` | | |
| switch the server's host on (smart plug) | `power-on` | `power_on` | |

`gb10-assets mcp` runs the MCP server, `gb10-assets server` the HTTP server on the GB10 system. Examples with
options: [Client installation](#client-installation); all options: `gb10-assets COMMAND --help`.

Bundled Blender scripts (`--script NAME`; `gb10-assets blender --list` prints their usage):

| Script | Does |
|---|---|
| `glb_post` | turn a generated model to face the front (`--yaw`) or level its base (`--level`), stand it on the ground, centre and scale it, brighten it for unlit viewers, shrink its textures |
| `preview` | render the model from several sides (EEVEE) into one image, also a frame of an animation |
| `rig_biped` | two-legged rig (IK legs) with animations Idle, Walk |
| `rig_quadruped` | four-legged rig with animations Idle, Nod, Talk, Walk |
| `rig_hop` | 3-bone hop rig for any figure, animations Idle, Walk |
| `tex_adjust` | recolor the texture, also only in a 3D region; remove metal |
| `tex_hair` | paint hair strands into the texture |
| `tex_eyes` | find painted eyes in the texture and paint them anew |
| `tex_eyecover` / `eye_geo` | paint over painted eyes / insert eyes as geometry |
| `tex_bump` | bump map from the texture's fine contours, for rendering with another material |
| `uv_rescale` | give a part (the head) a larger share of the texture: UV islands scaled, packed anew, every map carried over |
| `depth_video` | an animation as a depth video, the control video for `control-video` |
| `talk_video` | video of a `rig_quadruped` figure speaking a recording |

The plugin's skills tell Claude how to combine the tools for a task; Claude picks them by itself, or ask for one
by name:

| Skill | For | Uses |
|---|---|---|
| `images` | pictures for games: scenes, characters, items, icons, UI, textures, variants, edits, cutouts | `generate_image`, `edit_image`, `remove_background` |
| `video` | clips with sound: from text, a start image or keyframes, for a voice or song, with the motion of a control video, fixing a segment; colors matched to the keyframes afterwards (bundled `colormatch.py`) | `generate_video`, `audio_to_video`, `control_video`, `retake_video` |
| `voice-lines` | one consistent character voice for many lines, also in several languages | `design_voice`, `speak`, `speak_multilingual` |
| `sounds` | sound effects and ambience: one-shot variants, seamless loops, trimming, export (bundled `sounds.py`) | `generate_sound` |
| `sprite-animation` | animated 2D sprites: walk cycles, turns, idle, root motion, sprite sheets and SpriteFrames for Godot (bundled `sprites.py`) | `generate_image`, `edit_image`, `remove_background`, `generate_video`, `track_points` |
| `game-figure` | a textured, rigged and animated 3D figure (GLB) from a description or image, and videos of it moving | `generate_image`, `edit_image`, `image_to_3d`, `blender`, `control_video` |
| `texture-refine` | a sharper, more detailed texture on an existing model, above all a human face and hair; more texture space for the head (bundled `texrefine.py`) | `edit_image`, `remove_background`, `blender` (`uv_rescale`) |
| `blender` | anything else in Blender: inspect, measure, convert, repair, rig, render | `blender` |
| `gb10-setup` | connection problems, server state, the log of a failed job | `job_status`, `health`, `log` |

## Server installation (GB10)

### Prerequisites

Docker with the Compose plugin and the NVIDIA Container Toolkit (both preinstalled on DGX OS). The image is
built for `linux/arm64` with CUDA 13 and contains the server and the tool definitions (about 1.2 GB). The tools
themselves, each with its own Python environment and model weights, are installed one by one into a host
directory that is mounted into the container (see [Tools](#tools)).

### Steps

```sh
# 1. clone the repo
git clone https://github.com/StefanMenne/gb10-assets.git && cd gb10-assets

# 2. create the configuration .env (with a random token) and the installed/ and jobs/ directories
scripts/docker.sh init                  # or without authentication: scripts/docker.sh init_without_token

# 3. build the image (about a minute)
scripts/docker.sh build

# 4. start the server (port 8750, restarts automatically after a reboot)
scripts/docker.sh up

# 5. install the first tool: Qwen-Image-2512, about 60 GB with its environment; --all installs every tool
#    (sizes under Models, ltx-video needs HF_TOKEN in .env, see Tools)
scripts/docker.sh install qwen-image
```

Then check from any machine in the network:

```sh
curl http://<gb10-host>:8750/health
# {"status":"ok","api_version":1,"version":"0.1.0","running":null,"queued":0,"worker":null}
```

### Dashboard

`http://<gb10-host>:8750/dashboard` in any browser shows what the GB10 is doing, refreshed every 2 seconds:

- **System:** GPU utilization, temperature, power and clock (NVML), unified memory split into the worker, other
  processes, page cache and free memory, CPU, swap and disk space, as charts over the last hour. A band under the
  memory chart shows which tool's weights were loaded when.
- **Tools:** one row per tool with its state (running, loading, loaded, queued), the memory of its worker
  (process and GPU memory), how much of its weights is still in the page cache (a reload from there takes
  seconds instead of minutes), the last load time, the jobs of the last 24 hours and the last job.
- **Event log:** job start and end, loading and releasing of weights, with the job parameters when
  `DASHBOARD_DETAILS=1` (prompts cut to 160 characters, own Blender code only as its length). It is kept in
  `jobs/events.jsonl`.
- **Job previews** (only with `DASHBOARD_DETAILS=1`): a click on a job row opens its full parameters and
  previews of its input and output images (WebP, at most 640 px), while it runs with the outputs so far and the
  progress of the current step bar ("step 6/13 · 9.7 s/step · 1 min 8 s left"). "open the running job" does this
  for each new job. The previews stay in `jobs/previews/` after the client has fetched and deleted the job; above
  200 MB in all, those of the oldest jobs are deleted.

The dashboard needs no token to view; everyone who can reach the port can open it. The job previews ask for
`GB10_ASSETS_TOKEN` once.

**Image studio:** `http://<gb10-host>:8750/create` (linked in the dashboard header) generates images with
qwen-image or edits them with qwen-image-edit in the browser: prompt, size, variants, seed, input images by
drag and drop or paste, a download button per result, and "Edit this" to edit a result further. It submits normal
jobs through the API and asks for `GB10_ASSETS_TOKEN` once. The results stay in the browser tab; the server
deletes each job as soon as the page has its images.

**Video studio:** `http://<gb10-host>:8750/video` (also linked in the header) does the same for ltx-video: text or
keyframes to video, audio to video, motion from a control video (depth, edges, pose), and retakes of a time range.
It shows what fits the memory for a size and length before submitting, plays the results, and takes "Retake this"
or the frame shown in the player ("Frame → keyframe", e.g. the last one to continue a clip) back into the form.

**Audio studio:** `http://<gb10-host>:8750/audio` (also linked in the header) speaks a text with qwen-tts, typed
or loaded from a text file (.txt, .md), in a voice designed from a description or cloned from a recording plus its
transcript. Long texts, up to 100,000 characters (~2 h of speech), are split at sentence ends and joined into one
WAV file; a designed voice stays the same over the whole text. "Use as voice" turns a short result into the
recording for cloning, so one voice can read many texts.

**Saved voices:** "Save as voice" on a short result (or "Save this voice" for a recording and its transcript)
stores the voice on the server under a name; afterwards it is picked under "Saved voice" in the studio, given as
`speak --voice NAME` or `speak(voice=...)`, and always sounds the same. They live in `JOBS_DIR/voices/<name>/`
(recording plus `voice.json`), are not deleted with old jobs, and belong in a backup.

**Unload:** a button in the dashboard header stops the idle worker and frees its memory at once, for example
when another program needs it before `WORKER_IDLE_S` runs out.

**Shutdown:** after `scripts/docker.sh install-shutdown` the dashboard also shows a button that shuts the GB10
down and a checkbox to shut it down after a set number of minutes without a running or queued job (the setting
is kept in `jobs/shutdown.json`). Both ask for `GB10_ASSETS_TOKEN` once (the browser keeps it), unless the
server runs without a token. The server in the container has no rights on the host: it only creates
`jobs/.shutdown`, and a systemd path unit installed by `install-shutdown` (with `sudo`, once) deletes the file
and runs `systemctl poweroff`. Anyone who can write to `JOBS_DIR`, which includes own Blender code, can
therefore shut down the host.

**Switching on:** with the host on a smart plug, clients can switch it on again after a shutdown. The host
must start when its power returns (in the BIOS/UEFI: power on after AC power loss). Set the plug up once on the
GB10 system:

```sh
scripts/docker.sh power-on shelly shelly1      # Shelly plug at http://shelly1 (Gen1 to Gen3; /1 for relay 1)
scripts/docker.sh power-on url http://plug/on  # any other plug: a URL to GET
scripts/docker.sh power-on                     # show and check the setting; `power-on off` removes it
```

It writes `POWER_ON` into `.env` and restarts the server. Every client that reaches the server fetches the
command (`GET /power-on`) and keeps it in `~/.config/gb10-assets/power-on.json`; `gb10-assets power-on` (or the
plugin's `power_on` tool) then switches the host on and waits until the server answers, about 1-2 minutes. Let the
plug cut the power after a shutdown, for example with a script on the Shelly that switches off below 2 W; a plug
that is still on while the host is off is switched off for 10 seconds and on again.

## Client installation

The client needs two values from the server:

| Variable | Example | Where from |
|---|---|---|
| `GB10_ASSETS_URL` | `http://192.168.178.20:8750` | address of the GB10 system and `GB10_ASSETS_PORT` |
| `GB10_ASSETS_TOKEN` | `34fa…` (64 characters) | `GB10_ASSETS_TOKEN` in the server's `.env`; not needed with `init_without_token` |

Install the client with [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`),
no clone needed:

```sh
uv tool install "gb10-assets[client] @ git+https://github.com/StefanMenne/gb10-assets"
```

Store URL and token once, so every new terminal has them (see [Token](#token)):

```sh
mkdir -p ~/.config/gb10-assets
TOKEN=$(ssh <user>@<gb10-host> "grep ^GB10_ASSETS_TOKEN= ~/gb10-assets/.env | cut -d= -f2")
cat > ~/.config/gb10-assets/env <<EOF
export GB10_ASSETS_URL=http://<gb10-host>:8750
export GB10_ASSETS_TOKEN=$TOKEN
EOF
chmod 600 ~/.config/gb10-assets/env
echo '[ -f ~/.config/gb10-assets/env ] && . ~/.config/gb10-assets/env' >> ~/.bashrc
. ~/.config/gb10-assets/env
```

Create the first image:

```sh
gb10-assets image "a red fox in a snowy forest, golden hour" -o ~/gb10-images
```

The command waits for the result and prints the paths of the PNG files. The first job takes longer because the
model is loaded first. More options:

```sh
gb10-assets image "isometric pixel art castle" -n 4 --seed 42 -W 1024 -H 768 -o ~/gb10-images   # 4 variants
gb10-assets image "the same character, waving" -i ref.png -o ~/gb10-images                     # reference image
gb10-assets edit "replace the background with a beach at sunset" -i photo.png -o ~/gb10-images   # edit an image
gb10-assets edit "the cat from image 1 sits on the sofa from image 2" -i cat.png -i sofa.png -o ~/gb10-images
gb10-assets edit "make it look hand-painted" -i render.png --denoise 0.5 -o ~/gb10-images            # img2img
gb10-assets edit "a small cactus in a clay pot" -i photo.png --mask mask.png --mask-grow 8 -o ~/gb10-images  # inpaint
gb10-assets voice "warm female voice, about 40, calm, slow pace" "Hallo, schön dass du da bist." -l de -o ~/gb10-voices
gb10-assets speak "Willkommen im Spiel!" "Bis bald." -r voice.wav -T voice.txt -l de -o ~/gb10-voices  # cloned voice
gb10-assets speak -f kapitel1.txt -r voice.wav -T voice.txt -l de -o ~/gb10-voices  # long text file, one wav
gb10-assets speak-multilingual "สวัสดีครับ ยินดีต้อนรับ" -r voice.wav -l th -o ~/gb10-voices      # German voice, Thai text
gb10-assets sfx "a heavy wooden door creaks open, then slams shut" "rain on a tin roof" -d 5 -o ~/gb10-sfx
gb10-assets video "a red fox trots through deep snow, the camera follows it, wind howls" -o ~/gb10-videos
gb10-assets video "the knight turns and walks away" -i knight.png -d 6 -o ~/gb10-videos         # image to video
gb10-assets video "the flower blooms" -i bud.png -i bloom.png -d 4 -o ~/gb10-videos              # first + last frame
gb10-assets video "the fox walks in place" -i fox.png -i fox.png -d 3 --frames -o ~/gb10-videos # + lossless PNGs
gb10-assets audio-to-video "a woman sings into a microphone on stage" -a song.wav -i singer.png -o ~/gb10-videos
gb10-assets retake clip.mp4 "the fox jumps over a log" --start 2 --end 4 -o ~/gb10-videos       # edit a segment
gb10-assets control-video "a plush rabbit in a studio" -c depth.mp4 -i rabbit.png -o ~/gb10-videos # motion of depth.mp4
gb10-assets 3d chair.png -o ~/gb10-3d                                                          # image to GLB
gb10-assets 3d chair.png --faces 50000 --texture 2048 -o ~/gb10-3d                             # game-ready
gb10-assets 3d front.png --left left.png --back back.png --right right.png -o ~/gb10-3d        # several views
gb10-assets cutout fox.png knight.jpg -o ~/gb10-images                                          # transparent background
gb10-assets track frames/ -q queries.json -o ~/gb10-track                                       # point tracks (sprites.py queries)
gb10-assets blender fox.glb --script rig_hop -o ~/gb10-3d -- fox.glb fox_rigged.glb               # animated GLB
gb10-assets blender fox_rigged.glb --script preview -o ~/gb10-3d -- fox_rigged.glb fox.png --action Walk
gb10-assets blender model.glb --code measure.py -o ~/gb10-3d -- model.glb                       # own bpy script
gb10-assets blender --list                                                                     # bundled scripts
gb10-assets health                                                                             # server state
gb10-assets power-on                                                                           # switch the host on
gb10-assets log <job-id>                                                                       # log of a failed job
```

`edit` options for the base model and for refining an image in place: `--denoise` below 1 starts from image 1
(img2img), `--mask` repaints only the white part. Both keep image 1's exact size, whose sides must then be
multiples of 16 (otherwise the job fails). `--no-lightning` uses the base model (40 steps, CFG 4, `--negative`),
about 17x slower (1 MP: ~5.5 min instead of ~19 s). The server keeps one of the two variants loaded, and
switching between them reloads the model (~30 s). The model works at about 1 MP; above 1.3 MP the job prints a
warning, because quality can drop and the time grows at least with the pixel count. Every variant also gets a
`params_<seed>.json` with all effective values and the SHA-256 of the inputs.
Every input image is encoded at about 1 MP, whatever its file size, and adds to each step's work (three inputs:
~2.4x the time of one); leave out inputs that add nothing, such as a depth map of image 1.

Without installing anything, plain `curl` works too:

```sh
H="Authorization: Bearer $GB10_ASSETS_TOKEN"
curl -s -H "$H" "$GB10_ASSETS_URL/jobs" \
  -F 'request={"tool":"qwen-image","params":{"prompt":"a red fox in a snowy forest","count":2}}'   # returns "id"
curl -s -H "$H" "$GB10_ASSETS_URL/jobs/<id>"                                    # "state", "outputs" when done
curl -s -H "$H" -o fox.png "$GB10_ASSETS_URL/jobs/<id>/files/<output-name>.png"
```

### Claude Code plugin

The plugin gives Claude Code all tools as MCP tools (`generate_image`, `image_to_3d`, `blender`, ...) plus skills
for animated 3D game figures, refining the texture of a 3D model, 2D sprite animations, voice lines, sound
effects and troubleshooting. It needs only [uv](https://docs.astral.sh/uv/); the MCP server is started with `uvx`
from this repo, so the client installation above is optional. In Claude Code:

```
/plugin install gb10-assets --marketplace StefanMenne/gb10-assets
```

On older versions: `/plugin marketplace add StefanMenne/gb10-assets`, then `/plugin install gb10-assets@gb10-assets`.
The installation asks for the server URL and the token (stored as a secret; leave it empty with
`init_without_token`); change them later with `claude plugin configure gb10-assets`. Restart Claude Code, then
`/mcp` shows the `gb10-assets` server. Ask for example "make an animated low-poly fox for my game".

## Token

The server is reachable from every device in the network. The token is its password: every request except
`/health` has to send it as `Authorization: Bearer <token>`, otherwise the server answers `401`. Without it,
any device in the network could use the GPU, download your results or delete jobs.

The token lives in the `.env` file in the repo directory on the GB10 system (`~/gb10-assets/.env`), not in the
container and not in the image. `scripts/docker.sh init` generates it; if `.env` already exists, it asks before
overwriting it and keeps the old file as `.env.bak`. `build`, `up` and restarts never change it. Docker Compose
passes it to the container as an environment variable on every start. Each client needs a copy of it (see [Client
installation](#client-installation)).

**New token** (for example if it leaked); then update the clients:

```sh
sed -i "s/^GB10_ASSETS_TOKEN=.*/GB10_ASSETS_TOKEN=$(openssl rand -hex 32)/" .env
scripts/docker.sh up
```

**Without authentication:** `GB10_ASSETS_TOKEN=none` in `.env` (what `scripts/docker.sh init_without_token` writes
after a security confirmation) turns the check off: the server accepts every request, with or without a token, and
logs a warning at startup. Clients then need only `GB10_ASSETS_URL`. Use this only in a trusted network and never
forward the port to the internet.

### Blender code

The `blender` tool runs Python code sent with a job (`--code`, MCP `code`). That code runs in the container, as
`GB10_UID`, with the GPU, network access and write access to `INSTALL_DIR` and `JOBS_DIR`; it cannot reach the
rest of the host. So whoever has the token can run code there, not only call models. Two settings limit this:

- `HF_TOKEN` never reaches the running server: only `scripts/docker.sh install|update` hand it to their own
  short-lived container, so job code cannot read it.
- `BLENDER_CODE=0` in `.env` allows only the bundled scripts (`--script`, fixed code that takes arguments);
  own code is refused with `403`. Use it whenever devices you do not trust can reach the server, and always with
  `GB10_ASSETS_TOKEN=none`.

## Configuration (`.env`)

`scripts/docker.sh init` copies [`.env.example`](.env.example) to `.env`. `.env` is not committed because it holds
the token. Docker Compose reads it automatically; after editing, run `scripts/docker.sh up` to apply the changes.

| Variable | Default | Meaning |
|---|---|---|
| `GB10_ASSETS_TOKEN` | generated by `init` | bearer token for all API calls, at least 16 characters; `none` disables authentication |
| `INSTALL_DIR` | `./installed` | host directory with the installed tools (environments and model weights), mounted at `/installed` |
| `JOBS_DIR` | `./jobs` | host directory for job inputs and results, mounted at `/jobs` |
| `GB10_ASSETS_PORT` | `8750` | host port of the server |
| `GB10_ASSETS_IMAGE`, `GB10_ASSETS_TAG` | `stefanmenne/gb10-assets`, `latest` | name of the built image |
| `GB10_UID`, `GB10_GID` | your user (`init`) | the container runs as this user, so the files in `INSTALL_DIR` and `JOBS_DIR` belong to you |
| `HF_TOKEN` | empty | Hugging Face token, only needed for gated models; used by `install`/`update` only |
| `BLENDER_CODE` | `1` | `0`: the `blender` tool runs only its bundled scripts, no code sent with a job ([Blender code](#blender-code)) |
| `DASHBOARD_DETAILS` | `0` | `1`: the [dashboard](#dashboard) event log shows the job parameters (prompts cut to 160 characters) |
| `WORKER_IDLE_S`, `MEMORY_WAIT_S`, `WORKER_READY_S`, `JOB_TTL_H` | see `.env.example` | queue tuning |

**Tools in another directory**, for example on a second disk: set `INSTALL_DIR=/data/gb10-tools` in `.env`.
Absolute paths, `~/...` and paths relative to the repo directory work. Compose mounts that directory, and
`scripts/install.sh` installs into it as well. A variable set in the shell overrides `.env`.

## Server commands

| `scripts/docker.sh ...` | Does |
|---|---|
| `init` | create `.env` with a random token and the `INSTALL_DIR`/`JOBS_DIR` directories; asks before overwriting an existing `.env` (backup: `.env.bak`) |
| `init_without_token` | the same with `GB10_ASSETS_TOKEN=none` (no authentication), after a security confirmation |
| `build` | build the image, tagged `:latest` and `:<version>` from `pyproject.toml` |
| `up` / `down` / `logs` | start in the background, stop, follow the log |
| `install TOOL ...` / `install --all` | install tools: environment and model weights, see [Tools](#tools) |
| `update` | reinstall the installed tools whose definition changed, after `build` |
| `uninstall TOOL ...` | delete a tool's directory (environment and weights), after a confirmation |
| `status` (`list`) | container state, server version, queue and dashboard address, then all tools and their state: installed, outdated, incomplete, not installed |
| `power-on [shelly HOST \| url URL \| off]` | set up how clients switch the host on (a smart plug), see [Dashboard](#dashboard); without arguments shows and checks it |
| `install-shutdown` / `uninstall-shutdown` | install or remove the systemd units that let the [dashboard](#dashboard) shut down the host (uses `sudo`) |

The script wraps plain Docker Compose: `docker compose build`, `docker compose up -d` and so on work too.

The image holds only the code of this repo and the server's Python environment. Everything a tool brings
along, from torch to model code such as LTX-2 (LTX-2.x Community License) and the weights, is downloaded on
each GB10 system by `install`.

## Versioning

A version `MAJOR.MINOR.PATCH` is the same for the server, the client and the Claude Code plugin, and is tagged
`v<version>` in git. The major version is a reproducibility promise: within it, the same tool, parameters and
seed give the same result.

| Bump | When |
|---|---|
| major | a tool gives another result for the same request and seed (new model weights, ComfyUI, torch or other pinned dependency, changed defaults or processing), or the API changes incompatibly |
| minor | new tools, new optional parameters whose default keeps the old result, new client features |
| patch | fixes, documentation, dashboard: nothing that changes a result |

A tool with a new model or dependency can also be added next to the old one (a new tool or an option),
which keeps the old results reproducible and is only a minor release. Each job reports the server version
that ran it (`version` in `gb10-assets status <job>`); jobs without a seed get a random one, which is part of
the output file names (`image_<seed>.png`). Results are reproducible on GB10 with the same NVIDIA driver; the
driver is not part of the image.

## Updating

```sh
git pull && scripts/docker.sh build && scripts/docker.sh update && scripts/docker.sh up
uv tool upgrade gb10-assets                                    # on the client
```

`update` reinstalls only the tools whose dependencies or weights changed; the server refuses jobs for a tool
whose installation does not match its definition and names the command to run. Client and server check that
they speak the same API version; update both to the same release.

**From a version with `models/`:** the weights move into the tool directories without downloading them again,
`for t in models/*/; do t=$(basename "$t"); mkdir -p installed/$t; mv models/$t installed/$t/weights; done`,
then replace `MODELS_DIR` with `INSTALL_DIR=./installed` in `.env` and run `scripts/docker.sh install --all`.

## Tools

```sh
scripts/docker.sh install qwen-image ltx-video    # inside the container; --all: every tool
scripts/install.sh qwen-image                     # the same directly on the host (needs uv)
scripts/docker.sh status                          # server state and what is installed
```

Each tool gets a directory in `INSTALL_DIR`:

```
installed/
├── uv-cache/          shared uv cache; the environments hardlink their files from it, so packages that several
│                      tools use (torch, CUDA libraries) take space once
├── qwen-image/
│   ├── env/           Python environment (uv sync of tools/qwen-image)
│   ├── weights/       model weights (tools/qwen-image/download.sh)
│   └── .installed     fingerprint of the tool definition this installation matches
├── ltx-video/
│   ├── env/
│   ├── build/         compiled NVFP4 kernels (tools/ltx-video/post_install.sh), reused by reinstallations
│   └── weights/
└── blender/
    ├── env/
    └── build/         the bpy wheel built from source (tools/blender/post_install.sh); while it is being
                       built also the sources, which stay after a failed build so that a retry continues
```

Installing is idempotent: running it again only fetches what is missing or changed. While a worker of the tool
runs, an installation waits for it, and the server starts no worker during an installation. Deleting
`uv-cache/` only costs downloads, deleting a tool directory uninstalls the tool.

Gated models need `HF_TOKEN`: accept the license on the model page (currently only
[LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5)), create a read token at
<https://huggingface.co/settings/tokens> and set `HF_TOKEN=...` in `.env`.

## Development

```sh
uv run --frozen --group dev pytest
```

Without Docker, the server runs from the repo: `scripts/install.sh <tool>` (needs uv, gcc and g++; `ltx-video`
also git; `blender` also gcc-14, git-lfs and the EGL headers, see the Dockerfile), then `GB10_ASSETS_TOKEN=... uv run --extra server gb10-assets server`. It reads its settings from environment
variables only (not from `.env`); see `src/gb10_assets/server/config.py`.
