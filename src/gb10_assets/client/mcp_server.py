"""MCP server over stdio, started by Claude Code as a child process (see plugin/.mcp.json).

Long jobs follow submit -> job_id -> job_status -> fetch_result. Generating tools return immediately with a
job id; fetch_result blocks only as long as its ``wait`` argument allows.
"""
from __future__ import annotations

import functools
import sys
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from .. import __version__
from ..shared.schemas import BLENDER_SCRIPTS, JobInfo, JobState
from . import power
from .http_client import ApiError, Client, Unreachable, VersionMismatch, track_params

MAX_WAIT_S = 600
LOG_LINES = 60  # blender: end of the job log returned with the files (the script's print output)

INSTRUCTIONS = """Generates media assets on a self-hosted NVIDIA GB10 server.
Generating tools only queue a job and return a job_id. Then call fetch_result(job_id, target_dir, wait=...)
to download the results; with wait=0 it returns the current state without blocking. A client may move a long
fetch_result call to the background and report its completion later: then tell the user the job is running and
end the turn instead of polling, and never start a second fetch_result for the same job. The server runs one GPU
job at a time and loads the model per job, so request all variants in one call (count) instead of many calls.
Images: generate_image (Qwen-Image-2512: text to image, legible text, photorealism), edit_image
(Qwen-Image-Edit: edit, restyle or combine images). Look at generated images with the Read tool before using them.
Speech: design_voice creates a voice from a description, speak clones a voice for de/en and 8 more languages,
speak_multilingual clones a voice into languages such as Thai, even from a reference in another language.
Video (with sound): generate_video from text and keyframe images, audio_to_video for a given soundtrack,
retake_video to regenerate a time range of a video. A video job takes minutes; look at the .jpg frames.
3D: image_to_3d turns one image of an object into a textured GLB (several minutes); look at the .png render.
retexture_model paints a new texture for a GLB from a prompt (keeps mesh, UVs and rig).
Blender: blender runs bundled scripts or own bpy code on files (rigging, animation, texture fixes, renders).
Tracking: track_points follows points through video frames (root motion of walk cycles, see the
sprite-animation skill).
Power: when the server is not reachable because its host is off, power_on switches it on (if the server was set
up for it and reached once before) and waits until it answers; then call the tool again."""

BLENDER_DESCRIPTION = """Run a Python script in Blender 5.2 (bpy, headless, GPU: Cycles on CUDA, EEVEE) on the server.
Give either `script` (bundled, below) or `code` (own Python), plus `args` like a command line (sys.argv[1:]) and
the input `files`. The script runs in a directory holding the input files under their names (refer to inputs in
args by the local path or the file name) and writes its results there under NEW names; all new files are
returned. Own code must write at least one file, otherwise the job fails ("wrote no files"); print() alone is
not enough. print() output is in the job log (log_tail). Usage of a bundled script: its main options are in its
line below; args ["--help"] (no files needed) lists all of them: the job returns no files, only the help in "log".
A script fails with its usage text on wrong arguments.

Bundled scripts:
{scripts}

Animated game figures: image_to_3d (max_faces 10000-50000) -> glb_post -> optionally tex_adjust (generated
textures are oversaturated, sometimes all metal: --metal 0; backs are invented: --whiten), tex_eyes/eye_geo ->
rig_quadruped / rig_biped / rig_hop -> preview with --action Walk --frame N to check poses. Look at every
preview with the Read tool. Conventions: Blender Z up and front = -Y; glTF Y up and front = +Z; the rigs expect
glb_post output (bottom at z=0, looking to -Y; --yaw turns it). The rig landmarks are fractions of the bounding
box; for a new animal measure it first with own code (vertices in z/y slices: legs = clusters near the ground,
head at the front), write a template with --dump-landmarks out.json, adapt it and pass it as an input file.
rig_hop needs no landmarks and works for any shape. talk_video needs the --save-blend file of rig_quadruped.

Own code: bpy, bmesh, mathutils, numpy, scipy, trimesh, PIL and the bundled modules (import texlib) are
available; Blender starts from an empty scene. Imported objects can carry a transform (a glTF import often
leaves a rotation on the object): measure in world space (obj.matrix_world @ v.co) or apply the transforms
first. A failed job reports its error and the end of its log in the fetch_result error. For Cycles on the GPU set
bpy.context.preferences.addons["cycles"].preferences.compute_device_type = "CUDA", call get_devices(), enable
the devices and set scene.cycles.device = "GPU". The server may disable own code (BLENDER_CODE=0, 403).
Returns a job_id; fetch with fetch_result."""


class Adapter:
    def __init__(self, client: Client | None = None):
        self._client = client
        self._checked = False

    @property
    def client(self) -> Client:
        if self._client is None:
            self._client = Client()
        if not self._checked:
            self._client.check_version()
            self._checked = True
            power.remember(self._client)
        return self._client

    def startup_check(self) -> None:
        """Fail hard on missing configuration or a version mismatch; an unreachable server is only a warning
        (the check is retried on the first tool call). The check is quick: Claude Code drops an MCP server that
        does not start in time for the whole session, so a host that is off must not delay the start."""
        if self._client is None:
            self._client = Client()
        try:
            h = self._client.check_version(quick=True)
            self._checked = True
            power.remember(self._client)
            print(f"[gb10-assets] connected to {self._client.url}, server {h.version}, API v{h.api_version}",
                  file=sys.stderr)
        except VersionMismatch:
            raise
        except ApiError as e:
            print(f"[gb10-assets] warning: {e}", file=sys.stderr)


def submitted(info: JobInfo) -> dict:
    return {"job_id": info.id, "state": info.state.value, "queue_position": info.queue_position,
            "next": f"fetch_result(job_id='{info.id}', target_dir=..., wait=...)"}


def build(adapter: Adapter | None = None) -> MCPServer:
    adapter = adapter or Adapter()
    mcp = MCPServer("gb10-assets", instructions=INSTRUCTIONS, version=__version__)

    def tool(**kwargs):
        """mcp.tool() that passes the text of every error on to the model. The SDK shows only the text of a
        ToolError and reduces anything else to "Error executing tool <name>", which would hide the cause of
        a failed job (error and log tail), a missing input file or an unreachable server."""
        register = mcp.tool(**kwargs)

        def decorate(fn):
            @functools.wraps(fn)
            def wrapper(*args, **kw):
                try:
                    return fn(*args, **kw)
                except ToolError:
                    raise
                except Unreachable as e:
                    hint = ""
                    if adapter._client is not None and power.stored(adapter._client.url):
                        hint = " The host may be off: power_on switches it on, then call this tool again."
                    raise ToolError(str(e) + hint) from e
                except ApiError as e:
                    raise ToolError(str(e)) from e
                except Exception as e:
                    raise ToolError(f"{type(e).__name__}: {e}") from e
            return register(wrapper)
        return decorate

    @tool()
    def generate_image(
        prompt: Annotated[str, Field(description=(
            "Detailed English or Chinese prompt; put text to render in quotes, e.g. 'a cafe sign reading \"OPEN\"'"))],
        width: Annotated[int, Field(description="Multiple of 16, 256-2048; native sizes 1328x1328, 1664x928, "
                                                "928x1664, 1472x1104, 1104x1472")] = 1328,
        height: Annotated[int, Field(description="Multiple of 16, 256-2048")] = 1328,
        seed: Annotated[int | None, Field(description="Start seed; variants use seed..seed+count-1")] = None,
        count: Annotated[int, Field(description="Number of variants in this job (1-16); a sheet.png is added if > 1")] = 1,
    ) -> dict:
        """Create images from a text prompt with Qwen-Image-2512 (20B, 4-step Lightning version), also legible
        text (signs, posters, UI), photorealistic people and complex prompts. No reference images: to restyle,
        recolor or reuse an existing image use edit_image. Returns a job_id; fetch with fetch_result."""
        params = {"prompt": prompt, "width": width, "height": height, "seed": seed, "count": count}
        return submitted(adapter.client.submit("qwen-image", params))

    @tool()
    def edit_image(
        prompt: Annotated[str, Field(description="English edit instruction, e.g. 'replace the background with a "
                                                 "beach', 'the character from image 1 sits on the chair from image 2'")],
        images: Annotated[list[str], Field(description="Local paths of the input images (1-3)")],
        seed: Annotated[int | None, Field(description="Start seed; variants use seed..seed+count-1")] = None,
        count: Annotated[int, Field(description="Number of variants in this job (1-16); a sheet.png is added if > 1")] = 1,
        width: Annotated[int | None, Field(description=(
            "Multiple of 16; default: the first image's aspect ratio at about 1 megapixel, whatever its size"))] = None,
        height: Annotated[int | None, Field(description="Multiple of 16; default keeps the first image's aspect ratio")] = None,
        denoise: Annotated[float, Field(description=(
            "1 generates anew. Below 1 image 1 is the start and only partly noised (like denoise in ComfyUI; "
            "0.3 keeps much, 0.7 little); the output then has exactly image 1's size, which must be a multiple "
            "of 16, and width/height must be left out"))] = 1.0,
        mask: Annotated[str | None, Field(description=(
            "Local path of a mask of image 1's size: white is repainted, black is kept, soft edges allowed; the "
            "output has image 1's size (multiple of 16). It costs no time: it is not a model input, outside it "
            "image 1 is put back after every step (at 1/8 resolution) and its pixels pasted at the end"))] = None,
        mask_grow: Annotated[int, Field(description="Grow the mask by this many pixels (0-256)")] = 0,
        mask_composite: Annotated[bool, Field(description=(
            "Paste image 1's original pixels outside the mask (the VAE round trip changes them slightly)"))] = True,
        lightning: Annotated[bool, Field(description=(
            "False: base model without the 4-step Lightning LoRA, 40 steps with CFG 4, about 17x slower; "
            "switching between the two reloads the model (~30 s)"))] = True,
        steps: Annotated[int | None, Field(description=(
            "Steps of the whole plan (default 4, without Lightning 40); about steps * denoise of them run"))] = None,
        cfg: Annotated[float | None, Field(description="Default 1 (required with Lightning), without Lightning 4")] = None,
        negative_prompt: Annotated[str | None, Field(description="Only with cfg > 1 (lightning=false)")] = None,
        input_mp: Annotated[list[float] | None, Field(description=(
            "Megapixels at which each input image is encoded, one value per image (0.1-1, default 1 each), e.g. "
            "[1, 0.3]. Every input adds its pixels to each step: three inputs at 1 MP take ~2.4x as long as one. "
            "A smaller file does not help, every input is scaled to ~1 MP unless set here. Shrink only references "
            "for looks (face, clothes), and only without a depth, edge or pose map: in a test (one seed) a 0.3 MP "
            "reference kept its likeness next to image 1 alone, but was ignored next to a 1 MP depth map. Never "
            "shrink such a map: the output follows it at its scale, a smaller map gives a smaller figure"))] = None,
    ) -> dict:
        """Edit images with a text instruction using Qwen-Image-Edit-2511: change objects, text, style or
        background, keep a character consistent, or combine up to three images (4-step Lightning version).
        A depth, edge or pose map can be given as image 2 or 3 and named in the prompt. denoise < 1 and mask
        refine image 1 in place (img2img, inpainting). Each variant also gets a params_<seed>.json with all
        effective values. Above ~1.3 MP the result carries a warning. Returns a job_id; fetch with fetch_result."""
        params = {"prompt": prompt, "images": images, "seed": seed, "count": count, "width": width,
                  "height": height, "denoise": denoise, "mask": mask, "lightning": lightning, "steps": steps,
                  "cfg": cfg, "negative_prompt": negative_prompt, "input_mp": input_mp}
        if mask is not None:
            params.update(mask_grow=mask_grow, mask_composite=mask_composite)
        return submitted(adapter.client.submit("qwen-image-edit", params))

    @tool()
    def design_voice(
        voice_description: Annotated[str, Field(description=(
            "Description of the voice, e.g. 'warm female voice, about 40, low pitch, calm and friendly, slow pace'"))],
        text: Annotated[str, Field(description="What the voice says; 5-15 s of speech makes a good clone reference")],
        language: Annotated[str, Field(description="auto, de, en, es, fr, it, ja, ko, pt, ru or zh")] = "auto",
        count: Annotated[int, Field(description="Number of voice variants to choose from (1-16)")] = 4,
        seed: Annotated[int | None, Field(description="Start seed; variants use seed..seed+count-1")] = None,
    ) -> dict:
        """Create a new voice from a text description with Qwen3-TTS VoiceDesign. Each variant is a
        speech_01_<seed>.wav plus a .txt with its transcript; use a chosen pair as reference_audio and
        reference_text for speak, or the wav alone for speak_multilingual. Returns a job_id; fetch with
        fetch_result."""
        params = {"texts": [text], "voice_description": voice_description, "language": language, "count": count,
                  "seed": seed}
        return submitted(adapter.client.submit("qwen-tts", params))

    @tool()
    def speak(
        texts: Annotated[list[str], Field(description="Texts to speak, one wav per text (max 64)")],
        reference_audio: Annotated[str, Field(description="Local path of a recording of the voice (3-20 s)")],
        reference_text: Annotated[str | None, Field(description=(
            "Exact transcript of reference_audio; strongly recommended, without it the voice is less similar"))] = None,
        language: Annotated[str, Field(description="auto, de, en, es, fr, it, ja, ko, pt, ru or zh")] = "auto",
        seed: Annotated[int | None, Field(description="Seed for reproducible results")] = None,
    ) -> dict:
        """Speak texts with a cloned voice using Qwen3-TTS Base (10 languages, best quality for these).
        Outputs speech_<NN>_<seed>.wav in the order of texts. For other languages such as Thai use
        speak_multilingual. Returns a job_id; fetch with fetch_result."""
        params = {"texts": texts, "reference_audio": reference_audio, "reference_text": reference_text,
                  "language": language, "seed": seed}
        return submitted(adapter.client.submit("qwen-tts", params))

    @tool()
    def speak_multilingual(
        texts: Annotated[list[str], Field(description=(
            "Texts to speak, one wav per text (max 64); outside en/zh/ja write numbers as words"))],
        language: Annotated[str, Field(description="de, en, es, fr, id, it, ja, ko, ms, pt, ru, th, vi or zh")],
        reference_audio: Annotated[str, Field(description=(
            "Local path of a recording of the voice (3-20 s), in any language, e.g. a German voice for Thai text"))],
        seed: Annotated[int | None, Field(description="Seed for reproducible results")] = None,
    ) -> dict:
        """Speak texts with a cloned voice using Confucius4-TTS, also across languages: the reference may speak
        another language than the texts. Outputs speech_<NN>_<seed>.wav in the order of texts. Returns a
        job_id; fetch with fetch_result."""
        params = {"texts": texts, "language": language, "reference_audio": reference_audio, "seed": seed}
        return submitted(adapter.client.submit("confucius-tts", params))

    @tool()
    def generate_sound(
        prompts: Annotated[list[str], Field(description=(
            "English descriptions of the sounds, one wav per prompt (max 64), e.g. 'heavy wooden door creaks open "
            "slowly, then slams shut', 'forest ambience at dawn, birds, light wind'"))],
        duration_s: Annotated[float, Field(description="Length of every clip in seconds (0.5-30)")] = 10.0,
        count: Annotated[int, Field(description="Variants per prompt (1-16)")] = 1,
        seed: Annotated[int | None, Field(description="Start seed; variants use seed..seed+count-1")] = None,
        normalize: Annotated[bool, Field(description=(
            "Scale every clip to a peak of -1 dBFS; False keeps the model's level (quiet ambience stays quiet)"))] = True,
    ) -> dict:
        """Create sound effects and ambience from text with MOSS-SoundEffect v2.0: impacts, footsteps, UI sounds,
        machines, animals, weather, room tones (for speech use speak). Outputs sound_<NN>_<seed>.wav (48 kHz mono)
        in the order of prompts. Every clip takes ~40 s whatever its length, so group sounds in one job. For short
        one-shots (steps, hits, clicks) ask for a 20-30 s series with pauses and split it (sounds skill).
        Returns a job_id; fetch with fetch_result."""
        params = {"prompts": prompts, "duration_s": duration_s, "count": count, "seed": seed, "normalize": normalize}
        return submitted(adapter.client.submit("moss-sfx", params))

    @tool()
    def generate_video(
        prompt: Annotated[str, Field(description=(
            "English prompt in flowing sentences: subject, action, camera movement, lighting, sound and spoken "
            "dialogue in quotes; the video comes with matching audio"))],
        images: Annotated[list[str] | None, Field(description=(
            "Local paths of keyframe images (max 4), spread evenly: one image is the first frame (image to "
            "video), two are first and last frame"))] = None,
        duration_s: Annotated[float | None, Field(description=(
            "Length in seconds (1-20); default: predicted from the prompt, 5 s with several images. Memory limits "
            "the length per size: 1536x1024 6 s, 1280x832 9 s, 1024x704 13 s, 768x512 20 s; an explicit size "
            "with a longer duration is rejected"))] = None,
        width: Annotated[int | None, Field(description=(
            "Multiple of 64, 256-2048; default 1536x1024 or the first image's aspect ratio, shrunk for longer "
            "clips to fit the memory"))] = None,
        height: Annotated[int | None, Field(description="Multiple of 64, 256-2048")] = None,
        fps: Annotated[int, Field(description="Frame rate, 12-50")] = 24,
        count: Annotated[int, Field(description="Number of variants in this job (1-8)")] = 1,
        seed: Annotated[int | None, Field(description="Start seed; variants use seed..seed+count-1")] = None,
        enhance_prompt: Annotated[bool, Field(description="Expand a short prompt with the text encoder first")] = False,
        frames: Annotated[bool, Field(description=(
            "Also return every frame lossless as PNGs in video_<seed>_frames.zip, for keying and sprites; never "
            "take such frames from the MP4"))] = False,
    ) -> dict:
        """Create a video with sound from a text prompt with LTX-2.5, optionally starting from an image or
        interpolating between keyframe images. Each variant is a video_<seed>.mp4 plus video_<seed>.jpg with four
        frames to look at (with frames=True also video_<seed>_frames.zip). Takes minutes; returns a job_id, fetch with fetch_result."""
        params = {"prompt": prompt, "images": images or [], "duration_s": duration_s, "width": width,
                  "height": height, "fps": fps, "count": count, "seed": seed, "enhance_prompt": enhance_prompt,
                  "frames": frames}
        return submitted(adapter.client.submit("ltx-video", params))

    @tool()
    def control_video(
        prompt: Annotated[str, Field(description=(
            "English prompt describing the look: subject, style, setting, light and sound, not the motion (the "
            "control video gives it)"))],
        control_video: Annotated[str, Field(description=(
            "Local path of the control video: depth (near white, far black, e.g. from the blender script "
            "depth_video), canny edges or pose skeletons. The output takes its size (sides cropped to multiples "
            "of 64), length (8k+1 frames, max 20 s) and frame rate"))],
        image: Annotated[str | None, Field(description=(
            "Local path of the first frame: the look of the figure; it should match the first control frame in "
            "position and size"))] = None,
        control_strength: Annotated[float, Field(description=(
            "0.1-1: 1 follows the control video closely, 0.5-0.8 leaves the model more freedom"))] = 1.0,
        count: Annotated[int, Field(description="Number of variants in this job (1-8)")] = 1,
        seed: Annotated[int | None, Field(description="Start seed; variants use seed..seed+count-1")] = None,
        enhance_prompt: Annotated[bool, Field(description="Expand a short prompt with the text encoder first")] = False,
        frames: Annotated[bool, Field(description=(
            "Also return every frame lossless as PNGs in video_<seed>_frames.zip"))] = False,
    ) -> dict:
        """Create a video with sound with LTX-2.5 whose motion follows a control video (Union Control IC-LoRA):
        e.g. a figure from an image that moves like an animated 3D model rendered as depth. Outputs
        video_<seed>.mp4 and .jpg (with frames=True also video_<seed>_frames.zip). Returns a job_id."""
        params = {"prompt": prompt, "control_video": control_video, "images": [image] if image else [],
                  "control_strength": control_strength, "count": count, "seed": seed,
                  "enhance_prompt": enhance_prompt, "frames": frames}
        return submitted(adapter.client.submit("ltx-video", params))

    @tool()
    def audio_to_video(
        prompt: Annotated[str, Field(description="English prompt describing the scene, people and camera")],
        audio: Annotated[str, Field(description="Local path of the speech, song or sound to make the video for")],
        image: Annotated[str | None, Field(description="Local path of an image to use as the first frame")] = None,
        duration_s: Annotated[float | None, Field(description="Seconds; default: the audio, max 20")] = None,
        width: Annotated[int | None, Field(description=(
            "Multiple of 64; default 1536x1024 or as the image, shrunk for longer audio (768x512 fits 20 s)"))] = None,
        height: Annotated[int | None, Field(description="Multiple of 64")] = None,
        count: Annotated[int, Field(description="Number of variants in this job (1-8)")] = 1,
        seed: Annotated[int | None, Field(description="Start seed; variants use seed..seed+count-1")] = None,
    ) -> dict:
        """Create a video for a given audio track with LTX-2.5, e.g. a talking or singing person in sync with
        the audio; the audio is kept unchanged. Outputs video_<seed>.mp4 and .jpg. Returns a job_id."""
        params = {"prompt": prompt, "audio": audio, "images": [image] if image else [], "duration_s": duration_s,
                  "width": width, "height": height, "count": count, "seed": seed}
        return submitted(adapter.client.submit("ltx-video", params))

    @tool()
    def retake_video(
        video: Annotated[str, Field(description="Local path of the video to edit (e.g. a generated one)")],
        prompt: Annotated[str, Field(description=(
            "English prompt describing the whole scene as it should be in the time range (setting, people, the new "
            "action and sound), not only the change; a prompt about the change alone barely alters the video"))],
        start_s: Annotated[float, Field(description="Start of the time range to regenerate, in seconds")],
        end_s: Annotated[float, Field(description="End of the time range to regenerate, in seconds")],
        regenerate: Annotated[str, Field(description="both, video (keeps audio) or audio (keeps picture)")] = "both",
        count: Annotated[int, Field(description="Number of variants in this job (1-8)")] = 1,
        seed: Annotated[int | None, Field(description="Start seed; variants use seed..seed+count-1")] = None,
    ) -> dict:
        """Regenerate a time range of a video with LTX-2.5 while the rest stays unchanged: fix a bad segment,
        change what happens or what is said. Videos are cut to 8k+1 frames (max 20 s) and sides to multiples
        of 32. Outputs video_<seed>.mp4 and .jpg. Returns a job_id."""
        params = {"video": video, "prompt": prompt, "start_s": start_s, "end_s": end_s, "regenerate": regenerate,
                  "count": count, "seed": seed}
        return submitted(adapter.client.submit("ltx-video", params))

    @tool()
    def image_to_3d(
        image: Annotated[str, Field(description=(
            "Local path of an image of one object, ideally on a plain background; generate one first if needed"))],
        remove_background: Annotated[bool, Field(description="Cut the object out first; False only for an image "
                                                             "with a clean black or transparent background")] = True,
        model: Annotated[str, Field(description=(
            "pixal3d (default): the shape follows the image pixel-aligned, in its camera perspective; trellis2: "
            "TRELLIS.2, without the camera"))] = "pixal3d",
        resolution: Annotated[int | None, Field(description="Voxels of the shape: 1536 (default), 2048 (more "
                                                            "detail, slower) or 1024")] = None,
        max_faces: Annotated[int, Field(description="Faces of the mesh (10000-2000000); lower for game assets")] = 700_000,
        texture_size: Annotated[int, Field(description="PBR texture size: 1024, 2048 or 4096")] = 4096,
        texture_guidance: Annotated[float, Field(description=(
            "1-5: how strongly the texture follows the image; 1 (default) as in the original, 2-3 more contrast "
            "and sharper patterns (e.g. as the source of a tex_bump bump map), but oversaturated colors"))] = 1.0,
        count: Annotated[int, Field(description="Number of variants in this job (1-4)")] = 1,
        seed: Annotated[int | None, Field(description="Start seed; variants use seed..seed+count-1")] = None,
    ) -> dict:
        """Create a textured 3D model from one image with Pixal3D (TRELLIS.2 based): the shape follows the image,
        in the photo's camera perspective. Outputs model_<seed>.glb (PBR: base color, metallic, roughness, normal,
        occlusion) and model_<seed>.png, a render of it. Runs Comfy-Org's ComfyUI template "Pixal3D & TRELLIS.2:
        Image to Model". Takes ~2-4 minutes per variant (longer for large, detailed objects). Returns a job_id."""
        params = {"image": image, "remove_background": remove_background, "model": model, "resolution": resolution,
                  "max_faces": max_faces, "texture_size": texture_size, "texture_guidance": texture_guidance,
                  "count": count, "seed": seed}
        return submitted(adapter.client.submit("pixal3d", params))

    @tool()
    def retexture_model(
        model: Annotated[str, Field(description=(
            "Local path of a GLB with one mesh, a UV map and one base color texture (e.g. from image_to_3d, "
            "also after rigging)"))],
        prompt: Annotated[str, Field(description=(
            "English description of how the object should look: colors, materials, patterns, details per part "
            "(e.g. 'a medieval queen, red velvet dress with gold trim, blond braided hair, golden crown with "
            "rubies'); describe the object, not the lighting"))],
        views: Annotated[int, Field(description="Cameras around the object (4-8)")] = 6,
        top: Annotated[bool, Field(description="One more view from above")] = True,
        texture_size: Annotated[int, Field(description="Texture size: 1024, 2048 or 4096")] = 2048,
        upscale: Annotated[bool, Field(description="SeedVR2 2x upscaling of every view before baking "
                                                   "(sharper, a bit slower)")] = True,
        control_strength: Annotated[float, Field(description=(
            "0.3-1: how closely the paint follows the model's shape; lower gives more freedom"))] = 0.9,
        delight: Annotated[float, Field(description="0-1: how much painted lighting to remove")] = 1.0,
        reset_pbr: Annotated[bool, Field(description=(
            "Drop the old metallic-roughness map (it belongs to the old paint)"))] = True,
        count: Annotated[int, Field(description="Number of variants in this job (1-4)")] = 1,
        seed: Annotated[int | None, Field(description="Start seed; variants use seed..seed+count-1")] = None,
    ) -> dict:
        """Paint a new base color texture for a 3D model from a text prompt, on the model's own UVs: the views
        around the model are painted one after another with Qwen-Image-2512 and a depth ControlNet, each only
        filling what earlier views have not seen, then their lighting is removed and they are baked into the
        texture. Mesh, UVs, normal map, rig and animations stay. Outputs model_<seed>.glb, model_<seed>.png (4
        renders: look at it), views_<seed>.png (the painted views) and texture_<seed>.png. Takes ~5 minutes (~2
        without upscale). Returns a job_id."""
        params = {"model": model, "prompt": prompt, "views": views, "top": top, "texture_size": texture_size,
                  "upscale": upscale, "control_strength": control_strength, "delight": delight,
                  "reset_pbr": reset_pbr, "count": count, "seed": seed}
        return submitted(adapter.client.submit("retexture", params))

    @tool()
    def remove_background(
        images: Annotated[list[str], Field(description="Local paths of the images (1-32)")],
        mask: Annotated[bool, Field(description="Also return the mask (white = object)")] = False,
    ) -> dict:
        """Cut the main object (character, item, product, person) out of images with BiRefNet-matting (soft
        alpha at hair, fur and motion blur), at the image's full resolution. Outputs <stem>_cutout.png per image
        with a transparent background, with mask=True also <stem>_mask.png. About a second per image after a few seconds of loading. Returns a job_id."""
        return submitted(adapter.client.submit("birefnet", {"images": images, "mask": mask}))

    @tool()
    def track_points(
        frames: Annotated[list[str], Field(description=(
            "Local PNG frames of one video in order, or a directory of them (taken in name order); 2-600 frames "
            "of the same size"))],
        queries: Annotated[str, Field(description=(
            "Local JSON file: a list of [frame index, x, y] or {\"queries\": [...]} as written by sprites.py "
            "queries; pixels with (0, 0) the top-left corner"))],
        resolution: Annotated[int, Field(description="Model input size: 512 (precise) or 256 (faster)")] = 512,
    ) -> dict:
        """Track points through video frames with TAPNet BootsTAPIR: each point is followed forwards and
        backwards from the frame it is given in, also through short occlusions. Outputs tracks.json (per point
        and frame x, y and visibility 0-1, in pixels of the frames) and tracks.png (the tracks drawn on a few
        frames; look at it). A few seconds for a short clip. Returns a job_id."""
        return submitted(adapter.client.submit("tapnet", track_params(frames, queries, resolution)))

    @tool(description=BLENDER_DESCRIPTION.format(
        scripts="\n".join(f"- {name} {usage}" for name, usage in BLENDER_SCRIPTS.items())))
    def blender(
        files: Annotated[list[str] | None, Field(description="Local paths of the input files (max 32)")] = None,
        script: Annotated[str | None, Field(description="Name of a bundled script")] = None,
        code: Annotated[str | None, Field(description="Own Python code instead of a bundled script")] = None,
        args: Annotated[list[str] | None, Field(description=(
            "Arguments of the script, e.g. ['figure.glb', 'figure_rigged.glb', '--landmarks', 'rabbit']"))] = None,
    ) -> dict:
        params = {"files": files or [], "script": script, "code": code, "args": args or []}
        return submitted(adapter.client.submit("blender", params))

    @tool()
    def job_status(job_id: str) -> dict:
        """Current state of a job: queued (queue_position: jobs ahead of it, the running one included), running,
        done, failed or cancelled."""
        return adapter.client.status(job_id).model_dump(mode="json", exclude_none=True)

    @tool()
    def fetch_result(
        job_id: str,
        target_dir: Annotated[str, Field(description="Local directory for the result files (created if missing)")],
        wait: Annotated[int, Field(description=f"Seconds to wait for the job to finish (0-{MAX_WAIT_S}); "
                                               "0 returns the current state immediately")] = 0,
    ) -> dict:
        """Download the results of a finished job into target_dir and delete the job on the server.
        Existing files are not overwritten (a suffix _1, _2 ... is added). If the job is not done yet, returns
        its state; call again later. Blender jobs also return the end of their log (the script's output).
        If the call continues in the background (Claude Code does this after about 2 minutes), wait for its
        completion notice; do not poll with job_status or call fetch_result again for this job meanwhile."""
        client = adapter.client
        info, paths = client.fetch(job_id, target_dir, wait=max(0, min(wait, MAX_WAIT_S)), delete=False)
        if info.state != JobState.done:
            return {"job_id": job_id, "state": info.state.value, "queue_position": info.queue_position,
                    "files": [], "hint": "not finished yet; call fetch_result again with wait > 0"}
        result = {"job_id": job_id, "state": info.state.value, "files": [str(p.resolve()) for p in paths]}
        if info.tool == "blender":
            result["log"] = client.log(job_id).splitlines()[-LOG_LINES:]
        if warnings := client.warnings(job_id):
            result["warnings"] = warnings
        client.delete(job_id)
        return result

    @tool()
    def power_on(
        wait: Annotated[int, Field(description=f"Seconds to wait for the server to answer (0-{MAX_WAIT_S})")] = 300,
    ) -> dict:
        """Switch the server's host on when it is off (e.g. after an idle shutdown), with the command the server
        handed out the last time it was reached (a smart plug: the host boots when its power returns), and wait
        until the server answers, ~1-2 minutes. Does nothing when the server is on. Fails when no command is
        known: the host must be set up for it (`scripts/docker.sh power-on`) and reached once while on.
        If the call continues in the background, wait for its completion notice."""
        if adapter._client is None:
            adapter._client = Client()
        message = power.power_on(adapter._client, wait=max(0, min(wait, MAX_WAIT_S)))
        adapter._checked = False   # check the version of the server that came up on the next call
        return {"result": message}

    @tool()
    def cancel_job(job_id: str) -> dict:
        """Cancel a queued or running job and delete it with all its files on the server."""
        adapter.client.delete(job_id)
        return {"job_id": job_id, "state": "deleted"}

    return mcp


def run() -> None:
    adapter = Adapter()
    try:
        adapter.startup_check()
    except ApiError as e:  # version mismatch or missing configuration
        print(f"[gb10-assets] {e}", file=sys.stderr)
        raise SystemExit(1) from None
    build(adapter).run("stdio")

