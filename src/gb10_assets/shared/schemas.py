"""Job schemas and API version: the single source of truth shared by server and client.

A job is submitted as ``{"tool": <name>, "params": {...}}`` plus uploaded input files. ``params`` is validated
against the request model registered for the tool in ``REQUESTS``. Fields listed in ``input_fields`` hold
input file names: the client replaces local paths with the uploaded file names, the server checks that every
referenced file was uploaded.

Bump ``API_VERSION`` on every incompatible change to these models or the HTTP endpoints.
"""
from __future__ import annotations

import re
from datetime import datetime
from enum import Enum
from typing import Annotated, ClassVar, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

API_VERSION = 1

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def check_file_name(name: str) -> str:
    """Input and output files are flat names inside the job directory, never paths."""
    if not _SAFE_NAME.match(name) or ".." in name:
        raise ValueError(f"invalid file name {name!r}")
    return name


FileName = Annotated[str, AfterValidator(check_file_name)]


def _multiple_of_16(v: int) -> int:
    if v % 16:
        raise ValueError("must be a multiple of 16")
    return v


Side = Annotated[int, Field(ge=256, le=2048), AfterValidator(_multiple_of_16)]
Seed = Annotated[int, Field(ge=0, lt=2**32)]
Count = Annotated[int, Field(ge=1, le=16, description="Number of variants (seeds seed..seed+count-1) in one job; loading the model is the expensive part.")]


class JobRequest(BaseModel):
    """Base class for all tool requests."""

    model_config = ConfigDict(extra="forbid")

    tool: ClassVar[str]
    input_fields: ClassVar[tuple[str, ...]] = ()

    def input_files(self) -> list[str]:
        files: list[str] = []
        for name in self.input_fields:
            value = getattr(self, name)
            if value is None:
                continue
            files.extend(value if isinstance(value, list) else [value])
        return files


class GenerateImage(JobRequest):
    """Text to image with Qwen-Image-2512 and the 4-step Lightning LoRA: legible text, photorealism."""

    tool: ClassVar[str] = "qwen-image"

    prompt: str = Field(min_length=1, max_length=4000)
    width: Side = 1328
    height: Side = 1328
    seed: Seed | None = None
    count: Count = 1


class EditImage(JobRequest):
    """Edit one to three images with a text instruction (Qwen-Image-Edit-2511 with the 4-step Lightning LoRA)."""

    tool: ClassVar[str] = "qwen-image-edit"
    input_fields: ClassVar[tuple[str, ...]] = ("images", "mask")

    prompt: str = Field(min_length=1, max_length=4000)
    images: list[FileName] = Field(min_length=1, max_length=3)
    width: Side | None = Field(None, description="Default: aspect ratio of the first image at about 1 megapixel")
    height: Side | None = None
    seed: Seed | None = None
    count: Count = 1
    denoise: float = Field(1.0, gt=0, le=1, description=(
        "Below 1 image 1 is the start latent and only partly noised: the run starts at this point of the step "
        "plan (like denoise in ComfyUI); 1 generates anew"))
    mask: FileName | None = Field(None, description=(
        "Image of image 1's size: white is repainted, black is kept, soft edges allowed. Costs no time: not a "
        "model input, image 1 is put back outside it after every step"))
    mask_grow: int = Field(0, ge=0, le=256, description="Grow the mask by this many pixels first")
    mask_composite: bool = Field(True, description=(
        "Paste image 1's original pixels outside the mask (the VAE round trip changes them slightly)"))
    lightning: bool = Field(True, description=(
        "False: base model without the Lightning LoRA (40 steps, CFG 4, ~17x slower); switching reloads the "
        "model, ~30 s"))
    steps: int | None = Field(None, ge=1, le=100, description=(
        "Steps of the whole plan; default 4 with Lightning, 40 without. About steps * denoise of them run"))
    cfg: float | None = Field(None, ge=1, le=20, description="Default 1 with Lightning (required), 4 without")
    negative_prompt: str | None = Field(None, max_length=4000, description="Only with cfg > 1")
    input_mp: list[Annotated[float, Field(ge=0.1, le=1.0)]] | None = Field(None, description=(
        "Megapixels at which each input image is encoded, one value per image (default 1 each): every input adds "
        "its pixels to each step's work. Shrink only references for looks and only without a depth or pose map "
        "(next to one a small reference was ignored); the output follows such a map at the map's scale"))

    @model_validator(mode="after")
    def _check_edit_options(self) -> EditImage:
        if self.input_mp is not None and len(self.input_mp) != len(self.images):
            raise ValueError(f"input_mp needs one value per image ({len(self.images)})")
        if self.lightning and self.cfg not in (None, 1.0):
            raise ValueError("cfg must be 1 with the Lightning LoRA; set lightning=false for cfg > 1")
        cfg = self.cfg if self.cfg is not None else (1.0 if self.lightning else 4.0)
        if self.negative_prompt is not None and cfg <= 1:
            raise ValueError("negative_prompt needs cfg > 1 (lightning=false)")
        if self.mask is None and (self.mask_grow or not self.mask_composite):
            raise ValueError("mask_grow and mask_composite need a mask")
        if (self.denoise < 1 or self.mask is not None) and (self.width is not None or self.height is not None):
            raise ValueError("with denoise < 1 or a mask the output has image 1's size: leave width and height out")
        return self


# ISO 639-1 codes; each worker maps them to its model's own language names
QwenLanguage = Literal["auto", "de", "en", "es", "fr", "it", "ja", "ko", "pt", "ru", "zh"]
ConfuciusLanguage = Literal["de", "en", "es", "fr", "id", "it", "ja", "ko", "ms", "pt", "ru", "th", "vi", "zh"]
Texts = Annotated[list[Annotated[str, Field(min_length=1, max_length=2000)]], Field(
    min_length=1, max_length=64, description="One output file per text; the model is loaded once for all of them")]
SpeechCount = Annotated[int, Field(ge=1, le=16, description="Variants per text (seeds seed..seed+count-1)")]


class Speak(JobRequest):
    """Text to speech with Qwen3-TTS 1.7B: either a new voice from a description (VoiceDesign model) or a cloned
    voice from a reference recording (Base model)."""

    tool: ClassVar[str] = "qwen-tts"
    input_fields: ClassVar[tuple[str, ...]] = ("reference_audio",)

    texts: Texts
    language: QwenLanguage = "auto"
    voice_description: str | None = Field(None, min_length=1, max_length=2000, description=(
        "VoiceDesign: natural-language description of the voice (gender, age, pitch, timbre, emotion, pace)"))
    reference_audio: FileName | None = Field(None, description="Voice cloning: recording of the voice, 3-20 s")
    reference_text: str | None = Field(None, min_length=1, max_length=2000, description=(
        "Transcript of reference_audio; without it only the speaker embedding is used (lower similarity)"))
    seed: Seed | None = None
    count: SpeechCount = 1

    @model_validator(mode="after")
    def _one_voice(self):
        if (self.voice_description is None) == (self.reference_audio is None):
            raise ValueError("give either voice_description or reference_audio")
        if self.reference_text is not None and self.reference_audio is None:
            raise ValueError("reference_text needs reference_audio")
        return self


class SpeakMultilingual(JobRequest):
    """Cross-lingual voice cloning with Confucius4-TTS: the reference may speak another language than the text."""

    tool: ClassVar[str] = "confucius-tts"
    input_fields: ClassVar[tuple[str, ...]] = ("reference_audio",)

    texts: Texts
    language: ConfuciusLanguage
    reference_audio: FileName = Field(description="Recording of the voice in any language, 3-20 s")
    seed: Seed | None = None
    count: SpeechCount = 1


class GenerateSound(JobRequest):
    """Sound effects and ambience from a text prompt with MOSS-SoundEffect v2.0 (48 kHz mono, up to 30 s)."""

    tool: ClassVar[str] = "moss-sfx"

    prompts: Annotated[list[Annotated[str, Field(min_length=1, max_length=2000)]], Field(
        min_length=1, max_length=64, description=(
            "English or Chinese descriptions of the sounds, one output file per prompt; the model is loaded once "
            "for all of them"))]
    duration_s: float = Field(10.0, ge=0.5, le=30, description=(
        "Length of every clip; each clip takes the same time (~37 s), the model always generates 30 s"))
    normalize: bool = Field(True, description=(
        "Scale every clip to a peak of -1 dBFS; otherwise only clips above full scale are scaled down"))
    seed: Seed | None = None
    count: Annotated[int, Field(ge=1, le=16, description="Variants per prompt (seeds seed..seed+count-1)")] = 1


def _multiple_of_64(v: int) -> int:
    if v % 64:
        raise ValueError("must be a multiple of 64")
    return v


VideoSide = Annotated[int, Field(ge=256, le=2048), AfterValidator(_multiple_of_64)]

# LTX-2.5 memory on GB10, the same model as memory_gb in tools/ltx-video/run.py (see there; tests compare them):
# 1536x1024 fits 6 s, 1280x832 9 s, 1024x704 13 s, 1024x576 16 s, 768x512 20 s at 24 fps
LTX_MAX_GB = 98.0
LTX_KEYFRAMES_S = 5.0


def ltx_frames(seconds: float, fps: int) -> int:
    return min(481, round(seconds * fps / 8) * 8 + 1)


def ltx_memory_gb(width: int, height: int, frames: int, fps: int) -> float:
    return 51 + 0.172 * width * height * frames / 1e6 + 0.39 * frames / fps


def ltx_max_seconds(width: int, height: int, fps: int) -> float:
    """Longest video of this size under LTX_MAX_GB."""
    frames = 481
    while frames > 9 and ltx_memory_gb(width, height, frames, fps) > LTX_MAX_GB:
        frames -= 8
    return (frames - 1) / fps


class GenerateVideo(JobRequest):
    """LTX-2.5 (22B distilled, NVFP4): video with sound from text, keyframe images, an audio track or a control
    video, or a retake of a time range of an existing video. The mode follows from the inputs: ``video`` ->
    retake, ``audio`` -> audio to video, ``control_video`` -> motion from the control video (both with an optional
    first frame in ``images``), otherwise text/images to video."""

    tool: ClassVar[str] = "ltx-video"
    input_fields: ClassVar[tuple[str, ...]] = ("images", "audio", "video", "control_video")

    prompt: str = Field(min_length=1, max_length=8000)
    images: list[FileName] = Field(default_factory=list, max_length=4, description=(
        "Keyframes spread evenly over the clip: one image is the first frame, two are first and last frame"))
    audio: FileName | None = Field(None, description="Audio to video: the soundtrack the video is generated for")
    video: FileName | None = Field(None, description="Retake: video whose time range start_s..end_s is regenerated")
    start_s: float | None = Field(None, ge=0)
    end_s: float | None = Field(None, gt=0)
    regenerate: Literal["both", "video", "audio"] = Field("both", description="Retake: which stream to regenerate")
    control_video: FileName | None = Field(None, description=(
        "Control video (Union Control IC-LoRA): depth (near white, far black), canny edges or pose skeletons; the "
        "output follows its motion and layout and takes its size, length and frame rate"))
    control_strength: float = Field(1.0, ge=0.1, le=1.0, description=(
        "Control: LoRA strength, 1 follows the control video closely, 0.5-0.8 leaves the model more freedom"))
    duration_s: float | None = Field(None, ge=1, le=20, description=(
        "Default: predicted from the prompt (one image or none, at most what fits the size), 5 s (several images), "
        "length of audio (max 20 s). Memory limits the length per size: 1536x1024 6 s, 1280x832 9 s, "
        "1024x704 13 s, 768x512 20 s (at 24 fps)"))
    width: VideoSide | None = Field(None, description=(
        "Default 1536x1024, or the first image's aspect ratio; for longer clips it shrinks to fit the memory"))
    height: VideoSide | None = None
    fps: int = Field(24, ge=12, le=50, description="Frame rate; a retake or control video keeps its own")
    enhance_prompt: bool = Field(False, description="Let the Gemma text encoder expand a short prompt first")
    frames: bool = Field(False, description=(
        "Also return every frame lossless as PNGs in video_<seed>_frames.zip (for keying and sprites)"))
    seed: Seed | None = None
    count: Annotated[int, Field(ge=1, le=8, description="Number of variants (seeds seed..seed+count-1)")] = 1

    @model_validator(mode="after")
    def _one_mode(self):
        if self.video is not None:
            if self.images or self.audio is not None:
                raise ValueError("a retake takes only video, no images or audio")
            if self.start_s is None or self.end_s is None or self.start_s >= self.end_s:
                raise ValueError("a retake needs start_s < end_s")
        elif self.start_s is not None or self.end_s is not None or self.regenerate != "both":
            raise ValueError("start_s, end_s and regenerate need video")
        if self.audio is not None and len(self.images) > 1:
            raise ValueError("audio to video takes at most one image (the first frame)")
        if self.control_video is not None:
            if self.video is not None or self.audio is not None:
                raise ValueError("a control video does not combine with video (retake) or audio")
            if len(self.images) > 1:
                raise ValueError("a control video takes at most one image (the first frame)")
            if self.width is not None or self.duration_s is not None:
                raise ValueError("with a control video, size, length and frame rate follow the control video")
        elif self.control_strength != 1.0:
            raise ValueError("control_strength needs control_video")
        if (self.width is None) != (self.height is None):
            raise ValueError("give both width and height or neither")
        seconds = self.duration_s or (LTX_KEYFRAMES_S if len(self.images) > 1 and self.audio is None else None)
        if self.video is None and self.width is not None and seconds:
            need = ltx_memory_gb(self.width, self.height, ltx_frames(seconds, self.fps), self.fps)
            if need > LTX_MAX_GB:
                raise ValueError(
                    f"{self.width}x{self.height} for {seconds:g} s at {self.fps} fps needs ~{need:.0f} GB, more than "
                    f"the {LTX_MAX_GB:.0f} GB a video may use: at this size at most "
                    f"{ltx_max_seconds(self.width, self.height, self.fps):.1f} s, or choose a smaller size "
                    "(768x512 fits 20 s)")
        return self


class ImageTo3D(JobRequest):
    """Pixal3D (on TRELLIS.2, run by ComfyUI with Comfy-Org's image-to-model template): one image to a textured
    3D model (GLB with PBR materials). The shape follows the image pixel-aligned, in the camera perspective of
    the photo."""

    tool: ClassVar[str] = "pixal3d"
    input_fields: ClassVar[tuple[str, ...]] = ("image",)

    image: FileName = Field(description="One object, ideally on a plain background")
    remove_background: bool = Field(True, description="Cut the object out first (BiRefNet); off for images that "
                                                      "already have a transparent or clean black background")
    model: Literal["pixal3d", "trellis2"] = Field("pixal3d", description=(
        "pixal3d: the shape follows the image pixel-aligned, in its camera perspective; trellis2: TRELLIS.2, "
        "the template's other path, without the camera"))
    resolution: Literal[1024, 1536, 2048] | None = Field(None, description="Voxel resolution of the shape, "
                                                                           "default 1536 (the template's)")
    max_faces: int = Field(700_000, ge=10_000, le=2_000_000, description="Faces of the exported mesh")
    texture_size: Literal[1024, 2048, 4096] = Field(4096, description="Side of the PBR texture maps")
    texture_guidance: float = Field(1.0, ge=1.0, le=5.0, description=(
        "How strongly the texture follows the image (CFG of the texture step): 1 = none, as in the original; "
        "2-3 more contrast and sharper patterns, but also oversaturated colors"))
    seed: Seed | None = None
    count: Annotated[int, Field(ge=1, le=4, description="Number of variants (seeds seed..seed+count-1)")] = 1


class Retexture(JobRequest):
    """Paint a new base color texture for a 3D model from a text prompt, on the model's own UVs (Qwen-Image-2512
    with a depth ControlNet, run by ComfyUI; Blender for the geometry). The views are painted one after another,
    each inpainting only what the earlier ones have not seen, so they stay consistent; their lighting is
    removed before baking. Mesh, UVs, normal map, rig and animations stay unchanged."""

    tool: ClassVar[str] = "retexture"
    input_fields: ClassVar[tuple[str, ...]] = ("model",)

    model: FileName = Field(description="GLB with one mesh, a UV map and one base color texture (e.g. from "
                                        "image_to_3d, also rigged)")
    prompt: str = Field(min_length=1, max_length=4000, description=(
        "What the object looks like: colors, materials, patterns, details; describe the object, not the lighting"))
    views: int = Field(6, ge=4, le=8, description="Cameras around the object, alternately left and right of the "
                                                  "front")
    top: bool = Field(True, description="One more view from above (heads, hats, the top of objects)")
    texture_size: Literal[1024, 2048, 4096] = Field(2048, description="Side of the new base color texture")
    upscale: bool = Field(True, description="SeedVR2 upscales every view 2x before baking: sharper textures, "
                                            "~20 s more per view")
    control_strength: float = Field(0.9, ge=0.3, le=1.0, description=(
        "How closely the painted views follow the model's depth: lower gives the model more freedom, but paint "
        "can slip off the geometry"))
    delight: float = Field(1.0, ge=0.0, le=1.0, description="Remove the painted lighting: 1 fully, 0 not at all")
    reset_pbr: bool = Field(True, description=(
        "Drop the old metallic-roughness map (it belongs to the old paint): metallic 0, roughness 0.8"))
    seed: Seed | None = None
    count: Annotated[int, Field(ge=1, le=4, description="Number of variants (seeds seed..seed+count-1)")] = 1


class RemoveBackground(JobRequest):
    """BiRefNet-matting (run by ComfyUI): cut the main object out of images with soft edges, at their full
    resolution. Per image <stem>_cutout.png with a transparent background, optionally <stem>_mask.png."""

    tool: ClassVar[str] = "birefnet"
    input_fields: ClassVar[tuple[str, ...]] = ("images",)

    images: list[FileName] = Field(min_length=1, max_length=32, description="The model is loaded once for all")
    mask: bool = Field(False, description="Also return the mask (white = object, grayscale at soft edges)")


Query = tuple[Annotated[int, Field(ge=0)], Annotated[float, Field(ge=0)], Annotated[float, Field(ge=0)]]


class TrackPoints(JobRequest):
    """TAPNet BootsTAPIR: tracks points through a sequence of frames (forwards and backwards from the frame each
    point is given in). Outputs tracks.json (per point and frame x, y and visibility 0-1, in pixels of the
    frames) and tracks.png (the tracks drawn on a few frames)."""

    tool: ClassVar[str] = "tapnet"
    input_fields: ClassVar[tuple[str, ...]] = ("frames",)

    frames: list[FileName] = Field(min_length=2, max_length=600, description="Frames of one video, in order, "
                                                                            "all of the same size")
    queries: list[Query] = Field(min_length=1, max_length=4000, description=(
        "[frame index, x, y] per point; pixels with (0, 0) the top-left corner of the image"))
    resolution: Literal[256, 512] = Field(512, description="The model's input size: 512 more precise, 256 faster")

    @model_validator(mode="after")
    def _queries_in_frames(self):
        bad = [q for q in self.queries if q[0] >= len(self.frames)]
        if bad:
            raise ValueError(f"query {list(bad[0])} refers to frame {bad[0][0]}, there are {len(self.frames)} frames")
        return self


# tools/blender/scripts/<name>.py (tests check that both agree); usage and options in each script's docstring
BLENDER_SCRIPTS = {
    "glb_post": "in.glb out.glb [--height M] [--emission 0.5] [--tex 1024]: stand a generated model on the "
                "ground, centre and scale it, brighten it for unlit viewers, shrink its textures",
    "preview": "model.glb out.png [--views 4] [--action Walk --frame 6]: render the model from several sides "
               "(EEVEE) into one image",
    "rig_quadruped": "in.glb out.glb --landmarks giraffe|pony|sheep|FILE.json: four-legged rig with animations "
                     "Idle, Nod, Talk, Walk",
    "rig_biped": "in.glb out.glb --landmarks elephant|rabbit|FILE.json [--mode walk|hop]: two-legged rig (IK "
                 "legs) with animations Idle, Walk",
    "rig_hop": "in.glb out.glb [--yaw 0] [--height 0]: 3-bone hop rig for any figure, animations Idle, Walk",
    "eye_geo": "in.glb out.glb --eyes eyes.json [--apart R] [--drop R] [--look R]: insert eyes as geometry",
    "tex_eyes": "in.glb out.glb --style black|white [--save-eyes eyes.json]: find painted eyes in the texture "
                "and paint them anew",
    "tex_eyecover": "in.glb out.glb --eyes eyes.json: paint over painted eyes with the surrounding color "
                    "(before eye_geo)",
    "tex_adjust": "in.glb out.glb [--recolor R,G,B>R,G,B@radius [--region box]] [--whiten box] [--metal 0]: "
                  "recolor the texture, also only in a 3D region, remove metal",
    "tex_hair": "in.glb out.glb --color R,G,B@radius|--dark L [--region box]: paint hair strands into the texture",
    "tex_bump": "model.glb bump.png [--detail 1] [--invert] [--glb out.glb] [--depth 0.004] [--preview out.png]: "
                "bump map from the texture's fine contours (eyes, ornaments, hair) for rendering with any other "
                "material; --glb adds it into the model's normal map",
    "talk_video": "rig.blend voice.wav out.mp4 [--mode fast|slow]: video of a rig_quadruped figure speaking "
                  "the recording (jaw follows the loudness)",
    "depth_video": "rigged.glb depth.mp4 [--action Walk] [--seconds 5] [--res 1024x1024] [--fill 0.78] [--turn 0] "
                   "[--color first.png]: the animation as a depth video (near white), the control video for "
                   "control_video",
}
ScriptArg = Annotated[str, Field(max_length=4000)]


class BlenderScript(JobRequest):
    """Run a Python script in Blender 5.2 (bpy) on input files: one of the bundled scripts or own code. The
    script runs in a directory with the input files, reads them by name and writes its results there under new
    names; every new file is returned, print() output goes to the job log."""

    tool: ClassVar[str] = "blender"
    input_fields: ClassVar[tuple[str, ...]] = ("files",)

    files: list[FileName] = Field(default_factory=list, max_length=32, description="Input files")
    script: Literal[tuple(BLENDER_SCRIPTS)] | None = Field(None, description="A bundled script")  # type: ignore[valid-type]
    code: str | None = Field(None, min_length=1, max_length=200_000, description=(
        "Own Python code instead of a bundled script; the server may disable this (BLENDER_CODE=0)"))
    args: list[ScriptArg] = Field(default_factory=list, max_length=256, description=(
        "Command line arguments of the script (sys.argv[1:]); input files by their file name"))

    @model_validator(mode="after")
    def _script_or_code(self):
        if (self.script is None) == (self.code is None):
            raise ValueError("give either script or code")
        return self


REQUESTS: dict[str, type[JobRequest]] = {
    m.tool: m for m in (GenerateImage, EditImage, Speak, SpeakMultilingual, GenerateSound, GenerateVideo, ImageTo3D,
                        Retexture, RemoveBackground, TrackPoints, BlenderScript)}


class SubmitJob(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: str
    params: dict


class JobState(str, Enum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"
    cancelled = "cancelled"

    @property
    def finished(self) -> bool:
        return self in (JobState.done, JobState.failed, JobState.cancelled)


class JobInfo(BaseModel):
    id: str
    tool: str
    version: str | None = Field(None, description="gb10-assets version of the server that created the job; the "
                                "same major version, tool, parameters and seed give the same result")
    state: JobState
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    queue_position: int | None = Field(None, description="Jobs ahead of it, the running one included (0 = starts now); "
                                                    "only while queued")
    outputs: list[str] = Field(default_factory=list, description="Result file names, available when done")
    error: str | None = None
    log_tail: list[str] = Field(default_factory=list)


class PowerOn(BaseModel):
    """How a client switches the server's host on while it is off (GET /power-on, kept by the client).

    ``shelly``: the host hangs on a Shelly smart plug at ``url`` (http://<host>), relay ``switch``; the host
    boots when its power returns (BIOS: power on after AC loss). ``http``: one GET of ``url`` switches it on."""

    kind: Literal["shelly", "http"]
    url: str = Field(pattern=r"^https?://[^\s]+$")
    switch: int = Field(0, ge=0, le=15)

    @classmethod
    def parse(cls, spec: str) -> PowerOn:
        """From the server setting POWER_ON: shelly://<host>[/<switch>] or an http(s) URL to GET."""
        spec = spec.strip()
        if spec.startswith("shelly://"):
            host, _, switch = spec[len("shelly://"):].strip("/").partition("/")
            if not host:
                raise ValueError(f"POWER_ON={spec!r}: shelly://<host>[/<switch>]")
            return cls(kind="shelly", url=f"http://{host}", switch=int(switch or 0))
        if spec.startswith(("http://", "https://")):
            return cls(kind="http", url=spec)
        raise ValueError(f"POWER_ON={spec!r}: expected shelly://<host>[/<switch>] or http(s)://<url>")


class Health(BaseModel):
    status: str = "ok"
    api_version: int = API_VERSION
    version: str
    running: str | None = Field(None, description="Id of the running job")
    queued: int = 0
    worker: str | None = Field(None, description="Tool whose worker process is currently alive")
