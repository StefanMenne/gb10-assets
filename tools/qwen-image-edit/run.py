"""Qwen-Image-Edit-2511 worker: edit one to three input images with a text instruction.

Weights: $WEIGHTS_DIR/Qwen-Image-Edit-2511 and the 4-step Lightning LoRA in
$WEIGHTS_DIR/Qwen-Image-Edit-2511-Lightning (download.sh). The LoRA is fused into the
transformer at load time; settings follow the Qwen-Image-Lightning reference script: 4 steps, CFG 1.0 and a
scheduler with shift 3 (CFG 1.0: no negative prompt). Without width/height the output keeps the aspect ratio of the first image at about one
megapixel.

lightning=false loads the base model without the LoRA, with its own scheduler (40 steps, CFG 4 and the negative
prompt " " as in the model card). The worker keeps one variant loaded: a job that needs the other one reloads the
model (~30 s).

denoise < 1 starts from image 1 instead of pure noise: the step plan is linspace(1, 1/steps, steps) before the
scheduler's shift, the run starts at denoise on that axis and keeps the plan's steps below it (about
steps * denoise steps, at least one). A mask (white = repaint) is blended into the latent after every step: outside
it the latent is image 1 noised to the current sigma, as in the diffusers inpaint pipelines. With denoise < 1 or a
mask the output has exactly image 1's size, which must be a multiple of 16.

diffusers VAE-encodes every input image at about 1 MP and appends its tokens to the output's, so each step works on
(1 + number of images) MP: in a test three inputs took 2.4x as long as one. input_mp gives each input its own
size. The output follows the layout of a spatial input (depth or pose map) at that input's scale, so a smaller
map makes a smaller figure; only references for looks (a face, clothes) can shrink without that.
Outputs: image_<seed>.png and params_<seed>.json (all effective values) per variant, plus sheet.png when
count > 1.
"""
import contextlib
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _worker import contact_sheet, fast_cuda_copies, log, seeds, serve, warn  # noqa: E402

ROOT = Path(os.environ.get("WEIGHTS_DIR", "weights"))
MODEL = ROOT / "Qwen-Image-Edit-2511"
LORA = ROOT / "Qwen-Image-Edit-2511-Lightning" / "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
STEPS, CFG = 4, 1.0
BASE_STEPS, BASE_CFG, BASE_NEGATIVE = 40, 4.0, " "  # model card of Qwen-Image-Edit-2511
MAX_MP = 1.3  # the model works at about 1 MP; above this a job gets a warning
# https://github.com/ModelTC/Qwen-Image-Lightning/blob/main/generate_with_diffusers.py
SCHEDULER = {
    "base_image_seq_len": 256,
    "base_shift": math.log(3),  # shift 3, as in the distillation
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": math.log(3),
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}


def load(lightning=True):
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline

    for path in (MODEL / "model_index.json", LORA) if lightning else (MODEL / "model_index.json",):
        if not path.exists():
            raise FileNotFoundError(f"{path} missing, install the tool on the GB10 system: "
                                    "scripts/docker.sh install qwen-image-edit")
    extra = {"scheduler": FlowMatchEulerDiscreteScheduler.from_config(SCHEDULER)} if lightning else {}
    with fast_cuda_copies():  # ~27 s with the LoRA fusion, instead of 40-65 s without mmap
        pipe = QwenImageEditPlusPipeline.from_pretrained(MODEL, dtype=torch.bfloat16, **extra).to("cuda")
    if lightning:
        # fuse on the GPU: 1 s instead of 26 s on the CPU
        pipe.load_lora_weights(LORA.parent, weight_name=LORA.name)
        pipe.fuse_lora()
        pipe.unload_lora_weights()
    return {"pipe": pipe, "lightning": lightning}


def switch(state, lightning):
    """Replace the loaded variant; the old pipeline is freed first, both do not fit side by side."""
    import torch

    log(f"reloading the model {'with' if lightning else 'without'} the Lightning LoRA")
    t = time.time()
    state.clear()
    gc.collect()
    torch.cuda.empty_cache()
    state.update(load(lightning))
    log(f"reloaded in {time.time() - t:.0f}s")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grow(mask, px):
    """Square dilation by px pixels."""
    from PIL import ImageFilter

    for _ in range(px):
        mask = mask.filter(ImageFilter.MaxFilter(3))
    return mask


def guided(pipe, image, mask, denoise, steps, generator):
    """Start latent (image 1 noised to the plan's start sigma), the sigmas to run and the mask callback."""
    import numpy as np
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_shift
    from diffusers.utils.torch_utils import randn_tensor
    from PIL import Image

    w, h = image.size
    lh, lw = h // pipe.vae_scale_factor, w // pipe.vae_scale_factor
    channels = pipe.transformer.config.in_channels // 4
    dtype = pipe.transformer.dtype
    plan = np.linspace(1.0, 1 / steps, steps)
    sigmas = plan if denoise >= 1 else np.concatenate([[denoise], plan[plan < denoise - 1e-6]])
    # the same shift the pipeline applies, to know the start sigma
    cfg = pipe.scheduler.config
    mu = calculate_shift((lh // 2) * (lw // 2), cfg.get("base_image_seq_len", 256), cfg.get("max_image_seq_len", 4096),
                         cfg.get("base_shift", 0.5), cfg.get("max_shift", 1.15))
    sched = FlowMatchEulerDiscreteScheduler.from_config(cfg)
    sched.set_timesteps(sigmas=sigmas.tolist(), mu=mu, device="cuda")
    start = float(sched.sigmas[0])

    # the same draw as the pipeline's own noise for this generator: nothing consumes it before
    noise = randn_tensor((1, 1, channels, lh, lw), generator=generator, device=torch.device("cuda"), dtype=dtype)
    noise = pipe._pack_latents(noise, 1, channels, lh, lw)
    pixels = pipe.image_processor.preprocess(image, h, w).unsqueeze(2).to("cuda", pipe.vae.dtype)
    clean = pipe._pack_latents(pipe._encode_vae_image(pixels, generator).to(dtype), 1, channels, lh, lw)
    latents = noise if denoise >= 1 and start >= 1 else (start * noise.float() + (1 - start) * clean.float()).to(dtype)

    callback = None
    if mask is not None:
        small = np.asarray(mask.resize((lw, lh), Image.BOX), dtype=np.float32) / 255
        keep = torch.from_numpy(small).to("cuda").view(1, 1, 1, lh, lw).expand(1, channels, 1, lh, lw).contiguous()
        keep = pipe._pack_latents(keep, 1, channels, lh, lw)

        def callback(p, i, t, kw):
            s = float(p.scheduler.sigmas[i + 1])
            known = s * noise.float() + (1 - s) * clean.float()
            x = kw["latents"]
            return {"latents": (keep * x.float() + (1 - keep) * known).to(x.dtype)}

    return {"latents": latents, "sigmas": sigmas.tolist(), "callback_on_step_end": callback}


@contextlib.contextmanager
def input_sizes(mps):
    """VAE-encode input image n at mps[n] megapixels instead of the pipeline's fixed 1 MP.

    The pipeline sizes each input with calculate_dimensions(CONDITION_IMAGE_SIZE, ...) and then
    calculate_dimensions(VAE_IMAGE_SIZE, ...); the n-th VAE call after a condition call is image n."""
    from diffusers.pipelines.qwenimage import pipeline_qwenimage_edit_plus as plus

    original = plus.calculate_dimensions
    seen = []

    def sized(target_area, ratio):
        if target_area == plus.CONDITION_IMAGE_SIZE:
            seen.append(None)
        elif target_area == plus.VAE_IMAGE_SIZE and seen and seen[-1] is None:
            seen[-1] = target_area
            if len(seen) <= len(mps):
                target_area = mps[len(seen) - 1] * 1024 * 1024
        return original(target_area, ratio)

    plus.calculate_dimensions = sized
    try:
        yield
    finally:
        plus.calculate_dimensions = original
    if len(seen) != len(mps) or None in seen:  # a diffusers change in how inputs are sized: fail, never ignore it
        raise RuntimeError(f"input_mp: the pipeline sized {len(seen)} inputs, expected {len(mps)}")


def run(state, params, job_dir):
    import numpy as np
    import torch
    from PIL import Image

    lightning = params.get("lightning", True)
    if state.get("lightning") != lightning:
        switch(state, lightning)
    pipe = state["pipe"]

    names = params["images"]
    images = [Image.open(job_dir / "in" / name).convert("RGB") for name in names]
    denoise = params.get("denoise", 1.0)
    mask_name = params.get("mask")
    steps = params.get("steps") or (STEPS if lightning else BASE_STEPS)
    cfg = params.get("cfg") or (CFG if lightning else BASE_CFG)
    negative = params.get("negative_prompt")
    if cfg > 1 and negative is None:
        negative = BASE_NEGATIVE  # diffusers only applies CFG with a negative prompt

    input_mp = params.get("input_mp")
    w, h = images[0].size
    mask = None
    if denoise < 1 or mask_name:
        if w % 16 or h % 16:
            raise ValueError(f"image 1 is {w}x{h}: with denoise < 1 or a mask its sides must be multiples of 16, "
                             "the output has exactly its size")
        kw = {"width": w, "height": h}
        if mask_name:
            mask = Image.open(job_dir / "in" / mask_name).convert("L")
            if mask.size != (w, h):
                raise ValueError(f"mask is {mask.size[0]}x{mask.size[1]}, image 1 is {w}x{h}: they must match")
            mask = grow(mask, params.get("mask_grow", 0))
    else:
        # diffusers derives a missing size from the last image; the documented default is the first image's ratio
        side = math.sqrt(1024 * 1024 / (w * h))  # scale to about 1 MP, sides in multiples of 32 as in diffusers
        kw = {"width": params.get("width") or round(w * side / 32) * 32,
              "height": params.get("height") or round(h * side / 32) * 32}
    warnings = []
    mp = kw["width"] * kw["height"] / 1e6
    if mp > MAX_MP:
        warnings.append(f"output {kw['width']}x{kw['height']} is {mp:.1f} MP, above {MAX_MP} MP: Qwen-Image-Edit "
                        "works at about 1 MP, quality can drop and the time grows at least with the pixel count")
    for msg in warnings:
        warn(msg)

    inputs = {name: sha256(job_dir / "in" / name) for name in dict.fromkeys(names + ([mask_name] if mask_name else []))}
    paths, outputs = [], []
    for seed in seeds(params):
        t = time.time()
        generator = torch.Generator("cuda").manual_seed(seed)
        call = {"image": images, "prompt": params["prompt"], "true_cfg_scale": cfg, "num_inference_steps": steps,
                "generator": generator, **kw}
        if cfg > 1:
            call["negative_prompt"] = negative
        if denoise < 1 or mask is not None:
            call.update(guided(pipe, images[0], mask, denoise, steps, generator))
        with input_sizes(input_mp) if input_mp else contextlib.nullcontext():
            image = pipe(**call).images[0]
        sigmas = [round(float(s), 6) for s in pipe.scheduler.sigmas]
        if mask is not None and params.get("mask_composite", True):
            m = np.asarray(mask, dtype=np.float32)[..., None] / 255
            mixed = np.asarray(image, dtype=np.float32) * m + np.asarray(images[0], dtype=np.float32) * (1 - m)
            image = Image.fromarray(np.clip(np.rint(mixed), 0, 255).astype(np.uint8))
        path = job_dir / "out" / f"image_{seed}.png"
        image.save(path)
        record = {
            "file": path.name, "seed": seed, "prompt": params["prompt"],
            "negative_prompt": negative if cfg > 1 else None, "images": names, "mask": mask_name,
            "inputs_sha256": inputs, "width": kw["width"], "height": kw["height"], "lightning": lightning,
            "steps": steps, "steps_run": len(sigmas) - 1, "cfg": cfg, "denoise": denoise,
            "start_sigma": sigmas[0], "sigmas": sigmas, "mask_grow": params.get("mask_grow", 0) if mask_name else None,
            "mask_composite": params.get("mask_composite", True) if mask_name else None,
            "input_mp": input_mp, "warnings": warnings,
            "seconds": round(time.time() - t, 1),
        }
        (job_dir / "out" / f"params_{seed}.json").write_text(json.dumps(record, indent=2) + "\n")
        log(f"{path.name} in {time.time() - t:.1f}s ({len(sigmas) - 1} steps)")
        paths.append(path)
        outputs += [path.name, f"params_{seed}.json"]
    if len(paths) > 1:
        outputs.append(contact_sheet(paths, job_dir / "out" / "sheet.png"))
    return outputs


if __name__ == "__main__":
    serve(load, run)
