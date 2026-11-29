"""MOSS-SoundEffect v2.0 worker: sound effects and ambience from a text prompt (English or Chinese).

Weights (download.sh): $WEIGHTS_DIR/MOSS-SoundEffect-v2.0, a diffusers-style directory (DiT, Qwen3 text encoder,
DAC VAE). The pipeline always denoises 30 s and crops to the requested length, so every clip takes the same time
(~37 s at 100 steps on GB10), whatever its duration.
torch.compile is off: upstream compiles the DiT with Triton CUDA graphs, which on GB10 needs a CUDA 13 ptxas
(Triton 3.5 brings 12.8, which does not know sm_121a), and saves only ~10 % per clip after ~75 s of compiling
on the first one, i.e. after every model switch.
The model's float output can exceed 1.0; with normalize (default) every clip is scaled to a peak of -1 dBFS
before it is written, otherwise only clips above full scale are scaled down to it.
Outputs: sound_<NN>_<seed>.wav per prompt (NN = 01, 02 ... in input order) and variant, 48 kHz mono 16 bit.
"""
import os
import sys
import time
from pathlib import Path

os.environ["TORCHDYNAMO_DISABLE"] = "1"  # before torch is imported, see above

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _worker import fast_cuda_copies, log, seeds, serve  # noqa: E402

MODEL = Path(os.environ.get("WEIGHTS_DIR", "weights")) / "MOSS-SoundEffect-v2.0"
STEPS, CFG_SCALE, SIGMA_SHIFT = 100, 4.0, 5.0  # upstream defaults
PEAK = 10 ** (-1 / 20)  # -1 dBFS


def load():
    import torch
    from moss_soundeffect_v2 import MossSoundEffectPipeline

    if not (MODEL / "transformer" / "diffusion_pytorch_model.safetensors").exists():
        raise FileNotFoundError(f"{MODEL} incomplete, install the tool on the GB10 system: "
                                "scripts/docker.sh install moss-sfx")
    with fast_cuda_copies():
        return MossSoundEffectPipeline.from_pretrained(str(MODEL), torch_dtype=torch.bfloat16, device="cuda")


def run(model, params, job_dir):
    import soundfile as sf

    seconds = params.get("duration_s", 10.0)
    normalize = params.get("normalize", True)
    names, variants = [], seeds(params)
    for i, prompt in enumerate(params["prompts"], 1):
        for seed in variants:
            t = time.time()
            audio = model(prompt=prompt, seconds=seconds, num_inference_steps=STEPS, cfg_scale=CFG_SCALE,
                          sigma_shift=SIGMA_SHIFT, seed=seed, progress_bar_cmd=lambda x: x)
            wav = audio[0, 0].float().cpu().numpy()
            peak = float(abs(wav).max())
            if peak > 0 and (normalize or peak > 1.0):
                wav = wav * (PEAK if normalize else 1.0) / peak
            path = job_dir / "out" / f"sound_{i:02d}_{seed}.wav"
            sf.write(path, wav, model.sample_rate, subtype="PCM_16")
            names.append(path.name)
            log(f"{path.name}: {len(wav) / model.sample_rate:.1f}s audio (model peak {peak:.2f}) "
                f"in {time.time() - t:.1f}s")
    return names


if __name__ == "__main__":
    serve(load, run)
