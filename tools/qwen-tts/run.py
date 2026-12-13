"""Qwen3-TTS 1.7B worker: text to speech with a designed voice (VoiceDesign) or a cloned voice (Base).

Weights: $WEIGHTS_DIR/Qwen3-TTS-12Hz-1.7B-VoiceDesign and .../Qwen3-TTS-12Hz-1.7B-Base (download.sh),
both loaded at start (2 x 4.5 GB bf16), because designing a voice and then cloning it is the usual workflow.
VoiceDesign takes voice_description; cloning takes reference_audio plus optionally reference_text (without the
transcript only the speaker embedding is used). The clone prompt is built once per job.

Long texts: one generate call ends after max_new_tokens (2048 codec tokens at 12 Hz, ~170 s) and gets less stable
long before that, so a text longer than CHUNK_CHARS is split at sentence ends (paragraphs first) and spoken in
chunks, BATCH chunks per generate call; the chunks are joined with their edge silence trimmed and a pause of
SENTENCE_PAUSE_S between them (PARAGRAPH_PAUSE_S at a blank line). With voice_description the first chunk is
kept short (FIRST_CHUNK_CHARS) and designed, the other chunks clone the voice of that first chunk: VoiceDesign
draws a new voice on every call, the clone keeps it.
Outputs: speech_<NN>_<seed>.wav per text (NN = 01, 02 ... in input order) and variant; with voice_description and
a text of one chunk also speech_<NN>_<seed>.txt holding the spoken text, so a designed voice can serve directly
as a clone reference.
"""
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _worker import fast_cuda_copies, log, seeds, serve  # noqa: E402

ROOT = Path(os.environ.get("WEIGHTS_DIR", "weights"))
DESIGN = ROOT / "Qwen3-TTS-12Hz-1.7B-VoiceDesign"
BASE = ROOT / "Qwen3-TTS-12Hz-1.7B-Base"
# ISO 639-1 codes of the request -> Qwen3-TTS language names
LANGUAGES = {"auto": "Auto", "de": "German", "en": "English", "es": "Spanish", "fr": "French", "it": "Italian",
             "ja": "Japanese", "ko": "Korean", "pt": "Portuguese", "ru": "Russian", "zh": "Chinese"}

CHUNK_CHARS = 350        # ~25 s of speech; CJK characters count 3, see _weight
FIRST_CHUNK_CHARS = 200  # designed chunk = clone reference of the rest, ~12 s (references: 3-20 s)
BATCH = 8                # chunks per generate call
SENTENCE_PAUSE_S, PARAGRAPH_PAUSE_S = 0.35, 0.8
SILENCE = 10 ** (-45 / 20)  # edge trimming threshold, -45 dBFS
KEEP_S = 0.04               # silence kept at a trimmed edge

_SENTENCE_END = re.compile(r"(?<=[.!?…:;])[\"'»«“”’)\]]*\s+|(?<=[。！？；])")
_CLAUSE_END = re.compile(r"(?<=[,，、–—])\s*")
_CJK = re.compile(r"[　-鿿가-힯＀-￯]")


def _weight(text):
    """Length in Latin-character equivalents: a CJK character is spoken about as long as three letters."""
    return len(text) + 2 * len(_CJK.findall(text))


def _pieces(text, pattern, limit):
    """Splits text at pattern into pieces of at most limit (at spaces, or hard, when that is not enough)."""
    out = []
    for part in (p for p in pattern.split(text) if p and p.strip()):
        while _weight(part) > limit:
            cut = part.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit
                while cut > 1 and _weight(part[:cut]) > limit:
                    cut -= 1
            out.append(part[:cut].strip())
            part = part[cut:].strip()
        if part.strip():
            out.append(part.strip())
    return out


def split_text(text, limit=CHUNK_CHARS, first_limit=None):
    """Chunks of at most limit characters, cut at sentence ends where possible, as (chunk, paragraph_end) pairs.

    Paragraphs are separated by blank lines; single line breaks (hard-wrapped text files) are spaces. A sentence
    longer than limit is cut at commas, then at spaces. first_limit (optional) applies to the first chunk only."""
    chunks = []
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text.replace("\r\n", "\n"))]
    for para in (p for p in paragraphs if p):
        current = ""
        for sentence in _pieces(para, _SENTENCE_END, 10**9):
            cap = first_limit if first_limit and not chunks else limit
            units = [sentence] if _weight(sentence) <= cap else _pieces(sentence, _CLAUSE_END, cap)
            for unit in units:
                cap = first_limit if first_limit and not chunks else limit
                space = "" if not current or (_CJK.match(current[-1]) and _CJK.match(unit[0])) else " "
                joined = current + space + unit
                if current and _weight(joined) > cap:
                    chunks.append((current, False))
                    current = unit
                else:
                    current = joined
        if current:
            chunks.append((current, False))
        chunks[-1] = (chunks[-1][0], True)
    return chunks


def trim(wav, sr):
    """wav without its silent start and end (KEEP_S of them stay)."""
    import numpy as np

    loud = np.flatnonzero(np.abs(wav) > SILENCE)
    if not len(loud):
        return wav[:0]
    keep = int(KEEP_S * sr)
    return wav[max(0, loud[0] - keep):loud[-1] + keep + 1]


def join(parts, sr):
    """(wav, paragraph_end) pairs into one wav with pauses between them."""
    import numpy as np

    out = []
    for k, (wav, para_end) in enumerate(parts):
        out.append(trim(wav, sr))
        if k < len(parts) - 1:
            out.append(np.zeros(int((PARAGRAPH_PAUSE_S if para_end else SENTENCE_PAUSE_S) * sr), dtype=wav.dtype))
    return np.concatenate(out)


def load():
    import torch
    from qwen_tts import Qwen3TTSModel

    for path in (DESIGN, BASE):
        if not (path / "model.safetensors").exists():
            raise FileNotFoundError(f"{path} missing, install the tool on the GB10 system: "
                                    "scripts/docker.sh install qwen-tts")
    # sdpa: flash-attn has no aarch64 wheels
    kw = {"device_map": "cuda", "dtype": torch.bfloat16, "attn_implementation": "sdpa"}
    with fast_cuda_copies():  # ~3 s instead of ~60 s
        return {"design": Qwen3TTSModel.from_pretrained(str(DESIGN), **kw),
                "base": Qwen3TTSModel.from_pretrained(str(BASE), **kw)}


def run(models, params, job_dir):
    import soundfile as sf
    import torch

    language = LANGUAGES[params.get("language", "auto")]
    design = params.get("voice_description")
    clone_prompt = None
    if not design:
        ref_text = params.get("reference_text")
        clone_prompt = models["base"].create_voice_clone_prompt(
            ref_audio=str(job_dir / "in" / params["reference_audio"]), ref_text=ref_text,
            x_vector_only_mode=ref_text is None)

    names, variants, texts = [], seeds(params), params["texts"]
    for i, text in enumerate(texts, 1):
        chunks = split_text(text, first_limit=FIRST_CHUNK_CHARS if design else None)
        if not chunks:
            raise ValueError(f"text {i} has nothing to speak")
        if len(chunks) > 1:
            log(f"text {i}: {len(text)} characters in {len(chunks)} chunks")
        for seed in variants:
            t = time.time()
            torch.manual_seed(seed)
            prompt = clone_prompt
            wavs = []
            if design:
                out, sr = models["design"].generate_voice_design(text=chunks[0][0], language=language, instruct=design)
                wavs.append(out[0])
                if len(chunks) > 1:  # the rest in the voice of the first chunk
                    prompt = models["base"].create_voice_clone_prompt(ref_audio=(out[0], sr), ref_text=chunks[0][0])
            rest = [c for c, _ in chunks[len(wavs):]]
            for k in range(0, len(rest), BATCH):
                out, sr = models["base"].generate_voice_clone(text=rest[k:k + BATCH], language=language,
                                                              voice_clone_prompt=prompt)
                wavs += out
                log(f"speech_{i:02d}_{seed}: chunk {len(wavs)}/{len(chunks)}, {time.time() - t:.0f}s")
            audio = wavs[0] if len(wavs) == 1 else join(list(zip(wavs, (e for _, e in chunks))), sr)
            path = job_dir / "out" / f"speech_{i:02d}_{seed}.wav"
            sf.write(path, audio, sr)
            names.append(path.name)
            if design and len(chunks) == 1:
                path.with_suffix(".txt").write_text(text + "\n")
                names.append(path.with_suffix(".txt").name)
            log(f"{path.name}: {len(audio) / sr:.1f}s audio in {time.time() - t:.1f}s")
    return names


if __name__ == "__main__":
    serve(load, run)
