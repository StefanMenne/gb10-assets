# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "soundfile>=0.13", "scipy>=1.11", "pillow>=10"]
# ///
"""Local steps of the sounds skill: look at, split, trim, loop and encode the WAVs of generate_sound.

Run with `uv run sounds.py COMMAND ...` (uv installs the dependencies above). Levels are in dB relative to the
loudest 20 ms of the file, so they do not depend on how loud the clip is.

    view FILE... --out PNG [--split]         waveform envelope and spectrogram per file, to look at instead of
                                              listening; --split marks the segments `split` would cut
    split FILE... --out DIR                  cut a recording of separate events (steps, hits, clicks) into one
          [--threshold -24 --release -50]     WAV per event: an event starts where the envelope rises above
          [--min-sep 0.15 --min-len 0.01]     --threshold and ends where it falls below --release (both kept
          [--max-len 2 --pre 0.005]           above the noise floor); an onset closer than --min-sep to the
          [--peak -1] [--name NAME]           previous one joins it. Prints start, length and peak of each event
                                              and flags events longer than --max-len (probably two merged).
                                              Outputs <file>_<NN>.wav, with --name NAME_<NN>.wav numbered
                                              through all input files
    trim FILE... --out DIR [--threshold -50 --pad 0.02]   cut silence at the start and end
    loop FILE --out OUT.wav [--start 1 --length 8 --crossfade 1]   seamless loop: --length seconds from --start,
                                              its end crossfaded into its beginning (equal power); warns when
                                              its level rises and falls over the loop (pulsing)
    encode FILE... --out DIR --format ogg|opus|mp3|flac [--rate 44100] [--quality 0.6]
                                              compress as the last step: ogg (Vorbis) for game engines such as
                                              Godot and for loops, mp3 for one-shots in the browser, opus (48 kHz
                                              only) smallest, flac lossless. MP3 adds silence at the start and end
                                              (encoder delay and padding), so an MP3 loop has an audible gap

Every command writes new files and keeps the input. Outputs of split are in time order.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HOP = 0.005    # s, envelope step
WIN = 0.020    # s, envelope window
FADE_IN = 0.002
FADE_OUT = 0.010
PULSE_WINDOW = 0.5  # s, blocks for the level spread of a loop
PULSE_DB = 5.0      # level spread above which a loop pulses


def envelope_db(x: np.ndarray, sr: int) -> np.ndarray:
    """RMS every HOP over a WIN window centered on it, in dB relative to the loudest window (0 dB = loudest,
    floor -120). Frame i is the time i * HOP."""
    hop, win = max(1, int(HOP * sr)), max(1, int(WIN * sr))
    padded = np.concatenate([np.zeros(win // 2), x.astype(np.float64) ** 2, np.zeros(win)])
    csum = np.concatenate([[0.0], np.cumsum(padded)])
    starts = np.arange(0, len(x), hop)
    rms = np.sqrt((csum[starts + win] - csum[starts]) / win)
    db = 20 * np.log10(np.maximum(rms, 1e-12))
    return np.maximum(db - db.max(), -120.0)


def noise_floor(env: np.ndarray) -> float:
    """Level of the quietest tenth of the file: the background noise, in dB relative to the loudest point."""
    return float(np.percentile(env, 10))


def events(env: np.ndarray, threshold: float = -24, release: float = -50, min_sep: float = 0.15,
           min_len: float = 0.01) -> list[tuple[int, int]]:
    """Envelope frames [start, end) of separate events. One starts where the envelope rises above `threshold`
    and lasts until it falls below `release`; both are raised to 12 and 6 dB above the noise floor when the
    recording has audible background noise. Inside a decaying event a new one starts when the envelope jumps up
    by more than 10 dB within 20 ms (fast steps whose tails overlap). An onset less than `min_sep` after the
    previous one belongs to it (heel and clank of one armored step); events shorter than `min_len` are dropped."""
    floor = noise_floor(env)
    threshold, release = max(threshold, floor + 12), max(release, floor + 6)
    out: list[list[int]] = []
    i, n = 0, len(env)
    rise, sep = max(1, round(0.020 / HOP)), max(1, round(min_sep / HOP))
    while i < n:
        if env[i] < threshold:
            i += 1
            continue
        start, j = i, i + 1
        while j < n and env[j] >= release:
            if j - start >= sep and env[j] >= threshold and env[j] - env[j - rise] > 10:
                break  # a new onset in the tail of this event
            j += 1
        if out and start - out[-1][0] < sep:
            out[-1][1] = j
        else:
            out.append([start, j])
        i = j
    return [(s, e) for s, e in out if (e - s) * HOP >= min_len]


def fade(x: np.ndarray, sr: int, fin: float = FADE_IN, fout: float = FADE_OUT) -> np.ndarray:
    x = x.astype(np.float32).copy()
    a, b = min(len(x), int(fin * sr)), min(len(x), int(fout * sr))
    if a:
        x[:a] *= np.linspace(0, 1, a, dtype=np.float32)
    if b:
        x[-b:] *= np.linspace(1, 0, b, dtype=np.float32)
    return x


def to_peak(x: np.ndarray, peak_db: float | None) -> np.ndarray:
    m = float(np.abs(x).max()) if len(x) else 0.0
    return x if peak_db is None or m == 0 else x * (10 ** (peak_db / 20) / m)


def make_loop(x: np.ndarray, sr: int, start: float, length: float, crossfade: float) -> np.ndarray:
    """`length` seconds from `start` that repeat without a seam: the `crossfade` seconds after the loop end are
    mixed into its beginning with equal-power fades, so the last sample of the loop continues into the first."""
    s, n, c = int(start * sr), int(length * sr), int(crossfade * sr)
    if c > n:
        raise ValueError("crossfade must not be longer than the loop")
    if s + n + c > len(x):
        raise ValueError(f"needs {start + length + crossfade:.2f} s of audio, the file has {len(x) / sr:.2f} s")
    body = x[s:s + n].astype(np.float64).copy()
    tail = x[s + n:s + n + c].astype(np.float64)
    t = np.linspace(0, np.pi / 2, c, endpoint=False)
    body[:c] = body[:c] * np.sin(t) + tail * np.cos(t)
    return body.astype(np.float32)


def silence_bounds(env: np.ndarray, threshold: float) -> tuple[int, int] | None:
    loud = np.flatnonzero(env >= threshold)
    return None if not len(loud) else (int(loud[0]), int(loud[-1]) + 1)


# ---------------------------------------------------------------- file commands

def read(path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def write(path: Path, x: np.ndarray, sr: int) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1, 1), sr, subtype="PCM_16")


def peak_dbfs(x: np.ndarray) -> float:
    return 20 * np.log10(max(float(np.abs(x).max()), 1e-9))


def cmd_split(a) -> None:
    n = 0
    for f in a.files:
        x, sr = read(f)
        env = envelope_db(x, sr)
        found = events(env, a.threshold, a.release, a.min_sep, a.min_len)
        print(f"{Path(f).name}: {len(found)} events, noise floor {noise_floor(env):.0f} dB")
        hop = int(HOP * sr)
        for k, (s, e) in enumerate(found, 1):
            seg = x[max(0, s * hop - int(a.pre * sr)):min(len(x), e * hop + int(WIN / 2 * sr))]
            seg = to_peak(fade(seg, sr), a.peak)
            n += 1
            out = Path(a.out) / (f"{a.name}_{n:02d}.wav" if a.name else f"{Path(f).stem}_{k:02d}.wav")
            write(out, seg, sr)
            flag = "  LONG: two events merged? raise --release" if len(seg) / sr > a.max_len else ""
            print(f"  {out.name}  start {s * HOP:6.2f} s  length {len(seg) / sr:5.2f} s  "
                  f"peak {peak_dbfs(seg):6.1f} dBFS{flag}")


def cmd_trim(a) -> None:
    for f in a.files:
        x, sr = read(f)
        env = envelope_db(x, sr)
        b = silence_bounds(env, a.threshold)
        if b is None:
            print(f"{Path(f).name}: silent, skipped")
            continue
        hop = int(HOP * sr)
        pad = int(a.pad * sr)
        s, e = max(0, b[0] * hop - pad), min(len(x), b[1] * hop + int(WIN / 2 * sr) + pad)
        out = Path(a.out) / Path(f).name
        write(out, fade(x[s:e], sr), sr)
        print(f"{out}: {s / sr:.2f}-{e / sr:.2f} s of {len(x) / sr:.2f} s")


def level_spread(x: np.ndarray, sr: int, window: float = PULSE_WINDOW) -> float:
    """dB between the 10 % and 90 % quantiles of the level over `window` blocks: how much the loudness rises and
    falls. Long blocks ignore the grain of rattling or crackling (many short peaks at an even level)."""
    n = int(window * sr)
    blocks = x[:len(x) // n * n].astype(np.float64).reshape(-1, n)
    if len(blocks) < 2:
        return 0.0
    db = 10 * np.log10((blocks ** 2).mean(axis=1) + 1e-12)
    return float(np.percentile(db, 90) - np.percentile(db, 10))


def cmd_loop(a) -> None:
    x, sr = read(a.file)
    y = make_loop(x, sr, a.start, a.length, a.crossfade)
    write(Path(a.out), y, sr)
    spread = level_spread(y, sr)
    warn = (f"  PULSING: above {PULSE_DB:.0f} dB the loudness rises and falls, the loop may pulse audibly; try "
            "another --start, a longer --length or another seed") if spread > PULSE_DB else ""
    print(f"{a.out}: {len(y) / sr:.2f} s loop, peak {peak_dbfs(y):.1f} dBFS, level spread {spread:.1f} dB "
          f"over {PULSE_WINDOW} s blocks{warn}")
    print("  export loops as ogg or opus: MP3 adds silence at the start and end, an audible gap in a loop")


def cmd_encode(a) -> None:
    import soundfile as sf

    formats = {"ogg": ("OGG", "VORBIS", ".ogg"), "opus": ("OGG", "OPUS", ".opus"),
               "mp3": ("MP3", "MPEG_LAYER_III", ".mp3"), "flac": ("FLAC", "PCM_16", ".flac")}
    fmt, subtype, ext = formats[a.format]
    for f in a.files:
        x, sr = read(f)
        rate = a.rate or sr
        if a.format == "opus" and rate not in (8000, 12000, 16000, 24000, 48000):
            sys.exit("opus needs 8000, 12000, 16000, 24000 or 48000 Hz")
        if rate != sr:
            from math import gcd

            from scipy.signal import resample_poly

            g = gcd(rate, sr)
            x = resample_poly(x, rate // g, sr // g).astype(np.float32)
        out = Path(a.out) / (Path(f).stem + ext)
        out.parent.mkdir(parents=True, exist_ok=True)
        kw = {} if a.format == "flac" else {"compression_level": 1 - a.quality}
        sf.write(str(out), np.clip(x, -1, 1), rate, format=fmt, subtype=subtype, **kw)
        print(f"{out}: {out.stat().st_size / 1024:.0f} KB ({Path(f).stat().st_size / 1024:.0f} KB before)")
    if a.format == "mp3":
        print("note: MP3 adds silence at the start and end (encoder delay and padding); for loops use ogg or opus")


def cmd_view(a) -> None:
    from PIL import Image, ImageDraw

    width, env_h, spec_h, label_h = 1000, 70, 110, 16
    rows = []
    for f in a.files:
        x, sr = read(f)
        env = envelope_db(x, sr)
        row = Image.new("RGB", (width, label_h + env_h + spec_h), "black")
        d = ImageDraw.Draw(row)
        found = events(env, a.threshold, a.release, a.min_sep, a.min_len) if a.split else []
        d.text((4, 2), f"{Path(f).name}  {len(x) / sr:.2f} s  peak {peak_dbfs(x):.1f} dBFS"
               + (f"  {len(found)} events" if a.split else ""), fill="white")
        # envelope (0 dB at the top, -60 dB at the bottom), time scaled to the width
        cols = np.linspace(0, len(env), width + 1).astype(int)
        for c in range(width):
            v = env[cols[c]:max(cols[c + 1], cols[c] + 1)].max()
            h = int(np.clip((v + 60) / 60, 0, 1) * env_h)
            d.line([(c, label_h + env_h), (c, label_h + env_h - h)], fill=(90, 170, 255))
        for k, (s, e) in enumerate(found, 1):
            x0, x1 = s * width / len(env), e * width / len(env)
            d.rectangle([x0, label_h, x1, label_h + env_h], outline=(255, 160, 0))
            d.text((x0 + 2, label_h + 1), str(k), fill=(255, 160, 0))
        # spectrogram 0-16 kHz, 80 dB range
        n = 1024
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, n)), n)[::max(1, len(x) // width)][:width]
        spec = 20 * np.log10(np.abs(np.fft.rfft(frames * np.hanning(n))) + 1e-9).T
        spec = spec[:int(16000 / (sr / n))][::-1]
        spec = np.clip((spec - spec.max() + 80) / 80, 0, 1)
        row.paste(Image.fromarray((spec * 255).astype(np.uint8)).resize((width, spec_h)).convert("RGB"),
                  (0, label_h + env_h))
        rows.append(row)
    sheet = Image.new("RGB", (width, sum(r.height + 4 for r in rows)), (40, 40, 40))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height + 4
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out)
    print(a.out)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="sounds.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def detection(q):
        q.add_argument("--threshold", type=float, default=-24, help="dB below the loudest point that starts an event")
        q.add_argument("--release", type=float, default=-50, help="dB below the loudest point that ends an event")
        q.add_argument("--min-sep", type=float, default=0.15, help="s; an onset closer to the previous one joins it")
        q.add_argument("--min-len", type=float, default=0.01, help="s; shorter events are dropped")

    q = sub.add_parser("view")
    q.add_argument("files", nargs="+")
    q.add_argument("--out", required=True)
    q.add_argument("--split", action="store_true", help="mark the events split would cut")
    detection(q)
    q = sub.add_parser("split")
    q.add_argument("files", nargs="+")
    q.add_argument("--out", required=True)
    detection(q)
    q.add_argument("--max-len", type=float, default=2.0, help="s; longer events are flagged")
    q.add_argument("--pre", type=float, default=0.005, help="s kept before the onset")
    q.add_argument("--peak", type=float, help="normalize every event to this peak in dBFS, e.g. -1")
    q.add_argument("--name", help="output names NAME_01.wav, NAME_02.wav ... through all input files")
    q = sub.add_parser("trim")
    q.add_argument("files", nargs="+")
    q.add_argument("--out", required=True)
    q.add_argument("--threshold", type=float, default=-50)
    q.add_argument("--pad", type=float, default=0.02, help="s of silence kept at both ends")
    q = sub.add_parser("loop")
    q.add_argument("file")
    q.add_argument("--out", required=True)
    q.add_argument("--start", type=float, default=1.0, help="s; skip the beginning, where the sound starts up")
    q.add_argument("--length", type=float, default=8.0)
    q.add_argument("--crossfade", type=float, default=1.0)
    q = sub.add_parser("encode")
    q.add_argument("files", nargs="+")
    q.add_argument("--out", required=True)
    q.add_argument("--format", required=True, choices=["ogg", "opus", "mp3", "flac"])
    q.add_argument("--rate", type=int, help="sample rate, e.g. 44100; default: keep 48000")
    q.add_argument("--quality", type=float, default=0.6, help="0 (smallest) .. 1 (best); not for flac")

    a = p.parse_args(argv)
    {"view": cmd_view, "split": cmd_split, "trim": cmd_trim, "loop": cmd_loop, "encode": cmd_encode}[a.cmd](a)


if __name__ == "__main__":
    main()
