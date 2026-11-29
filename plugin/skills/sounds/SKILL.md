---
name: sounds
description: "Create sound effects and ambience for games with the gb10-assets tool generate_sound (MOSS-SoundEffect v2.0) and the bundled sounds.py: one-shots such as footsteps, hits, impacts, clicks and UI sounds cut from one recording into many variants, seamless loops (rolling, engines, fire, wind, rain, room tones), trimming, looking at sounds as waveform and spectrogram, and export as OGG, MP3, Opus or FLAC. Use when the user wants sound effects, SFX, footsteps, UI sounds, ambience or loops for a game, a video or a web page."
---

# Sounds for games

`generate_sound` makes 48 kHz mono WAVs, each normalized to a peak of -1 dBFS. The model always generates 30 s
and cuts to `duration_s`, so **every clip takes ~40 s whatever its length**: a 1 s sound costs as much as 30 s.
Put all prompts of a task into one call (max 64; the model loads once) and use `count` for variants.

Run `scripts/sounds.py` from this skill's directory with `uv run <skill dir>/scripts/sounds.py COMMAND ...` (uv
installs its dependencies). `uv run sounds.py --help` lists all options.

## Prompts

English, one sound source per prompt: what makes the sound, its material, the action and the pace, e.g. "Slow
footsteps of a knight in plate armor on a stone floor". Words for the recording ("dry", "no reverb") made no
visible difference in tests; add them only if a result sounds too roomy.

| Goal | Ask for | Then |
|---|---|---|
| one-shots: steps, hits, impacts, clicks, UI sounds | a **series**: "..., clearly separated single steps with pauses in between", `duration_s` 20-30 | `split` |
| loop: rolling, engine, fire, wind, rain, crowd, room tone | a steady sound: "... rolling steadily", `duration_s` 20-30 | `loop` |
| a sound with a start and an end: door, explosion, spell | the whole event, `duration_s` a bit longer than it | `trim` |

**Do not ask for a single short event** ("a single footstep", 1-2 s): in tests none of four came out as one
clean step (several steps, background noise). A 20 s series gave 23-25 separate steps, 5-7 sword hits or 14
clicks, i.e. many variants from one clip.

## Look at the result

You cannot listen, the user can. Look at every take before using it:

```
uv run sounds.py view sound_*.wav --out view.png --split
```

and read `view.png`: per file the level envelope (top) and a spectrogram 0-16 kHz (bottom); `--split` boxes and
numbers the events `split` would cut. A good series shows separate peaks on a black background. A take with a
grey band all over the spectrogram has background noise: `split` also prints the noise floor, above about
-60 dB use another seed. Then ask the user to listen to the chosen files.

## One-shots: split

```
uv run sounds.py split sound_01_*.wav --out steps/ --name step [--peak -1]
```

writes `steps/step_01.wav`, `step_02.wav` ... (numbered through all input files; without `--name`
`<file>_<NN>.wav`), one file per event with short fades, and prints start, length and peak of each: drop
outliers such as much quieter events.
Without `--peak` the events keep their levels relative to each other (a soft and a hard step), with `--peak -1`
all are equally loud. If two events are merged (flagged LONG) raise `--release` (e.g. -40); if one event is
cut into two, raise `--min-sep` (default 0.15 s: an armored step has a heel and a clank). Very short clicks are
kept down to `--min-len` 0.01 s. Pick the variants the user likes and drop the rest.

In the game, play a random variant each time and vary it slightly (pitch about ±5 %, volume about ±2 dB), so
repeated steps do not sound mechanical.

## Loops

```
uv run sounds.py loop sound_02_1.wav --out wheels_loop.wav --start 2 --length 8 --crossfade 1
```

takes `--length` seconds from `--start` (skip the first seconds: clips fade in and out) and crossfades its end
into its beginning, so it repeats without a click. It prints the level spread over 0.5 s blocks and warns
above 5 dB: then the loudness rises and falls and the loop may pulse; take another part (`--start`), a longer
`--length` or another seed. The grain of rattling or crackling does not count. Longer loops (10-20 s) repeat
less noticeably. Export loops as OGG or Opus, never MP3 (see below).

## Trim and export

- `uv run sounds.py trim FILE... --out DIR` cuts silence at the start and end (`--threshold -50` dB).
- `uv run sounds.py encode FILE... --out DIR --format ogg` compresses, always as the **last** step (never cut
  or loop a compressed file): `ogg` (Vorbis) for Godot, Unity and other engines, `opus` the smallest (48 kHz
  only), `flac` lossless, `mp3` only for one-shots: MP3 (like AAC/M4A) adds silence at the start and end, so
  an MP3 loop has an audible gap; OGG and Opus store the exact length. `--rate 44100` resamples, `--quality`
  0-1 (default 0.6). An 8 s loop shrinks from 750 KB to about 120 KB as OGG.

`generate_sound` normalizes every clip, so ambience is as loud as a hit; set the levels in the game. With
`normalize=False` a clip keeps the model's level (only clips above full scale are scaled down).
