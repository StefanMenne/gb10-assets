---
name: video
description: "Create videos with sound on the gb10-assets server with LTX-2.5 (generate_video, audio_to_video, control_video, retake_video): from text, from a start image, between keyframes, for a given voice or song, with the motion of a control video (depth, edges, pose), or by regenerating a segment of a video; colors matched to the keyframe images afterwards (colormatch.py, also for old videos). Use when the user wants a video clip, an animated scene, a cutscene, a trailer shot, a talking or singing person, a figure that moves like a given video or animation, wants to fix part of a video or needs its colors to match the keyframe images exactly."
---

# Video with sound (LTX-2.5)

Every video job takes minutes and loads ~50 GB of weights once: put all variants into one call (`count`, max 8)
instead of several calls, then `fetch_result(job_id, target_dir, wait=600)`. Each variant is a
`video_<seed>.mp4` (H.264 + AAC) plus `video_<seed>.jpg` with four frames; look at the jpg with the Read tool,
you cannot play the mp4.

## Pick the tool

| Goal | Tool | Inputs |
|---|---|---|
| scene from text | `generate_video` | `prompt` |
| animate a picture | `generate_video` | `prompt` + `images` = [first frame] |
| from A to B | `generate_video` | `images` = [first, last] (up to 4 keyframes, spread evenly) |
| person speaks or sings a recording | `audio_to_video` | `audio` (+ `image` as first frame) |
| figure from an image moves exactly like a guide | `control_video` | `control_video` (depth, canny or pose) + `image` |
| fix or change 2-4 s of a clip | `retake_video` | `video`, `start_s`, `end_s`, `prompt` |

## Prompts

LTX-2.5 was trained on long, objective captions of real videos; a prompt written like such a caption works
much better than a short wish or a list of keywords. Turn the user's request into one (rules distilled from
Lightricks' own prompt-rewriting instructions):

- English, one continuous paragraph of about 150-220 words; no lists, labels ("Audio:"), timestamps or cuts
- start with the subject or action itself, not "The scene opens…", "We see…", "There is…"
- describe what is visible and audible, not feelings: "his eyebrows angle downward and his lips are pressed
  together", not "he looks sad"
- concrete look: setting, materials, textures, colors, light, positions; people with apparent age, build, hair,
  clothing and posture, kept consistent when there are several
- in the prose, exactly one shot type (extreme wide / wide / medium / medium close-up / close-up / extreme
  close-up), the camera motion ("the camera slowly dollies in"; if none, "the camera remains static") and the
  viewpoint (front-facing, side view, low-angle, top-down, …)
- the action in real-time order with transitions ("Initially…", "A moment later…", "Simultaneously…"); keep
  every requested action moving
- the full soundscape woven in: ambience, effects, music (kind, mood, volume) and dialogue quoted exactly with
  the tone of voice ("she says in a calm voice: \"We have to go.\""); the audio is generated from the prompt,
  so silence in the prompt means random sound
- plain visual quality words fit in ("soft natural light", "crisp detail", "film-grade color"), but no new
  objects or actions the user did not ask for
- say what should be there, not what should not: there is no negative prompt (the distilled model runs
  without guidance), and "no text" can just as well bring text in

Example, for "a cat jumps onto a kitchen table":

> A gray tabby cat with white paws crouches on the tiled floor of a sunlit kitchen, its tail flicking slowly
> as it stares up at a wooden table set with a blue ceramic bowl and a folded linen napkin. A medium shot
> frames the cat and the table edge from a low side view, and the camera remains static. Initially the cat
> shifts its weight onto its hind legs, its ears pointed forward; a moment later it springs upward, front paws
> stretched out, and lands softly on the tabletop beside the bowl, its claws briefly scraping the wood. It
> settles, sniffs the rim of the bowl and sits down, its tail curling around its paws. Warm morning light
> falls through a window on the left, casting soft shadows across the table, with crisp detail in the fur and
> the grain of the wood. The audio carries the quiet hum of a refrigerator, distant birdsong through the
> window, a light thump as the cat lands, a short scrape of claws and a faint clink as its whisker brushes
> the bowl.

With a start image, open with what the image shows (same subject, framing and viewpoint) and never contradict
it, then tell the motion that follows; with several keyframes, describe the motion between them.

`control_video`: describe the look (subject, style, setting, light, sound), not the motion; the control video
gives it.

`retake_video` needs the whole scene in the time range (setting, people, the new action and sound), not only
the change; a prompt about the change alone barely alters the video. `regenerate` `video` keeps the audio,
`audio` keeps the picture.

## Size and length

Memory limits the length per size (measured on the GB10; 1536x1024 for 10 s runs out of memory):

| Size | Longest clip at 24 fps |
|---|---|
| 1536x1024 or 1024x1536 (default) | 6 s |
| 1280x832 | 9 s |
| 1024x704 | 13 s |
| 1024x576 | 16 s |
| 768x512 | 20 s |

- `duration_s` 1-20; default predicted from the prompt, capped to what fits the size (5 s with keyframes, the
  audio length for `audio_to_video`)
- default 1536x1024 or the aspect ratio of the first image; for a longer `duration_s` without a size the server
  picks a smaller size that fits. An explicit size with a too long `duration_s` is rejected with the limit, so
  pick a pair from the table. Sides are multiples of 64. For a quick draft use 768x512, then the final size
- higher `fps` means more frames: at 48 fps half the length fits
- `count` does not add memory, the variants run one after another
- `fps` 24 (12-50); keep the `seed` of a good variant to vary only the prompt

## Motion from a control video

`control_video` runs LTX-2.5 with the Union Control IC-LoRA: the output follows the motion and layout of the
control video and takes its size (sides cropped to multiples of 64), length (8k+1 frames) and frame rate; the
memory limits of the table apply to it. The control video is not a normal video but a control signal:

- depth: near white, far black, background black (what Video Depth Anything delivers); best for figures,
  animals and fur. For a game figure render it from its animation: `depth_video` in `blender` (see the
  game-figure skill), no pose detection needed
- canny edges (white lines on black): architecture, products, hard outlines
- pose skeletons (DWPose/OpenPose colors): humans only

`image` sets the look: it becomes the first frame, so the figure in it should stand where and as large as in the
first control frame (`depth_video --color first.png` renders frame 0 for comparison; `--fill` sets the figure's
height). The image also sets the scene: a figure on a studio background stays there, whatever the prompt says, so put
the figure into the wanted setting first (`edit_image`). `control_strength` 1 (default) follows the motion
closely; at 0.7 a walk on the spot already shrinks to barely moving feet, so lower it only for a loose guide.
Motion the control video only hints at stays a hint in the output: make the animation clear (bigger steps,
turns).

## Colors exactly like the keyframes

LTX renders a keyframe only approximately: frame 0 a little off (its VAE), later keyframes only guide the
generation, and between them colors and exposure drift. When the exact colors matter (a video laid over its
still image, cuts between still and video, clips that must match each other), correct them afterwards with
`scripts/colormatch.py` from this skill's directory (`uv run <skill dir>/scripts/colormatch.py COMMAND ...`; uv
installs its dependencies). It only compares the finished frames with the images, LTX is not involved, so it
also works on old videos:

    match VIDEO --images FIRST.png [MORE.png ...] --out OUT.mp4|OUT.zip|DIR [--sheet CHECK.jpg]
    find VIDEO... --candidates IMG...      which images belong to old videos (frame 0 and the last frame)
    batch LIST.json [--jobs 4]             many videos: [{"video", "images", "out"}, ...], one JSON line each

- VIDEO is the raw output of `generate_video`: best the `_frames.zip` (`frames=True`), else the MP4; never a
  clip that is already composited over something. The audio of an MP4 is kept.
- `--images` exactly as passed to `generate_video`, in the same order; the positions follow the server's rule
  (one image: frame 0, several: spread evenly). `audio_to_video` and `control_video` put their image at 0: pass
  only that one, or `--at` with the frame numbers.
- Per keyframe it fits a color mapping (fitted on the pixels that agree, moved content is ignored) and blends
  the mappings over the clip; the low-frequency rest at the keyframe is faded out over `--residual-s` (0.75 s).
  `--exact` puts the image itself on its keyframe frame, for a hard cut from the still into the video.
- Look at the `--sheet` (image | LTX frame | corrected) and the report: `delta_e_*` `color` is what the
  correction fixes (after it near 0; below ~1 invisible), `all` also contains the fine detail the VAE renders
  differently, which stays.
- Not for clips whose light should change (sunset, a lamp switched on, lightning, a fade): the correction pulls
  every frame back to the keyframe colors. With a single start image nothing pins the end of the clip; if the
  clip should end as it began, pass the same image as first and last keyframe to `generate_video` already.
- For old videos: `find` with all images that come into question; it suggests `images` per video (the last
  frame counts if it matches about as well as frame 0; middle keyframes are not found). Check the suggestion
  for every video whose `delta_e` is not clearly below `runner_up_delta_e`. Note image and video names for the
  next videos so that `find` is not needed.

## Building blocks from the other tools

- start frame or keyframes: `generate_image` / `edit_image` with the same style words (see the images skill)
- a voice for `audio_to_video`: `design_voice` and `speak` (see the voice-lines skill)
- a talking 3D figure instead of a filmed look: `talk_video` in `blender` (see the game-figure skill)
- exact keyframe colors afterwards: `scripts/colormatch.py` (above)
- frames to process further (keying, sprites): `frames=True` adds `video_<seed>_frames.zip` with every frame
  lossless as PNG; never take frames from the MP4. Animated 2D sprites, walk cycles with root motion
  (`track_points`): see the sprite-animation skill
