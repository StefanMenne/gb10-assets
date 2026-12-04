---
name: game-figure
description: Turn a description or image of a character, animal or object into a textured, rigged and animated GLB for a game with the gb10-assets tools (generate_image, image_to_3d, blender), and into videos where the figure from the image moves like its animation (control_video). Use when the user wants a 3D game figure, an animated model, a rigged GLB, a talking 3D character, or a filmed-looking video of a figure with a given motion.
---

# Animated game figure

Each step is a job on the GB10 server: submit it, then `fetch_result(job_id, target_dir, wait=600)`. Keep all
files of one figure in one directory and look at every image with the Read tool before the next step.

## 1. Image

Skip if the user gives one. `generate_image` with `count` 4, one call:

- the whole figure, standing, uncropped, about 80 % of the image height, plain light background, soft even light
- **as a rule a three-quarter front view**: turned about 30-45 degrees, camera level at the figure's mid-height,
  not from above ("seen in three-quarter view from the front, turned about 35 degrees, camera level at the
  figure's mid-height")
- no props that touch the body, legs apart and visible, mouth closed
- name the style ("stylized low-poly", "plush toy", "clay figure") so the texture fits the game

Why the view matters: `image_to_3d` assumes a level camera and builds the model exactly as the image shows it.
From above, the model comes out tilted. Straight from the front it has to guess the depth: a forward lean, a
train, a ramp or a spear pointing at the camera come out flat, missing or wrong. The three-quarter view shows
the depth. When the user gives a straight front view or one from above, offer to turn it with `edit_image` first.

Show the sheet to the user and let them pick; fix details with `edit_image` instead of generating anew.

## 2. Image to 3D

`image_to_3d` with `max_faces` 10000-50000 and `texture_size` 2048 for game assets (~2-4
minutes). Check the `.png` render: is the back plausible, are legs separate?

A model that is tilted or leans, has a warped structure, or a missing or flat part is a problem of the image,
not of the seed. Try at most one more seed, then change the image instead of trying more seeds or `trellis2`:
a three-quarter view at mid-height if it was not one; if it was, after repeated failures try another view
(the other side, a smaller or larger turn, the camera a bit lower) or views (below). Show the new image to the
user before the next `image_to_3d`.

**Views** (`left`, `back`, `right`, optional): further images of the figure, 90 degrees apart, with `image` as the
straight front view, all with the camera level at mid-height and the figure at the same size. Make them from the
chosen image with `edit_image` ("seen exactly from her left side in profile, facing the left edge of the picture";
"seen straight from behind"). The model then faces the front by itself and its back is seen, not invented. But
the views must agree: details that differ between them (a crown, the face) come out blurred, sharper from a
single three-quarter view, and a variant takes about 1.5 times as long. Use views when the back or the depth
matters more than fine detail at the front, or when single images keep failing; otherwise one three-quarter
image.

## 3. Clean up

`blender` with `script` `glb_post`, args `[model.glb, figure.glb]` (add `--height` in metres if the size
matters). The model is turned as in the image: from a three-quarter image add `--yaw` with the turn, positive
when the figure faces the left edge of the picture (`--yaw 35`), negative when it faces the right edge
(`--yaw -35`); the real turn is often larger than the prompt asked for (40-50 for "35 degrees"). Not needed with
views. `--level` stands a tilted model (image from above) flat on its base: only
for objects that stand flat, not for a figure in a walking pose. Check with `preview` that the figure faces the
front (the first two views show it from front-left and front-right alike); later steps (rig, preview,
texture-refine, depth_video) expect that. Then, as needed:

- `tex_adjust` with `--metal 0` when the render looks metallic, `--whiten box` for an invented back
- the texture-refine skill when the texture is blurry, blotchy or the face is poor: repaints views of the
  model with edit_image and projects them back onto its UVs (also on a rigged GLB); with `uv_rescale` first
  when the head has too small a share of the texture
- `tex_eyes` (painted eyes) or `tex_eyecover` + `eye_geo` (eyes as geometry) when the eyes look wrong
- `tex_bump` when the figure is rendered with its own material instead of the texture (wood, stone, clay):
  turns the fine contours of the texture (eyes, ornaments, hair strands) into a bump map PNG for the material's
  bump input, so they stay visible as relief; `--glb out.glb` adds them into the model's normal map instead
  (glTF has no bump map). Contours come out crisper from an `image_to_3d` with `texture_guidance` 2-3 (the
  colors then oversaturate, which does not matter here)

## 4. Rig and animate

| Figure | Script | Animations |
|---|---|---|
| four legs (giraffe, pony, sheep, dog) | `rig_quadruped --landmarks <preset or FILE.json>` | Idle, Nod, Talk, Walk |
| two legs (rabbit, elephant standing, humanoid) | `rig_biped --landmarks <preset or FILE.json>` | Idle, Walk |
| anything else, or when the others fail | `rig_hop` | Idle, Walk (hopping) |

Without a fitting preset: measure the model with own `code` (vertices in z/y slices: legs are clusters near the
ground, the head is at the front), write a template with `--dump-landmarks out.json`, adapt it and pass it as an
input file.

## 5. Check

`preview` with `--action Walk --frame N` for two or three frames. Look at each: feet on the ground, no limbs
bending through the body, the figure walks forward (-Y in Blender). Fix landmarks or `--yaw` and rig again.

For a talking figure: `rig_quadruped` with `--save-blend`, then `talk_video` with the `.blend` and a voice
recording (see the voice-lines skill).

## 6. Video with the figure's look and the rig's motion

The rig gives exact motion, the source image the look: render the animation as a depth video and let
`control_video` paint the figure from the image over it.

1. `blender` with `script` `depth_video`, args `[rigged.glb, depth.mp4, --action Walk, --seconds 5,
   --res 1024x1024, --fill 0.78, --color first.png]`. The camera looks at the front; `--fill` is the figure's
   height in the picture: match it to the source image (compare `first.png` with it). `--turn 35` turns the
   figure over the clip. `--res` is the video size, `--seconds` its length (memory table of the video skill).
2. `control_video` with `control_video` depth.mp4, `image` the source image (same aspect ratio as `--res`), a
   prompt about the look and the setting, not the motion.

Small motions stay small: for a clear walk raise `rig_biped --stride` (0.9) and `--walk` (0.8 s per cycle).
The frame is set on the first frame, so a hop (`--mode hop`) leaves it at the top: lower `--fill` (and the
figure in the image) for jumps.

