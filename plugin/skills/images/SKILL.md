---
name: images
description: "Create and edit images for games on the gb10-assets server (generate_image with Qwen-Image-2512, edit_image with Qwen-Image-Edit, remove_background with BiRefNet-matting): backgrounds and scenes, characters, items, sprites, icons, UI elements, textures, concept art, variants and edits of existing pictures. Use when the user wants any picture or several variants, a changed or combined image, a cutout with transparent background, or a start image for video or 3D."
---

# Images for games

Request all variants in one call (`count` up to 16; with more than one a `sheet.png` is added) and look at the
results, or the sheet, with the Read tool before using them. Every variant costs the full time: while tuning a
value use `count=1` (see "Speed of edit_image"). Then `fetch_result(job_id, target_dir, wait=300)`.

## Pick the tool

| Goal | Tool |
|---|---|
| new image from text, also legible text (sign, poster, title, UI) and photorealistic people | `generate_image` (put text in quotes; native sizes 1328x1328, 1664x928, 928x1664, 1472x1104, 1104x1472) |
| recolor or restyle that keeps the composition | `edit_image` with 1 image |
| change something specific: object, text, background, light, time of day, expression | `edit_image` with 1 image |
| combine: the character from image 1 in the scene of image 2 | `edit_image` with 2-3 images |
| the same character, item or place in a new situation | `edit_image` with the existing image as input |
| transparent background: item, character to place in a scene | `remove_background` (seconds, full resolution, soft edges) |
| animated 2D character, walk cycle, sprite sheet | see the sprite-animation skill |

## One style for the whole game

Agree on a style line with the user once (e.g. "hand-painted 2D adventure art, muted autumn colors, soft
light") and put it unchanged into every prompt of the project; keep it in a file of the project if there is
none yet. Reuse an existing asset as input of `edit_image` to match its look.

## Prompts by asset type

Prompts are English: content first, then style, then composition and light. Choose view and background for
what the asset is used for; there is no default view.

| Asset | What to say | Size |
|---|---|---|
| background, scene, adventure location | place, objects, mood, time of day, camera ("wide shot, eye level", "side view for a 2D platformer"); leave room where characters walk; no characters unless wanted | game resolution, e.g. 1920x1088 or 2048x1152, crop afterwards |
| character, creature, item to cut out | the whole subject, uncropped, the view the game needs, even light, no floor shadow, plain background in a color that does not occur in the subject | square or upright, 1024 |
| sprite, icon, UI element | single centered object, clear silhouette, flat or plain background, readable when small | square 1024, scale down afterwards |
| texture, material | "seamless tileable texture of ...", top-down, even light, no perspective; seams are not guaranteed, check them | square 1024-2048 |
| concept art, key art, cover | free composition, as for an illustration | as needed |

`edit_image`: one clear instruction and name the inputs by number ("the cat from image 1 sits on the sofa from
image 2"); unmentioned parts stay as they are. Without width and height the output keeps the first image's aspect ratio at about one megapixel, whatever the
size of the input (a 768x1024 input gives 896x1184); scale the result down if the input size is needed.

Width and height are multiples of 16 (256-2048). Keep the `seed` of a good variant to vary the prompt alone.

### Refining image 1 in place: denoise, mask, base model

| Option | Effect |
|---|---|
| `denoise` < 1 | image 1 is the start, only partly noised (img2img; like denoise in ComfyUI). The run starts at this point of the step plan, so about `steps * denoise` steps run; with Lightning's 4 steps 0.1-0.25 runs 1 step, 0.3-0.5 2 steps, 0.75 3 steps. Lightning keeps much of image 1 even at 0.75 |
| `mask` | file of image 1's size, white = repaint, black = keep, soft edges allowed; `mask_grow` widens it first. Outside the mask the output is image 1's original pixels (`mask_composite`, default on). The mask costs no time: it is not a model input; after every step image 1 is put back outside it (at 1/8 resolution, so details under ~8 px only count in the final paste) |
| `lightning=false` | base model without the Lightning LoRA: 40 steps, CFG 4, `negative_prompt` possible. About 17x slower (1 MP: ~5.5 min instead of ~19 s). The server keeps one variant loaded: **switching between Lightning and base reloads the model, ~30 s**, so group jobs of one kind |
| `steps`, `cfg` | steps of the whole plan (default 4, base 40); cfg must stay 1 with Lightning (base default 4) |

With `denoise` < 1 or a mask the output has exactly image 1's size, so its sides must be **multiples of 16**,
otherwise the job fails; leave width and height out. The model works at about 1 MP: above 1.3 MP the result
carries a warning (`warnings` in fetch_result), because quality can drop and the time grows at least with the
pixel count (1536x1152: ~1.4x the time of 1024x768 at the same steps). Scale large renders down first if the
detail allows it.

Every variant also gets `params_<seed>.json` with all effective values: steps actually run, start sigma, cfg,
size, the SHA-256 of every input file and any warnings, for provenance records.

A depth, edge or pose map goes in as image 2 or 3 and is named in the prompt ("in the pose of image 2"); there
is no ControlNet for Qwen-Image-Edit. The output follows such a map at the map's own scale: keep it at 1 MP.

### Speed of edit_image

The time is steps x variants x time per step, and a step works on the output plus every input image, each
input at about 1 MP. Measured with Lightning (4 steps), one variant, 672x1568 output:

| Inputs | Time |
|---|---|
| image 1 alone | 18 s |
| image 1 + a reference for looks | 30 s |
| image 1 + the reference with `input_mp=[1, 0.3]` | 22 s |
| image 1 + its depth map + the reference | 43 s |

- **No depth or pose map of image 1 when image 1 already shows the pose** (a render, a sketch to repaint): it
  adds nothing but time. In a test it even made the model copy image 1 and ignore the reference; without it
  the result followed the reference better. A map is for a pose that image 1 does not have.
- **`input_mp`**, one value per image, encodes inputs smaller. A reference for looks (face, clothes) at 0.3
  kept its likeness in a test with two inputs; next to a depth map at 1 MP the same small reference was ignored
  (a grey clay figure came out). Never shrink a depth, edge or pose map: the figure shrinks with it. Compare
  with a 1 MP run once before using it for a series. Scaling the file down instead does not help: every input
  is scaled to ~1 MP unless `input_mp` says otherwise.
- **Keep Lightning at its 4 steps.** The LoRA is distilled for 4 steps; `steps` 8 or 16 cost 2x or 4x and
  are not what it was trained for. The base model (`lightning=false`, ~17x slower) only when the user asks for
  it or Lightning clearly fails at the task.
- **`count=1` while tuning a value** (denoise, mask, prompt wording) with a fixed `seed`: every variant costs
  the full time. Ask for several variants only to choose between compositions.

## For later steps

- 3D (`image_to_3d`): exactly one object, whole and uncropped, plain background, no floor shadows; the model
  follows the camera perspective of the image (see the game-figure skill)
- video start frame or keyframes: the video's aspect ratio (default 1536x1024), the same style line and seed for
  every keyframe, change only what moves (see the video skill)
