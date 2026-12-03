---
name: texture-refine
description: "Improve the existing texture of a textured 3D model (GLB), above all of a human or humanlike character, with edit_image and the bundled texrefine.py: render views of the model's own texture, repaint each view with a reference image of the character, project the result back onto the UVs where that view sees the surface best, then repair remaining bad spots with targeted extra views; before that, give the head a larger share of the texture (uv_rescale). Covers the head's share of the texture, how many views and which angles (body ring, head views, views from above and below), head and body as separate passes, edit_image settings (Lightning, denoise, mask, reference), checks, coverage map and the finished GLB. Use when the user wants a sharper, more detailed or more realistic texture on a model they already have (an image_to_3d result, a scanned or bought model), a better face or hair, or to fix blotches, smears, green screen spill or blurry spots on a texture, without changing mesh, UVs or rig."
---

# Refine the texture of a 3D model

The model keeps its mesh, UVs, rig and other maps; only the base color texture changes. Each view is a render of
the current texture (`texrefine.py render`), `edit_image` repaints it like the reference image, and
`texrefine.py project` writes it back into the texels this view sees better than every view before. Later views
therefore only paint what is new to them, and the views agree with each other.

This skill improves what is there: detail, sharpness, the face, hair strands, cloth structure, and it removes
blotches. Colors and clothes stay as in the reference image; for another look, edit the reference first
(edit_image) and use that.

Server steps are jobs: submit, then `fetch_result(job_id, target_dir, wait=600)`. The local steps run
`scripts/texrefine.py` from this skill's directory: `uv run <skill dir>/scripts/texrefine.py COMMAND ...` in the
work directory of the model (uv installs numpy, SciPy, Pillow and pygltflib). Keep one directory per model and
look at every sheet and preview with the Read tool before the next step. Proven prompts:
[references/prompts.md](references/prompts.md).

Time: one edit_image candidate of a 1 MP view takes about 30 s with Lightning, a render or a projection a few
seconds locally (about 3 s for 100k triangles at 1 MP, a preview 6 s). A full pass for a human figure (7 body
views, 5 head views, 2 fixes, 2 candidates each) takes about 15 minutes of server time.

## 1. Prepare

1. The model must be one mesh with one primitive and an embedded base color texture (GLB). Join meshes in Blender
   first (`blender` tool) if `init` complains.
2. `texrefine.py init model.glb` writes mesh.npz, texels.npz, tex_0.png, wbest_0.png and prints the vertex
   count, the texture size and the share of texels in use.
3. Head and body as separate parts (humans and animals with faces): `texrefine.py region --z Z --radius R`
   (faces above height Z within radius R of the neck axis) or `--split split.json` (`{"head_faces": [face
   indices]}`, e.g. from a Blender selection). Read Z from `look 90 0 --size 640x1472 --grid --out grid.png`
   (height lines with their z; `--frame head --grid 0.01` for finer ones): the neck below the chin and the
   beard. `region` prints how many texels the head has and writes region.png: the head faces in red from the
   front, the side and around the head, the cut at Z in yellow. Look at it: beard, ears and the whole neck
   above the collar should be red, the collar not. Without a face, skip `region` and use `--part all`.
4. Head share of the texture: generated models give the head only about 3 % of the texture (Martin: 690² of
   4096²), so a face cannot hold detail however well it is painted; 15-25 % is usual for characters. Fix it
   first with the blender tool's `uv_rescale` (section 1a), then `init` the new GLB.
5. Reference image of the character: the image the model was made from, or a good generated portrait in the
   same style. Put it on flat grey: `remove_background`, then `texrefine.py grey cutout.png ref.png --despill`
   (`--despill` removes green screen spill along the outline; without it the hair picks up green; `--alpha`
   keeps the cutout transparent instead, e.g. as a spill-free input for image_to_3d). For the head
   crop the face from it and scale it to about 1024², a sharp face in 3/4 view works best.
6. `texrefine.py look AZ EL --size 1024x1024 --frame head --out look.png` shows the model from any angle; use it
   to see where the face looks and what is bad.

## 1a. More texels for the head (uv_rescale)

`blender` with `script` `uv_rescale`, files `[model.glb, head_faces.json]` (written by `region`), args
`[model.glb, model_uv.glb, --faces, head_faces.json, --share, 0.2, --layout, layout.png]` (or
`--region 0,1,0.86,1,0,1` instead of `--faces`: islands with most of their surface in this box of the bounding
box, glTF y = up). It scales the head's UV islands up, packs all islands anew (only scaled and moved, never
rotated, so the normal map stays valid) and carries base color, normal, metallic-roughness and every other map
over to the new layout; mesh, rig and animations stay. About 20 s. On Martin: head 690² -> 1314² texels (3.6x),
body about 10 % fewer, used texture area 50 % -> 52 %; renders before and after are identical. The log warns "More than one shader node tex image used" and the GLB
has a few vertices more: both come from Blender's glTF import and export (a plain round trip does the same) and
change nothing.

The carried-over texture is not sharper yet, it only has room: repaint the head afterwards (section 3). Order:
`uv_rescale` first, then the whole pass. On a model that was already refined: `uv_rescale` it, then a second
head pass with denoise 0.7 (section 3) plus a close-up of the face.

## 2. Body pass (views around the figure)

Size 640x1472 for a standing figure (about 1 MP, sides multiples of 16), `--frame figure --part body`.
Order and angles that worked for a standing human (azimuth 0 = front, 90 = the figure's left, elevation in
degrees above the horizon):

| # | az | el | what it adds |
|---|---|---|---|
| 1 | 50 | 10 | front at 3/4, with `--force` (first view of the part: everything) |
| 2 | 350 | 10 | front from the other side |
| 3 | 110 | 10 | side |
| 4 | 290 | 10 | other side |
| 5 | 170 | 10 | back |
| 6 | 230 | 10 | back at 3/4 |
| 7 | 20 | 60 | from above: shoulders, top of the shoes |

Seven views are enough for a body; more add little (the masks of later views get small and spotty). Start with a
3/4 front view, not the exact front: it sees the front and one side. Alternate the sides so that neighbours are
painted in turn.

Per view:
1. `texrefine.py render K AZ EL --size 640x1472 --frame figure --part body [--force]` writes in_K.png (the
   input), mask_K.png (where this view is better than the earlier ones) and more. K counts from 1; the view reads
   tex_{K-1}. It prints how much of the part in view the mask covers.
2. `edit_image` with images `[in_K.png, ref.png]`, `mask` mask_K.png, `denoise` 0.8, `count` 2, the body prompt.
   Lightning (the default, 4 steps). No depth map: image 1 already shows the pose and outline, a depth map only
   costs time.
3. `texrefine.py check K c/image_A.png c/image_B.png --out check.png` and look at it: per candidate the render,
   the candidate, both blended (an ear, eye or jaw painted in another place than the model has it shows twice)
   and what `project` would take (red: rejected). Choose the better one; if both paint features in the
   wrong place, take neither (redo the view, section 3). Reject candidates that add things the model does not
   have (a belt on the collar, a scarf, a bag), that move outlines, or that change colors. `--cons 0.5,0.8`
   shows a row per value, to see which threshold keeps the wanted changes.
4. `texrefine.py project K --sel c/image_B.png` writes tex_K.png (and keeps the choice as sel_K.png). It prints
   how many texels changed and how much of the view the consistency check rejected (where the edit differs from
   the render by more than `--cons`, default 0.5: moved outlines, painted background).

Denoise 0.8 keeps colors and folds and adds cloth structure, seams and buttons; at 1.0 the colors drift between
views (one view olive, the next greener). Back views at 0.8 sometimes paint light fold shadows despite "flat
lighting"; slight ones can stay, strong ones: take the other candidate. Shoes and jeans are usually fine already: if a view damages them,
take the other candidate or lower denoise to 0.6.

## 3. Head pass

Size 1024x1024, `--frame head --part head`, `denoise` 1.0 with the mask, images `[in_K.png, ref_head.png]`.
Denoise 1.0 gives a real face, eyes and hair strands while the mask and outline keep it in place (below 1 the
model mostly copies the blotchy render; a base model run with many steps took 8 minutes and changed less).
Projection with `--cons` 0.5 (default) to 0.8: stricter values reject exactly the wanted changes (green hair
becoming black, a new beard). In face views denoise 1.0 can change nose and lips so much that 0.5 rejects them
and leaves patches of the old texture there: run `check` with `--cons 0.5,0.8`, and if the red areas lie on
features that are right (in place, not doubled in the blend), project with `--cons 0.8`.

| # | az | el | what it adds |
|---|---|---|---|
| 1 | 40 | -20 | face (with `--force`) |
| 2 | 340 | -5 | face from the other side, ear |
| 3 | 100 | -5 | side, ear |
| 4 | 170 | 5 | back of the head (back prompt) |
| 5 | 260 | 0 | other side from behind (back prompt) |

Choose the elevation from where the face looks: a head bent down (as in most A- and T-poses of game figures)
reads frontally only from below, here el -20; a straight head from el 0 to 5. Look at `look` renders first.
Five views cover the head; the top and the neck below the chin usually stay for a fix (section 4).

Close-up of the face (once the head has many texels, after `uv_rescale`): a 1024² view of the whole head has
fewer pixels than the head has texels. `render K 40 -20 --size 1024x1024 --frame head --zoom 1.8 --center X,Y
--part head --force` (X,Y: the face's centre in a `look` render without zoom), denoise 0.7, prompt "close-up
... fine skin texture and pores, detailed eyes with eyelashes". It sharpens eyes, lids and brows.

Second pass on a texture that is already good (after `uv_rescale`, or to clean seams): denoise 0.7 instead of
1.0. At 1.0 the model overshoots on a good input: glossy hair, harsh contrast, a second face beside the first.

Candidates: one of the two often has glossy white hair highlights or harsh contrast even with "matte, no
shine" in the prompt: take the other one.

Back views (az 150-280) need their own prompt (references/prompts.md, "Back of the head"): no "face" and no
"ears", only hair and neck, "keep everything exactly where it is". With the face prompt the model reads the head
as turned towards the camera and paints ear, cheek and jaw where the model has hair (Martin, az 260: an ear on
the back of the head and a second jaw line, in both candidates). With the back prompt the same view at denoise
1.0 kept the ear in place and replaced the green spill; denoise 0.8 instead changed almost nothing. `check`
shows such misplacements as doubles in the blend; `project` rejects most of them (with the outline,
`--cons-grow`), but take neither candidate when both do it.

Never repaint the top of the head with denoise 1.0 from above: from steep angles the model turns the crown into a
face. Hair from above is a fix with a small mask (section 4).

## 4. Check and fix bad spots

1. `texrefine.py preview K --out prev.png`: the model from 5 sides and the head from 4 (one from behind), unlit. Look at it.
2. `texrefine.py coverage K --out cov.png`: red where no view painted, yellow where only grazing views did; it
   prints the shares per part. Red under the arms, between the legs and on the soles is normal.
3. For each bad spot (left-over blotches, green spill, a seam between two views, a smeared ear, a pale patch on
   the neck):
   - choose a view that looks at the spot as directly as possible (`look`), e.g. from above for the crown, from
     below (el -35) for neck and chin, from the side for an ear;
   - `texrefine.py render K AZ EL --size 1024x1024 --frame head --part all`, then replace its mask with
     `texrefine.py mask K` and `--box x0,y0,x1,y1` (pixels of in_K.png), `--color RRGGBB --tol 40` (pixels near
     a color: e.g. `00A000` for green spill; with a box only within it) or `--image my_mask.png`, with `--grow`
     pixels around it;
   - edit with a prompt for just this spot (references/prompts.md). Small masks in a region of the same kind
     (green spots in hair) work at denoise 1.0. A larger box over skin needs 0.7-0.8, otherwise it is filled
     flat with a visible rectangle;
   - `texrefine.py project K --cons 1` (no consistency check: the change is the point; `mask` already sets
     `--force`, so the spot is repainted even where an earlier view saw it well).
4. A smaller box can also repaint part of a view only: `render ... --box x0,y0,x1,y1`.

## 5. Finish

`texrefine.py glb K --out model_refined.glb` writes the model with tex_K as base color; everything else stays.
Render it with the blender tool (game-figure skill) or open it in a viewer. Keep tex_K.png: a later pass can
start from it (copy it as tex_0.png into a new directory after `init`).

## Notes

- Renders are unlit texture colors, so the edits must stay unlit: every prompt says "even flat lighting, matte,
  no shine". Painted highlights in hair are the most common defect.
- Candidates: 2 per view (`count` 2). The choice matters most for the face and the back of the head.
- Seeds: use a different start seed per view (e.g. 74100, 74200, ...) and keep a list of view, angle, seed,
  denoise and the chosen candidate.
- If a view's projection made something worse, redo it from tex_{K-1}: render, edit and project overwrite
  their files. Edits of later views were made from renders that still showed the error: edit them anew, do not
  project the old selections again (they paint the error back in).
- A view is cheaper than a fix: if a whole region looks bad after the pass, add one more ordinary view at a
  better angle rather than many small fixes.
