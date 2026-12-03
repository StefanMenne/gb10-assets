"""Give a part of a model (the head) a larger share of its texture: scale its UV islands up, pack all islands
anew and carry every texture over to the new layout. Mesh, rig, animations and materials stay.

  uv_rescale in.glb out.glb (--region "x0,x1,y0,y1,z0,z1" | --faces faces.json) [--share 0.2] [--size N]
             [--margin 4] [--layout layout.png]

  --region   the part: islands with most of their surface in this box (fractions of the bounding box, glTF:
             y = up, z = front), e.g. "0,1,0.86,1,0,1" for the head of a standing human. Repeatable.
  --faces    the part as face indices instead: JSON {"head_faces": [...]} (indices of the triangles of the GLB's
             primitive, e.g. texture-refine's split.json)
  --share    share of the used texture area the part gets (generated models: often 0.03 for a head; 0.15-0.25
             is usual for characters)
  --size     texture size of the result (default: as before)
  --margin   space between islands in texels (default 4)
  --layout   PNG of the new layout: part islands red, the rest grey

Every image of the material (base color, normal, metallic-roughness, occlusion, emission) is resampled from the
old UVs to the new ones per texel (bilinear), then grown 8 px over the island borders. Islands are only scaled
and moved, never rotated or mirrored, so tangent-space normal maps stay valid. The resampled texture has no more
detail than before; it has room for more: repaint the part afterwards (texture-refine skill).
Expects one mesh object with one material and its own UVs (as image_to_3d and glb_post write them).
"""
import argparse
import io
import json
import os
import tempfile

import bmesh
import bpy
import numpy as np
from PIL import Image
from scipy import ndimage

p = argparse.ArgumentParser(prog="uv_rescale")
p.add_argument("src")
p.add_argument("dst")
p.add_argument("--region", action="append", default=[])
p.add_argument("--faces")
p.add_argument("--share", type=float, default=0.2)
p.add_argument("--size", type=int)
p.add_argument("--margin", type=float, default=4)
p.add_argument("--layout")
a = p.parse_args()
if bool(a.region) == bool(a.faces):
    p.error("give --region or --faces")
if not 0 < a.share < 0.9:
    p.error("--share must be between 0 and 0.9")

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=a.src)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if len(meshes) != 1 or len(meshes[0].data.materials) != 1:
    raise SystemExit(f"uv_rescale: one mesh with one material expected, found {len(meshes)} meshes")
obj = meshes[0]
me = obj.data
if not me.uv_layers:
    raise SystemExit("uv_rescale: the mesh has no UVs")

# ---- faces of the part (per polygon of the Blender mesh; glTF triangles = polygons after import)
nP = len(me.polygons)
if a.faces:
    with open(a.faces) as f:
        idx = json.load(f)["head_faces"]
    part_face = np.zeros(nP, bool)
    part_face[idx] = True
else:
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) @ np.array(obj.matrix_world)[:3, :3].T + np.array(obj.matrix_world)[:3, 3]
    gl = np.stack([co[:, 0], co[:, 2], -co[:, 1]], 1)            # Blender Z up -> glTF y up, z front
    bmin, bmax = gl.min(0), gl.max(0)
    cen = np.empty(nP * 3)
    me.polygons.foreach_get("center", cen)
    cen = cen.reshape(-1, 3) @ np.array(obj.matrix_world)[:3, :3].T + np.array(obj.matrix_world)[:3, 3]
    cn = (np.stack([cen[:, 0], cen[:, 2], -cen[:, 1]], 1) - bmin) / (bmax - bmin)
    part_face = np.zeros(nP, bool)
    for reg in a.region:
        b = [float(v) for v in reg.split(",")]
        part_face |= np.all([(cn[:, k] >= b[2 * k]) & (cn[:, k] <= b[2 * k + 1]) for k in range(3)], axis=0)
area3d = np.empty(nP)
me.polygons.foreach_get("area", area3d)

# ---- old UVs per loop, islands (faces connected through edges whose UVs agree on both sides)
old_name = me.uv_layers.active.name
nL = len(me.loops)
uv_old = np.empty(nL * 2)
me.uv_layers[old_name].data.foreach_get("uv", uv_old)
uv_old = uv_old.reshape(-1, 2)
bm = bmesh.new()
bm.from_mesh(me)
bm.faces.ensure_lookup_table()
uvl = bm.loops.layers.uv[old_name]
parent = np.arange(nP)


def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


for e in bm.edges:
    if len(e.link_loops) != 2:
        continue
    l1, l2 = e.link_loops
    # l2 runs the other way: l1.vert == l2.next.vert
    if ((l1[uvl].uv - l2.link_loop_next[uvl].uv).length < 1e-6 and
            (l1.link_loop_next[uvl].uv - l2[uvl].uv).length < 1e-6):
        r1, r2 = find(l1.face.index), find(l2.face.index)
        if r1 != r2:
            parent[r1] = r2
bm.free()
island = np.array([find(i) for i in range(nP)])
_, island = np.unique(island, return_inverse=True)
nI = island.max() + 1
part_area = np.bincount(island, area3d * part_face, nI)
all_area = np.bincount(island, area3d, nI)
part_isl = part_area > 0.5 * all_area

# UV area per island (shoelace over each polygon)
lstart = np.empty(nP, int)
me.polygons.foreach_get("loop_start", lstart)
ltot = np.empty(nP, int)
me.polygons.foreach_get("loop_total", ltot)
loop_face = np.repeat(np.arange(nP), ltot)
nxt = np.arange(nL) + 1
nxt[lstart + ltot - 1] = lstart
cross = uv_old[:, 0] * uv_old[nxt, 1] - uv_old[nxt, 0] * uv_old[:, 1]
uv_area_face = np.abs(np.bincount(loop_face, cross, nP)) / 2
uv_area_isl = np.bincount(island, uv_area_face, nI)
A_part, A_rest = uv_area_isl[part_isl].sum(), uv_area_isl[~part_isl].sum()
if A_part == 0:
    raise SystemExit("uv_rescale: no island lies in the part; check --region / --faces")
share_before = A_part / (A_part + A_rest)
s = np.sqrt(a.share * A_rest / (A_part * (1 - a.share))) if share_before < a.share else 1.0
print(f"[uv_rescale] {nI} islands, {int(part_isl.sum())} in the part ({int(part_face.sum())} of {nP} faces); "
      f"part share {share_before:.3f} -> {a.share:.3f}, its islands scaled x{s:.2f} relative to the rest")

mat = me.materials[0]
nodes = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image is not None]
if not nodes:
    raise SystemExit("uv_rescale: the material has no image textures")
tex_size = a.size or max(max(n.image.size) for n in nodes)

# ---- new UV map: part islands scaled around their centre, then everything packed
new = me.uv_layers.new(name="UVrescaled")
uv_new = uv_old.copy()
li = island[loop_face]
cen_u = np.bincount(li, uv_old[:, 0], nI) / np.bincount(li, minlength=nI)
cen_v = np.bincount(li, uv_old[:, 1], nI) / np.bincount(li, minlength=nI)
sc = np.where(part_isl, s, 1.0)[li][:, None]
c = np.stack([cen_u[li], cen_v[li]], 1)
uv_new = c + (uv_old - c) * sc
new.data.foreach_set("uv", uv_new.ravel())
me.uv_layers.active = new
bpy.context.view_layer.objects.active = obj
obj.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
bpy.context.scene.tool_settings.use_uv_select_sync = True
bpy.ops.mesh.select_all(action="SELECT")
# margin "ADD" in UV units: on a 4096 atlas of a generated model it fills 43 % (FRACTION 19 %, AABB 33 %);
# rotation adds nothing and would turn tangent-space normal maps
bpy.ops.uv.pack_islands(rotate=False, scale=True, margin_method="ADD", margin=a.margin / tex_size,
                        shape_method="CONCAVE", merge_overlap=False)
bpy.ops.object.mode_set(mode="OBJECT")
buf = np.empty(nL * 2)
me.uv_layers["UVrescaled"].data.foreach_get("uv", buf)   # the layer object is stale after edit mode
uv_new = buf.reshape(-1, 2)

# ---- per texel of the new layout: the old UV (barycentric over the triangles of each polygon)
tris = []
for f in range(nP):
    s0, n = lstart[f], ltot[f]
    for k in range(1, n - 1):
        tris.append((s0, s0 + k, s0 + k + 1))
tris = np.array(tris)


def remap_coords(W, H):
    """(H, W, 2) old UV per texel of the new layout, NaN where no island is."""
    out = np.full((H, W, 2), np.nan, np.float32)
    X, Y = uv_new[tris, 0] * W, (1 - uv_new[tris, 1]) * H
    for t in range(len(tris)):
        xa, ya = X[t], Y[t]
        x0, x1 = max(int(np.floor(xa.min())), 0), min(int(np.ceil(xa.max())), W - 1)
        y0, y1 = max(int(np.floor(ya.min())), 0), min(int(np.ceil(ya.max())), H - 1)
        if x1 < x0 or y1 < y0:
            continue
        d = (ya[1] - ya[2]) * (xa[0] - xa[2]) + (xa[2] - xa[1]) * (ya[0] - ya[2])
        if abs(d) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        l0 = ((ya[1] - ya[2]) * (gx - xa[2]) + (xa[2] - xa[1]) * (gy - ya[2])) / d
        l1 = ((ya[2] - ya[0]) * (gx - xa[2]) + (xa[0] - xa[2]) * (gy - ya[2])) / d
        l2 = 1 - l0 - l1
        ins = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02)
        if not ins.any():
            continue
        o = uv_old[tris[t]]
        val = l0[..., None] * o[0] + l1[..., None] * o[1] + l2[..., None] * o[2]
        sub = out[y0:y1 + 1, x0:x1 + 1]
        sub[ins] = val[ins]
    return out


def resample(arr, coords):
    """Bilinear lookup of arr (h, w, C) at old UVs; borders grown 8 px, the rest filled with the mean."""
    h, w = arr.shape[:2]
    valid = ~np.isnan(coords[..., 0])
    x = np.where(valid, coords[..., 0] * w - 0.5, 0)
    y = np.where(valid, (1 - coords[..., 1]) * h - 0.5, 0)
    out = np.stack([ndimage.map_coordinates(arr[..., k], [y, x], order=1, mode="nearest")
                    for k in range(arr.shape[2])], -1)
    dist, (iy, ix) = ndimage.distance_transform_edt(~valid, return_indices=True)
    out = out[iy, ix]
    out[dist > 8] = arr.reshape(-1, arr.shape[2]).mean(0)
    return out


coords, done = {}, {}
tmp = tempfile.mkdtemp()
for n in nodes:
    img = n.image
    if img.name in done:          # one image in several nodes (metallic and roughness channels)
        n.image = done[img.name]
        continue
    if img.packed_file is not None:
        src = Image.open(io.BytesIO(img.packed_file.data))
    else:
        src = Image.open(bpy.path.abspath(img.filepath))
    mode = "RGBA" if src.mode in ("RGBA", "LA", "P") else "RGB"
    arr = np.asarray(src.convert(mode), np.float32)
    W = H = a.size or src.size[0]
    if not a.size:
        W, H = src.size
    if (W, H) not in coords:
        coords[(W, H)] = remap_coords(W, H)
    res = resample(arr, coords[(W, H)])
    path = os.path.join(tmp, f"{len(os.listdir(tmp))}_{bpy.path.clean_name(img.name)}.png")
    Image.fromarray(np.clip(res + 0.5, 0, 255).astype(np.uint8), mode).save(path)
    new_img = bpy.data.images.load(path)
    new_img.colorspace_settings.name = img.colorspace_settings.name
    new_img.pack()
    new_img.name = img.name + "_rescaled"
    n.image = done[img.name] = new_img
    print(f"[uv_rescale] {img.name}: {src.size[0]}x{src.size[1]} -> {W}x{H}")
me.uv_layers.remove(me.uv_layers[old_name])
me.uv_layers.active = me.uv_layers["UVrescaled"]
me.uv_layers["UVrescaled"].active_render = True

if a.layout:
    L = 1024
    img = np.full((L, L, 3), 30, np.uint8)
    X, Y = uv_new[tris, 0] * L, (1 - uv_new[tris, 1]) * L
    tri_part = np.repeat(part_isl[island], ltot - 2)
    from PIL import ImageDraw
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    for t in range(len(tris)):
        dr.polygon(list(zip(X[t], Y[t])), fill=(220, 60, 50) if tri_part[t] else (150, 150, 150))
    im.save(a.layout)

uv_area_new = np.abs(np.bincount(loop_face, uv_new[:, 0] * uv_new[nxt, 1] - uv_new[nxt, 0] * uv_new[:, 1], nP)) / 2
isl_new = np.bincount(island, uv_area_new, nI)
print(f"[uv_rescale] used texture area {uv_area_face.sum():.3f} -> {uv_area_new.sum():.3f}, part "
      f"{isl_new[part_isl].sum():.3f} of the texture (before {uv_area_isl[part_isl].sum():.3f})")
bpy.ops.export_scene.gltf(filepath=a.dst, export_format="GLB", export_image_format="AUTO", export_yup=True)
print(f"[uv_rescale] OUT {a.dst}")
