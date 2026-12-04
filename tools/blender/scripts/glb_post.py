"""Post-process a generated GLB (Pixal3D, TRELLIS): stand it on the ground, brighten, shrink its textures.

  glb_post in.glb out.glb [--yaw 0] [--level] [--emission 0.5] [--tex 1024] [--format JPEG|PNG|WEBP]
                          [--height 1.0] [--roughness -1]

- --yaw: turn about the vertical axis first, in degrees, counterclockwise seen from above. image_to_3d poses the
  model as the image shows it: a figure that faces the left edge of the picture at 35 degrees needs --yaw 35,
  one that faces the right edge --yaw -35; afterwards its front is glTF +Z (Blender -Y) as the other scripts expect
- --level: tilt the model so that the plane through its lowest points is level, for objects that stand flat on
  the ground (chess pieces, statues, buildings). Undoes the tilt of an image taken from above: image_to_3d assumes
  a level camera. Not for figures in a walking pose or on one leg
- stands on the ground (bottom centre at the origin), optionally scaled to --height metres
- --emission: base color also as emission (0 = off). Brightens cartoon figures in viewers without
  environment light (F3D, Windows 3D Viewer, ...) without changing their colors
- --tex/--format: scale textures down and store them as JPEG -> much smaller file
- --roughness: a fixed roughness instead of the texture, metallic 0 (-1 = keep the textures)
"""
import argparse
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

p = argparse.ArgumentParser(prog="glb_post")
p.add_argument("src")
p.add_argument("dst")
p.add_argument("--emission", type=float, default=0.5)
p.add_argument("--tex", type=int, default=1024)
p.add_argument("--format", default="JPEG", choices=["JPEG", "PNG", "WEBP"])
p.add_argument("--quality", type=int, default=90, help="JPEG/WEBP quality")
p.add_argument("--height", type=float, default=0.0, help="target height in m (0 = unchanged)")
p.add_argument("--roughness", type=float, default=-1.0)
p.add_argument("--yaw", type=float, default=0.0, help="turn about the vertical axis, degrees counterclockwise")
p.add_argument("--level", action="store_true", help="make the plane through the lowest points level")
a = p.parse_args()

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=a.src)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]


def rotate(m):
    for o in meshes:
        o.matrix_world = m @ o.matrix_world
    bpy.context.view_layer.update()


def base_normal(v):
    """Normal of the plane through the lowest points: per cell of a 40x40 grid over the lowest 15 % of the
    height the lowest vertex, of those the lower half (the contact points, not the folds above them)."""
    z0, h = v[:, 2].min(), np.ptp(v[:, 2])
    low = v[v[:, 2] < z0 + 0.15 * h]
    cells = {}
    for k, p in zip(map(tuple, np.floor(low[:, :2] / (h / 40)).astype(int)), low):
        if k not in cells or p[2] < cells[k][2]:
            cells[k] = p
    b = np.array(list(cells.values()))
    b = b[b[:, 2] <= np.median(b[:, 2])]
    (ax, ay, _), *_ = np.linalg.lstsq(np.c_[b[:, :2], np.ones(len(b))], b[:, 2], rcond=None)
    return Vector((-ax, -ay, 1.0)).normalized()


bpy.context.view_layer.update()
if a.yaw:
    rotate(Matrix.Rotation(math.radians(a.yaw), 4, "Z"))
if a.level:
    local = []
    for o in meshes:
        co = np.empty(len(o.data.vertices) * 3)
        o.data.vertices.foreach_get("co", co)
        local.append(co.reshape(-1, 3))
    # tilting changes which points are lowest: repeat until the base stays level
    for step in range(5):
        verts = np.concatenate([v @ np.array(o.matrix_world)[:3, :3].T + np.array(o.matrix_world)[:3, 3]
                                for o, v in zip(meshes, local)])
        n = base_normal(verts)
        tilt = math.degrees(n.angle(Vector((0, 0, 1))))
        print(f"[glb_post] level: base tilted {tilt:.1f} degrees")
        if tilt < 0.5:
            break
        rotate(n.rotation_difference(Vector((0, 0, 1))).to_matrix().to_4x4())

# transform: onto the ground, centred, optionally scaled
pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
mn = Vector([min(p[i] for p in pts) for i in range(3)])
mx = Vector([max(p[i] for p in pts) for i in range(3)])
scale = a.height / (mx.z - mn.z) if a.height > 0 else 1.0
shift = Vector(((mn.x + mx.x) / 2, (mn.y + mx.y) / 2, mn.z))
for o in meshes:
    o.matrix_world.translation -= shift
    o.matrix_world = Matrix.Scale(scale, 4) @ o.matrix_world
print(f"[glb_post] height {(mx.z - mn.z) * scale:.3f} m")

done = set()
for o in meshes:
    for slot in o.material_slots:
        m = slot.material
        if not m or m.name in done or not m.use_nodes:
            continue
        done.add(m.name)
        nt = m.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        base_link = bsdf.inputs["Base Color"].links
        base_img_node = base_link[0].from_node if base_link else None

        if a.emission > 0 and base_img_node is not None:
            nt.links.new(base_img_node.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = a.emission

        if a.roughness >= 0:
            for link in list(bsdf.inputs["Roughness"].links) + list(bsdf.inputs["Metallic"].links):
                nt.links.remove(link)
            bsdf.inputs["Roughness"].default_value = a.roughness
            bsdf.inputs["Metallic"].default_value = 0.0

# scale textures down
for img in bpy.data.images:
    if img.size[0] > a.tex:
        img.scale(a.tex, a.tex)

bpy.ops.export_scene.gltf(
    filepath=a.dst,
    export_format="GLB",
    export_image_format=a.format,
    export_image_quality=a.quality,
    export_yup=True,
)
tris = sum(len(p.vertices) - 2 for o in meshes for p in o.data.polygons)
print(f"[glb_post] OUT {a.dst}  ({tris} triangles, texture {a.tex}px {a.format}, emission {a.emission})")
