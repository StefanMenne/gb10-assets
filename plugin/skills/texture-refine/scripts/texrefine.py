# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pillow>=10", "scipy>=1.11", "pygltflib>=1.16"]
# ///
"""Local steps of the texture-refine skill: render views of a GLB's own texture, project edited views back.

Run with `uv run texrefine.py COMMAND ...` in the work directory of one model (uv installs the dependencies
above). The state lives in texture space: tex_K.png (base color after step K) and wbest_K.png (16 bit, per texel
the best weight any projected view had so far). Mesh, UVs and all other maps of the GLB stay as they are.

    init MODEL.glb                          mesh.npz, texels.npz, tex_0.png, wbest_0.png
    region (--split SPLIT.json | --z Z [--radius R])   head/body split: region.npz (head faces and texels),
                                            head_faces.json (for the blender tool's uv_rescale --faces),
                                            region.png (check image: head faces red, the cut at Z yellow)
    look AZ EL --size WxH [--frame F] [--zoom Z --center X,Y] [--tex K] [--grid [STEP]] --out OUT.png
                                            plain render of tex_K, to choose views; --grid draws height lines
                                            with their z (to choose region --z)
    render K AZ EL --size WxH [--frame F] [--zoom Z --center X,Y] [--part P] [--force] [--box x0,y0,x1,y1]
                                            in_K.png (edit input), mask_K.png, view_K.png, depthimg_K.png,
                                            depth_K.npy, cam_K.json; reads tex_{K-1}, wbest_{K-1}
    mask K [--box x0,y0,x1,y1]... [--color RRGGBB --tol 40]... [--image M.png] [--grow 8]
                                            replace mask_K.png: a bad spot to repaint (boxes, pixels near a
                                            colour, within the boxes if both, or a drawn mask); sets --force
    check K CANDIDATE.png... [--cons 0.5,0.8] --out CHECK.png   per candidate (and --cons value): render | edit |
                                            blend | what project takes (red: rejected); look at it before choosing
    project K [--sel CANDIDATE.png] [--part P] [--cons C] [--cons-grow PX] [--force]
                                            the chosen edit (--sel, kept as sel_K.png; default sel_K.png)
                                            -> tex_K.png, wbest_K.png, cons_K.png
    coverage K --out OUT.png [--part P]     where views saw the surface well (green) or poorly/never (red)
    preview K --out OUT.png                 tex_K from 5 sides and the head from 4 (unlit)
    glb K --out OUT.glb                     the model with tex_K as base color
    grey CUTOUT.png OUT.png [--despill] [--alpha]   a cutout (remove_background) on flat grey 128; --despill
                                            removes green screen spill along the outline; --alpha keeps it
                                            transparent (e.g. a spill-free input for image_to_3d)

FRAME: figure (whole model, default) | head (head faces of region.npz) | z0,z1 (height band).
ZOOM: Z times closer than the frame, centred on pixel X,Y of the unzoomed view (look at it first): close-ups of
the face put more view pixels on each texel once the head has many texels (after uv_rescale).
PART: all (default without region.npz) | body | head: only this part is masked and projected.
Coordinates: Blender world after glTF import (x, -z_gltf, y_gltf), Z up, front towards -Y; the camera of azimuth
A sits in direction (sin A, -cos A), elevation EL above the horizon. Renders are unlit texture color on grey 128.

The mask of a view covers what it sees clearly better than all earlier views (w > 1.15 * wbest + 0.02, w =
cos(view, normal)^4 faded over 12 px at outlines and depth jumps); --force covers the whole part (first view of a
part, or repainting a bad spot), --box limits it to a rectangle of the view. Projection mixes the edit into the
texture with t = mask * clip(3 * (w - wbest) / w) (with --force at least clip(w / 0.3)), grazing texels (w < 0.08) keep
their color, and where the blurred edit differs from the render by more than --cons (largest channel, 0..1) it
is not projected: moved outlines, painted background, blotches; rejected areas grow by --cons-grow px (12, round), so
a feature painted in the wrong place (an ear on the hair) goes with its outline.
"""
import argparse
import io
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.ndimage import map_coordinates

POW, EDGE, TOL, SS, GREY = 4.0, 12.0, 0.003, 2, 128
WMIN = 0.04            # t ramps up between w = 0.04 and 0.08 (cos^4: 63 to 58 degrees off the view axis)
DJUMP = 0.01           # depth jump (world units) that counts as an occlusion edge, like the silhouette
FORCE_W = 0.3          # --force: full weight from this w on


# ---------------------------------------------------------------------------------------------- geometry

def load_glb(path):
    import pygltflib as g
    m = g.GLTF2().load(path)
    blob = m.binary_blob()
    if len(m.meshes) != 1 or len(m.meshes[0].primitives) != 1:
        sys.exit(f"{path}: one mesh with one primitive expected, found {len(m.meshes)} meshes "
                 f"({sum(len(x.primitives) for x in m.meshes)} primitives); join them in Blender first")

    def acc(i):
        a = m.accessors[i]
        bv = m.bufferViews[a.bufferView]
        dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a.componentType]
        n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a.type]
        off = (bv.byteOffset or 0) + (a.byteOffset or 0)
        arr = np.frombuffer(blob, dt, a.count * n, off)
        return arr.reshape(a.count, n) if n > 1 else arr

    pr = m.meshes[0].primitives[0]
    P = acc(pr.attributes.POSITION).astype(np.float64)
    N = acc(pr.attributes.NORMAL).astype(np.float64)
    conv = lambda X: np.stack([X[:, 0], -X[:, 2], X[:, 1]], 1)  # glTF Y up -> Blender Z up
    return (m, blob, conv(P), conv(N), acc(pr.attributes.TEXCOORD_0).astype(np.float64),
            acc(pr.indices).reshape(-1, 3).astype(np.int64))


def raster(xs, ys, tris, W, H, attrs, zs, cover_eps=1e-4, chunk=4_000_000):
    """Z-buffer rasterizer. xs, ys, zs per vertex (pixel coords; depth, smaller = nearer); attrs (nV, C)
    interpolated barycentrically. Returns depth (H, W), inf where empty, and the attribute image (H, W, C).
    Vectorized: all (triangle, pixel of its bounding box) pairs of a chunk at once; at equal depth the triangle
    with the lower index wins."""
    depth = np.full(H * W, np.inf)
    tid = np.full(H * W, -1, np.int64)
    bar = np.zeros((H * W, 2))
    X, Y, Z = xs[tris], ys[tris], zs[tris]
    bx0 = np.maximum(0, np.floor(X.min(1) - 0.5)).astype(np.int64)
    bx1 = np.minimum(W - 1, np.ceil(X.max(1))).astype(np.int64)
    by0 = np.maximum(0, np.floor(Y.min(1) - 0.5)).astype(np.int64)
    by1 = np.minimum(H - 1, np.ceil(Y.max(1))).astype(np.int64)
    den = (Y[:, 1] - Y[:, 2]) * (X[:, 0] - X[:, 2]) + (X[:, 2] - X[:, 1]) * (Y[:, 0] - Y[:, 2])
    ids = np.nonzero((bx1 >= bx0) & (by1 >= by0) & (np.abs(den) > 1e-12))[0]
    bw = bx1[ids] - bx0[ids] + 1
    area = bw * (by1[ids] - by0[ids] + 1)
    ends = np.cumsum(area)
    lo = 0
    while lo < len(ids):
        hi = max(lo + 1, int(np.searchsorted(ends, ends[lo] - area[lo] + chunk, "right")))
        n = area[lo:hi]
        t = np.repeat(ids[lo:hi], n)
        off = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        w_ = np.repeat(bw[lo:hi], n)
        px, py = bx0[t] + off % w_, by0[t] + off // w_
        gx, gy = px + 0.5, py + 0.5
        xa, ya, d = X[t], Y[t], den[t]
        l0 = ((ya[:, 1] - ya[:, 2]) * (gx - xa[:, 2]) + (xa[:, 2] - xa[:, 1]) * (gy - ya[:, 2])) / d
        l1 = ((ya[:, 2] - ya[:, 0]) * (gx - xa[:, 2]) + (xa[:, 0] - xa[:, 2]) * (gy - ya[:, 2])) / d
        l2 = 1 - l0 - l1
        ins = (l0 >= -cover_eps) & (l1 >= -cover_eps) & (l2 >= -cover_eps)
        t, l0, l1, l2, flat = t[ins], l0[ins], l1[ins], l2[ins], (py * W + px)[ins]
        zz = l0 * Z[t, 0] + l1 * Z[t, 1] + l2 * Z[t, 2]
        o = np.lexsort((zz, flat))                       # per pixel the nearest, ties: lower index (stable)
        first = np.ones(len(o), bool)
        first[1:] = flat[o[1:]] != flat[o[:-1]]
        o = o[first]
        f = flat[o]
        upd = zz[o] < depth[f]
        o, f = o[upd], f[upd]
        depth[f], tid[f] = zz[o], t[o]
        bar[f, 0], bar[f, 1] = l0[o], l1[o]
        lo = hi
    out = np.zeros((H * W, attrs.shape[1]), np.float32)
    hit = tid >= 0
    tt, b0, b1 = tris[tid[hit]], bar[hit, :1], bar[hit, 1:]
    out[hit] = b0 * attrs[tt[:, 0]] + b1 * attrs[tt[:, 1]] + (1 - b0 - b1) * attrs[tt[:, 2]]
    return depth.reshape(H, W).astype(np.float32), out.reshape(H, W, -1)


def camera(az, el, V, sel, W, H, margin):
    """Orthographic camera looking at the bounding box of the vertices sel from azimuth/elevation (degrees)."""
    a, e = math.radians(az), math.radians(el)
    back = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
    right = np.cross(-back, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, -back)
    Q = V[sel]
    qx, qy = Q @ right, Q @ up
    cx, cy = (qx.min() + qx.max()) / 2, (qy.min() + qy.max()) / 2
    Sx = max(qx.max() - qx.min(), (qy.max() - qy.min()) * W / H) * (1 + 2 * margin)
    pos = cx * right + cy * up + ((V @ back).max() + 1.0) * back
    return {"az": az, "el": el, "pos": pos.tolist(), "right": right.tolist(), "up": up.tolist(),
            "back": back.tolist(), "Sx": float(Sx), "Sy": float(Sx * H / W), "W": W, "H": H}


def zoom(c, z, center):
    """Close-up: z times closer, centred on pixel x,y of the unzoomed view (default its centre)."""
    if z == 1 and not center:
        return c
    cx, cy = map(float, center.split(",")) if center else (c["W"] / 2, c["H"] / 2)
    right, up = np.array(c["right"]), np.array(c["up"])
    pos = np.array(c["pos"]) + (cx / c["W"] - 0.5) * c["Sx"] * right + (0.5 - cy / c["H"]) * c["Sy"] * up
    return c | {"pos": pos.tolist(), "Sx": c["Sx"] / z, "Sy": c["Sy"] / z}


def project_pts(c, P, ss=1):
    pos, right, up, back = (np.array(c[k]) for k in ("pos", "right", "up", "back"))
    D = P - pos
    return (D @ right / c["Sx"] + 0.5) * c["W"] * ss, (0.5 - D @ up / c["Sy"]) * c["H"] * ss, -(D @ back)


def edge_fade(depth):
    """1 inside, falling to 0 over EDGE px towards the silhouette and towards depth jumps (occlusion edges)."""
    fin = np.isfinite(depth)
    d = np.where(fin, depth, 1e9)
    jump = np.zeros_like(fin)
    for ax in (0, 1):
        dd = np.abs(np.diff(d, axis=ax)) > DJUMP
        if ax == 0:
            jump[1:] |= dd
            jump[:-1] |= dd
        else:
            jump[:, 1:] |= dd
            jump[:, :-1] |= dd
    return np.clip(ndi.distance_transform_edt(fin & ~jump) / EDGE, 0, 1) * fin


def size(s):
    W, H = map(int, s.lower().split("x"))
    if W % 16 or H % 16:
        sys.exit(f"size {s}: both sides must be multiples of 16 (edit_image keeps image 1's size)")
    if W * H > 1.3e6:
        print(f"note: {W}x{H} is {W * H / 1e6:.2f} MP; edit_image works at about 1 MP", file=sys.stderr)
    return W, H


def mesh():
    M = np.load("mesh.npz")
    return M["V"], M["N"], M["UV"], M["T"]


def head_faces(n):
    if os.path.exists("region.npz"):
        return np.load("region.npz")["head_faces"]
    return np.zeros(n, bool)


def part_of(args):
    part = args.part or ("all" if not os.path.exists("region.npz") else None)
    if part is None:
        sys.exit("--part body|head|all is required once region.npz exists")
    if part != "all" and not os.path.exists("region.npz"):
        sys.exit(f"--part {part} needs region.npz (command region)")
    return part


def frame_sel(V, T, frame):
    if frame == "figure":
        return np.ones(len(V), bool)
    if frame == "head":
        hf = head_faces(len(T))
        if not hf.any():
            sys.exit("--frame head needs region.npz (command region)")
        sel = np.zeros(len(V), bool)
        sel[T[hf].ravel()] = True
        return sel
    z0, z1 = map(float, frame.split(","))
    return (V[:, 2] >= z0) & (V[:, 2] <= z1)


def margin(frame):
    return 0.04 if frame == "figure" else 0.08


def tex_sample(tex, uv):
    Ht, Wt = tex.shape[:2]
    x, y = uv[..., 0] * Wt - 0.5, uv[..., 1] * Ht - 0.5
    return np.stack([map_coordinates(tex[..., k], [y, x], order=1, mode="nearest") for k in range(3)], -1)


def read_tex(k):
    return np.array(Image.open(f"tex_{k}.png").convert("RGB"), np.float32) / 255.0


def read16(p):
    return np.array(Image.open(p), np.float32) / 65535.0


def write16(p, a):
    Image.fromarray((np.clip(a, 0, 1) * 65535 + 0.5).astype(np.uint16)).save(p, compress_level=1)


def save_rgb(path, a):
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path, compress_level=1)


def plain_render(tex, V, UV, T, c, extra=False):
    """Unlit render of the texture (supersampled), grey background; returns (H, W, 3) and coverage, with extra also
    the height z per pixel (NaN on the background) and the share of head faces per pixel."""
    W, H = c["W"], c["H"]
    xs, ys, zs = project_pts(c, V, SS)
    if extra:                                   # per corner: the head flag stays sharp at the region border
        hf = head_faces(len(T)).astype(np.float32)
        att = np.concatenate([np.concatenate([UV, V[:, 2:3]], 1)[T].reshape(-1, 3), np.repeat(hf, 3)[:, None]], 1)
        dep, A = raster(xs[T].ravel(), ys[T].ravel(), np.arange(3 * len(T)).reshape(-1, 3), W * SS, H * SS, att,
                        zs[T].ravel())
    else:
        dep, A = raster(xs, ys, T, W * SS, H * SS, UV, zs)
    fin = np.isfinite(dep)
    col = tex_sample(tex, A[..., :2])
    col[~fin] = GREY / 255.0
    col, cov = col.reshape(H, SS, W, SS, 3).mean((1, 3)), fin.reshape(H, SS, W, SS).mean((1, 3))
    if not extra:
        return col, cov
    o = SS // 2
    z = np.where(fin, A[..., 2], np.nan)[o::SS, o::SS]
    return col, cov, z, A[..., 3].reshape(H, SS, W, SS).mean((1, 3))


def nice_step(span):
    e = 10 ** math.floor(math.log10(span / 15))
    return next(m * e for m in (1, 2, 5, 10) if span / (m * e) <= 15)


def draw_grid(im, z, step, mark=None):
    """Height lines on the model every step (cyan, labelled with z) and at mark (yellow): to read heights for
    region --z."""
    from PIL import ImageDraw
    a = np.array(im)
    lv = np.floor(np.nan_to_num(z, nan=-1e9) / step)
    f = np.isfinite(z)
    edge = np.zeros(z.shape, bool)
    edge[1:] |= (lv[1:] != lv[:-1]) & f[:-1]
    edge[:, 1:] |= (lv[:, 1:] != lv[:, :-1]) & f[:, :-1]
    edge &= f
    a[edge] = (0, 230, 230)
    if mark is not None:
        me = np.zeros(z.shape, bool)
        me[1:] = ((z[1:] >= mark) != (z[:-1] >= mark)) & np.isfinite(z[1:]) & np.isfinite(z[:-1])
        a[ndi.binary_dilation(me)] = (255, 230, 0)
    im = Image.fromarray(a)
    dr = ImageDraw.Draw(im)
    ys, xs = np.nonzero(edge)
    for v in np.unique(lv[edge]):
        sel = lv[ys, xs] == v
        i = np.argmin(xs[sel])
        dr.text((max(2, int(xs[sel][i]) - 44), int(ys[sel][i]) - 6), f"{v * step:.3g}", fill=(0, 230, 230),
                stroke_width=2, stroke_fill=(0, 0, 0))
    return im


# ---------------------------------------------------------------------------------------------- commands

def cmd_init(a):
    m, blob, V, N, UV, T = load_glb(a.model)
    mat = m.materials[0].pbrMetallicRoughness
    if mat is None or mat.baseColorTexture is None:
        sys.exit(f"{a.model}: the material has no base color texture")
    img = m.images[m.textures[mat.baseColorTexture.index].source]
    if img.bufferView is None:
        sys.exit(f"{a.model}: the base color image is not embedded (export as .glb)")
    bv = m.bufferViews[img.bufferView]
    off = bv.byteOffset or 0
    tex = Image.open(io.BytesIO(blob[off:off + bv.byteLength])).convert("RGB")
    tex.save("tex_0.png", compress_level=1)
    Wt, Ht = tex.size
    np.savez("mesh.npz", V=V, N=N, UV=UV, T=T, glb=os.path.abspath(a.model))
    # every texel covered by a UV triangle: its 3D position and normal (slight overdraw closes the seams)
    dep, img = raster(UV[:, 0] * Wt, UV[:, 1] * Ht, T, Wt, Ht, np.concatenate([V, N], 1), np.zeros(len(V)),
                      cover_eps=0.02)
    cov = np.isfinite(dep)
    iy, ix = np.nonzero(cov)
    Nt = img[iy, ix, 3:]
    Nt /= np.maximum(np.linalg.norm(Nt, axis=1, keepdims=True), 1e-9)
    np.savez("texels.npz", iy=iy.astype(np.int32), ix=ix.astype(np.int32), P=img[iy, ix, :3], N=Nt)
    write16("wbest_0.png", np.zeros((Ht, Wt), np.float32))
    print(f"vertices {len(V)}, triangles {len(T)}, texture {Wt}x{Ht}, texels in use {len(iy)} "
          f"({100 * cov.mean():.1f} %), z from {V[:, 2].min():.3f} to {V[:, 2].max():.3f}")


def cmd_region(a):
    V, _, UV, T = mesh()
    if a.split:
        hf = np.zeros(len(T), bool)
        hf[json.loads(Path(a.split).read_text())["head_faces"]] = True
    elif a.z is not None:
        cz = V[T].mean(1)
        hf = cz[:, 2] >= a.z
        if a.radius:
            axis = V[V[:, 2] >= a.z][:, :2].mean(0)
            hf &= np.hypot(cz[:, 0] - axis[0], cz[:, 1] - axis[1]) <= a.radius
    else:
        sys.exit("region: --split SPLIT.json or --z Z")
    Wt, Ht = Image.open("tex_0.png").size
    U = UV[T].reshape(-1, 2)
    _, img = raster(U[:, 0] * Wt, U[:, 1] * Ht, np.arange(len(U)).reshape(-1, 3), Wt, Ht,
                    np.repeat(hf.astype(np.float32), 3)[:, None], np.zeros(len(U)), cover_eps=0.02)
    X = np.load("texels.npz")
    ht = img[X["iy"], X["ix"], 0] > 0.5
    np.savez("region.npz", head_faces=hf, head_texels=ht)
    Path("head_faces.json").write_text(json.dumps({"head_faces": np.flatnonzero(hf).tolist()}))
    print(f"head: {hf.sum()} of {len(T)} faces, {ht.sum()} of {len(ht)} texels (about {math.isqrt(int(ht.sum()))}^2)")
    # check image: the head faces in red, from the front and the side (whole figure) and around the head
    tex, tiles = read_tex(0), []
    sel = np.zeros(len(V), bool)
    sel[T[hf].ravel()] = True
    for az, el, s_, sz in ((0, 0, np.ones(len(V), bool), (320, 736)), (90, 0, np.ones(len(V), bool), (320, 736)),
                           (40, 0, sel, (512, 736)), (200, 0, sel, (512, 736))):
        col, _, z, hd = plain_render(tex, V, UV, T, camera(az, el, V, s_, *sz, 0.04 if sz[0] == 320 else 0.3),
                                     extra=True)
        col = col * (1 - 0.55 * hd[..., None]) + 0.55 * hd[..., None] * np.array([1, 0.1, 0.1])
        im = Image.fromarray((np.clip(col, 0, 1) * 255 + 0.5).astype(np.uint8))
        tiles.append(np.array(draw_grid(im, z, nice_step(np.ptp(V[:, 2])), a.z) if sz[0] == 320 else im))
    Image.fromarray(np.concatenate(tiles, 1)).save("region.png")
    print("wrote region.png (head faces red; front, side, head from 40 and 200 degrees)")


def cmd_look(a):
    V, _, UV, T = mesh()
    W, H = size(a.size)
    c = zoom(camera(a.az, a.el, V, frame_sel(V, T, a.frame), W, H, margin(a.frame)), a.zoom, a.center)
    if a.grid is None:
        save_rgb(a.out, plain_render(read_tex(a.tex), V, UV, T, c)[0])
    else:
        col, _, z, _ = plain_render(read_tex(a.tex), V, UV, T, c, extra=True)
        step = a.grid or nice_step(np.nanmax(z) - np.nanmin(z))
        draw_grid(Image.fromarray((np.clip(col, 0, 1) * 255 + 0.5).astype(np.uint8)), z, step).save(a.out)
        print(f"height lines every {step:g}")
    print("wrote", a.out)


def cmd_render(a):
    k, part = a.k, part_of(a)
    W, H = size(a.size)
    V, N, UV, T = mesh()
    hf = head_faces(len(T))
    c = zoom(camera(a.az, a.el, V, frame_sel(V, T, a.frame), W, H, margin(a.frame)), a.zoom, a.center)
    tex, wb = read_tex(k - 1), read16(f"wbest_{k - 1}.png")
    xs, ys, zs = project_pts(c, V, SS)
    att = np.concatenate([UV, N, V[:, 2:3]], 1)[T].reshape(-1, 6)       # per corner: the face flag stays sharp
    att = np.concatenate([att, np.repeat(hf.astype(np.float32), 3)[:, None]], 1)
    depS, A = raster(xs[T].ravel(), ys[T].ravel(), np.arange(3 * len(T)).reshape(-1, 3), W * SS, H * SS, att,
                     zs[T].ravel())
    finS = np.isfinite(depS)
    colS = tex_sample(tex, A[..., :2])
    colS[~finS] = GREY / 255.0
    col = colS.reshape(H, SS, W, SS, 3).mean((1, 3))
    alpha = finS.reshape(H, SS, W, SS).mean((1, 3))[..., None]
    save_rgb(f"in_{k}.png", col)
    rgba = np.concatenate([np.where(alpha > 0, (col - (1 - alpha) * GREY / 255) / np.maximum(alpha, 1e-6), 0),
                           alpha], -1)
    Image.fromarray((np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8)).save(f"view_{k}.png")
    o = SS // 2                                                         # full-res buffers: centre sample
    dep, A1 = depS[o::SS, o::SS], A[o::SS, o::SS]
    fin = np.isfinite(dep)
    np.save(f"depth_{k}.npy", dep)
    zn, zf = dep[fin].min(), dep[fin].max()
    dimg = np.zeros((H, W), np.uint8)
    dimg[fin] = (255 * (1 - (dep[fin] - zn) / max(zf - zn, 1e-9)) * 0.85 + 38).astype(np.uint8)
    Image.fromarray(dimg).save(f"depthimg_{k}.png")
    n = A1[..., 2:5] / np.maximum(np.linalg.norm(A1[..., 2:5], axis=-1, keepdims=True), 1e-9)
    w = np.clip(n @ np.array(c["back"]), 0, 1) ** POW * edge_fade(dep)
    Ht, Wt = wb.shape
    wbp = wb[np.clip((A1[..., 1] * Ht).astype(int), 0, Ht - 1), np.clip((A1[..., 0] * Wt).astype(int), 0, Wt - 1)]
    m = fin.copy() if a.force else fin & (w > 1.15 * wbp + 0.02)
    head = A1[..., 6] > 0.5
    if part == "head":
        m &= head
    elif part == "body":
        m &= ~head
    if a.box:
        x0, y0, x1, y1 = map(int, a.box.split(","))
        box = np.zeros_like(m)
        box[max(0, y0):y1, max(0, x0):x1] = True
        m &= box
    m = ndi.binary_dilation(m, iterations=8) & (fin if a.box else True)
    mf = ndi.gaussian_filter(m.astype(np.float32), 4)
    pp = fin & (head if part == "head" else ~head if part == "body" else True)   # pixels of the part
    Image.fromarray((np.clip(mf, 0, 1) * 255 + 0.5).astype(np.uint8)).save(f"mask_{k}.png")
    Path(f"cam_{k}.json").write_text(json.dumps(c | {"part": part, "force": bool(a.force)}, indent=1))
    print(f"view {k}: az {a.az:g} el {a.el:g} {W}x{H}, {part} {int(pp.sum())} px in view, "
          f"mask covers {100 * ((mf > 0.5) & pp).sum() / max(pp.sum(), 1):.1f} % of it")


def cmd_mask(a):
    """Replace mask_K.png of a rendered view with a hand-made one, for repainting a bad spot."""
    k = a.k
    inp = np.array(Image.open(f"in_{k}.png").convert("RGB"), np.int32)
    fin = np.isfinite(np.load(f"depth_{k}.npy"))
    H, W = fin.shape
    m = np.zeros((H, W), bool)
    for box in a.box or []:
        x0, y0, x1, y1 = map(int, box.split(","))
        m[max(0, y0):y1, max(0, x0):x1] = True
    for col in a.color or []:
        c = np.array([int(col[i:i + 2], 16) for i in (0, 2, 4)])
        m |= np.abs(inp - c).max(-1) <= a.tol
    if a.image:
        m |= np.array(Image.open(a.image).convert("L").resize((W, H)), np.float32) > 127
    if a.color and a.box:     # both: colour within the boxes
        inbox = np.zeros_like(m)
        for box in a.box:
            x0, y0, x1, y1 = map(int, box.split(","))
            inbox[max(0, y0):y1, max(0, x0):x1] = True
        m &= inbox
    m = ndi.binary_dilation(m, iterations=a.grow) & fin if a.grow else m & fin
    mf = ndi.gaussian_filter(m.astype(np.float32), 4)
    Image.fromarray((np.clip(mf, 0, 1) * 255 + 0.5).astype(np.uint8)).save(f"mask_{k}.png")
    c = json.loads(Path(f"cam_{k}.json").read_text())
    Path(f"cam_{k}.json").write_text(json.dumps(c | {"force": True}, indent=1))
    print(f"mask_{k}.png: {100 * ((mf > 0.5) & fin).sum() / max(fin.sum(), 1):.1f} % of the model in view "
          f"(projection will use --force)")


def consistency(k, sel_path, a, W, H):
    """Edit, render, mask and the consistency weight (0 = rejected): where the blurred edit differs from the render
    by more than a.cons (largest channel), grown by a.cons_grow px."""
    sel = np.array(Image.open(sel_path).convert("RGB").resize((W, H), Image.LANCZOS), np.float32) / 255.0
    mask = np.array(Image.open(f"mask_{k}.png").convert("L"), np.float32) / 255.0
    inp = np.array(Image.open(f"in_{k}.png").convert("RGB"), np.float32) / 255.0
    diff = np.abs(ndi.gaussian_filter(sel, (4, 4, 0)) - ndi.gaussian_filter(inp, (4, 4, 0))).max(-1)
    cons = np.clip(1 - (diff - a.cons) / a.cons_width, 0, 1)
    if a.cons_grow:   # a rejected feature (an ear in the wrong place) goes with its outline, not only its core
        r = a.cons_grow
        disk = np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r + 0.5      # round: no rectangular blocks
        cons = ndi.minimum_filter(cons, footprint=disk)
    return sel, inp, mask, cons


def cmd_check(a):
    """Sheet per candidate: render | candidate | 50 % blend (misplaced ears, eyes, outlines show as doubles) |
    candidate with what project would take in colour and the rejected masked areas in red."""
    c = json.loads(Path(f"cam_{a.k}.json").read_text())
    W, H = c["W"], c["H"]
    from PIL import ImageDraw
    rows, labels = [], []
    for path in a.candidates:
        for cv in a.cons:                        # one row per candidate and --cons value
            sel, inp, mask, cons = consistency(a.k, path, argparse.Namespace(**{**vars(a), "cons": cv}), W, H)
            rej = (mask > 0.5) & (cons < 0.5)
            take = 0.35 * inp + 0.65 * (mask[..., None] * sel + (1 - mask[..., None]) * inp)
            take[rej] = [1, 0, 0]
            rows.append(np.concatenate([inp, sel, 0.5 * (inp + sel), take], 1))
            labels.append(f"{path}  --cons {cv:g}: {100 * rej.sum() / max((mask > 0.5).sum(), 1):.1f} % of the mask rejected")
            print(labels[-1])
    sheet_ = np.concatenate(rows, 0)
    f = min(1.0, 2048 / sheet_.shape[1])
    im = Image.fromarray((np.clip(sheet_, 0, 1) * 255 + 0.5).astype(np.uint8))
    im = im.resize((int(im.width * f), int(im.height * f)), Image.LANCZOS)
    dr, rh = ImageDraw.Draw(im), im.height / len(rows)
    for i, text in enumerate(labels):
        dr.text((6, int(i * rh) + 4), text, fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
    im.save(a.out)
    print("wrote", a.out)


def cmd_project(a):
    k = a.k
    c = json.loads(Path(f"cam_{k}.json").read_text())
    part = a.part or c.get("part", "all")
    force = a.force or c.get("force", False)
    W, H = c["W"], c["H"]
    tex, wb = read_tex(k - 1), read16(f"wbest_{k - 1}.png")
    if a.sel:                                    # the chosen candidate; kept as sel_K.png
        Image.open(a.sel).save(f"sel_{k}.png")
    sel, _, mask, cons = consistency(k, f"sel_{k}.png", a, W, H)
    Image.fromarray((cons * 255).astype(np.uint8)).save(f"cons_{k}.png")
    mask = mask * cons
    dep = np.load(f"depth_{k}.npy")
    X = np.load("texels.npz")
    iy, ix, P, N = X["iy"], X["ix"], X["P"], X["N"]
    px, py, dz = project_pts(c, P)
    ok = (px >= 0) & (px < W - 1) & (py >= 0) & (py < H - 1)
    dref = dep[np.clip(py.astype(int), 0, H - 1), np.clip(px.astype(int), 0, W - 1)]
    vis = ok & np.isfinite(dref) & (dz - dref < TOL)
    cc = [py - 0.5, px - 0.5]
    w = vis * np.clip(N @ np.array(c["back"]), 0, 1) ** POW * map_coordinates(edge_fade(dep), cc, order=1,
                                                                             mode="nearest")
    m = map_coordinates(mask, cc, order=1, mode="nearest") * vis
    wbt = wb[iy, ix]
    t = np.clip((w - wbt) / np.maximum(w, 1e-4) * 3, 0, 1)
    if force:                                    # repaint also where an earlier view saw it well
        t = np.maximum(t, np.clip(w / FORCE_W, 0, 1))
    t *= m
    t *= np.clip((w - WMIN) / WMIN, 0, 1)        # grazing texels keep their color
    if part != "all":
        ht = np.load("region.npz")["head_texels"]
        t[~ht if part == "head" else ht] = 0
    col = np.stack([map_coordinates(sel[..., j], cc, order=1, mode="nearest") for j in range(3)], -1)
    tex[iy, ix] = (1 - t[:, None]) * tex[iy, ix] + t[:, None] * col
    wb[iy, ix] = np.maximum(wbt, t * w)
    save_rgb(f"tex_{k}.png", tex)
    write16(f"wbest_{k}.png", wb)
    ch = t > 0.01
    print(f"view {k}: {int(vis.sum())} texels visible, {int(ch.sum())} changed (mean t {t[ch].mean() if ch.any() else 0:.2f}), "
          f"{100 * (1 - cons[np.isfinite(dep)].mean()):.1f} % of the view rejected by --cons; "
          f"texels with wbest > 0: {100 * (wb[iy, ix] > 0).mean():.1f} %")


SIDES = [(50, 10), (350, 10), (110, 10), (230, 10), (170, 10)]
HEAD_SIDES = [(40, -10), (340, 0), (110, 0), (250, 0)]


def sheet(tex, size_fig=(320, 736), size_head=(512, 736)):
    V, _, UV, T = mesh()
    tiles = []
    for az, el in SIDES:
        c = camera(az, el, V, np.ones(len(V), bool), *size_fig, 0.04)
        tiles.append(plain_render(tex, V, UV, T, c)[0])
    if head_faces(len(T)).any():
        sel = frame_sel(V, T, "head")
        for az, el in HEAD_SIDES:
            tiles.append(plain_render(tex, V, UV, T, camera(az, el, V, sel, *size_head, 0.08))[0])
    return np.concatenate(tiles, 1)


def cmd_preview(a):
    save_rgb(a.out, sheet(read_tex(a.k)))
    print("wrote", a.out)


def cmd_coverage(a):
    """Texture dimmed, tinted by wbest: red = never seen well by a projected view, yellow = grazing, green = good."""
    tex, wb = read_tex(a.k), read16(f"wbest_{a.k}.png")
    g = np.clip(wb / 0.5, 0, 1)[..., None]
    tint = np.where(g < 0.5, [1, 0.15, 0.1] + (g / 0.5) * [0, 0.75, 0], [1, 0.9, 0.1] + ((g - 0.5) / 0.5) * [-0.8, 0, 0])
    X = np.load("texels.npz")
    iy, ix = X["iy"], X["ix"]
    vis = 0.35 * tex
    vis[iy, ix] = 0.45 * tex[iy, ix] + 0.55 * tint[iy, ix]
    save_rgb(a.out, sheet(vis))
    w = wb[iy, ix]
    parts = {"all": np.ones(len(iy), bool)}
    if os.path.exists("region.npz"):
        ht = np.load("region.npz")["head_texels"]
        parts |= {"head": ht, "body": ~ht}
    for name, p in parts.items():
        if a.part in (None, name):
            print(f"{name}: {p.sum()} texels, never projected {100 * (w[p] == 0).mean():.1f} %, "
                  f"grazing only (wbest < 0.25) {100 * ((w[p] > 0) & (w[p] < 0.25)).mean():.1f} %")
    print("wrote", a.out)


def cmd_glb(a):
    import pygltflib as g
    m = g.GLTF2().load(str(np.load("mesh.npz")["glb"]))
    blob = bytearray(m.binary_blob())
    src = m.textures[m.materials[0].pbrMetallicRoughness.baseColorTexture.index].source
    buf = io.BytesIO()
    Image.open(f"tex_{a.k}.png").convert("RGB").save(buf, "PNG")
    new = buf.getvalue()
    m.images[src].mimeType = "image/png"
    parts, off = [], 0
    for i, bv in enumerate(m.bufferViews):
        data = new if i == m.images[src].bufferView else bytes(blob[(bv.byteOffset or 0):(bv.byteOffset or 0) + bv.byteLength])
        pad = (-off) % 4
        parts.append(b"\0" * pad)
        off += pad
        bv.byteOffset, bv.byteLength = off, len(data)
        parts.append(data)
        off += len(data)
    data = b"".join(parts)
    m.buffers[0].byteLength = len(data)
    m.set_binary_blob(data)
    m.save_binary(a.out)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")


def cmd_grey(a):
    im = np.array(Image.open(a.cutout).convert("RGBA"), np.float32) / 255.0
    rgb, alpha = im[..., :3], im[..., 3:]
    if a.despill:  # green screen spill: in the soft edge and 4 px inside it, green at most max(red, blue)
        band = ndi.binary_dilation(alpha[..., 0] < 0.99, iterations=4)
        g = np.minimum(rgb[..., 1], np.maximum(rgb[..., 0], rgb[..., 2]))
        rgb[..., 1] = np.where(band, g, rgb[..., 1])
    if a.alpha:   # transparent PNG (e.g. for image_to_3d) instead of grey
        Image.fromarray((np.clip(np.concatenate([rgb, alpha], -1), 0, 1) * 255 + 0.5).astype(np.uint8)).save(a.out)
    else:
        save_rgb(a.out, rgb * alpha + (1 - alpha) * GREY / 255.0)
    print("wrote", a.out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init")
    s.add_argument("model")
    s = sub.add_parser("region")
    s.add_argument("--split")
    s.add_argument("--z", type=float)
    s.add_argument("--radius", type=float)
    s = sub.add_parser("look")
    for name, typ in (("az", float), ("el", float)):
        s.add_argument(name, type=typ)
    s.add_argument("--size", required=True)
    s.add_argument("--zoom", type=float, default=1.0)
    s.add_argument("--center")
    s.add_argument("--frame", default="figure")
    s.add_argument("--tex", type=int, default=0)
    s.add_argument("--grid", type=float, nargs="?", const=0.0,
                   help="height lines with their z (step; default about 15 lines): read the neck height for region --z")
    s.add_argument("--out", required=True)
    s = sub.add_parser("render")
    s.add_argument("k", type=int)
    s.add_argument("az", type=float)
    s.add_argument("el", type=float)
    s.add_argument("--size", required=True)
    s.add_argument("--zoom", type=float, default=1.0)
    s.add_argument("--center")
    s.add_argument("--frame", default="figure")
    s.add_argument("--part", choices=["all", "body", "head"])
    s.add_argument("--force", action="store_true")
    s.add_argument("--box")
    s = sub.add_parser("mask")
    s.add_argument("k", type=int)
    s.add_argument("--box", action="append")
    s.add_argument("--color", action="append")
    s.add_argument("--tol", type=int, default=40)
    s.add_argument("--image")
    s.add_argument("--grow", type=int, default=8)
    s = sub.add_parser("check")
    s.add_argument("k", type=int)
    s.add_argument("candidates", nargs="+")
    s.add_argument("--out", required=True)
    s.add_argument("--cons", type=lambda v: [float(x) for x in v.split(",")], default=[0.5],
                   help="threshold(s) to show, e.g. 0.5,0.8: one row per candidate and value")
    s.add_argument("--cons-width", type=float, default=0.10)
    s.add_argument("--cons-grow", type=int, default=12)
    s = sub.add_parser("project")
    s.add_argument("k", type=int)
    s.add_argument("--part", choices=["all", "body", "head"])
    s.add_argument("--cons", type=float, default=0.5)
    s.add_argument("--cons-width", type=float, default=0.10)
    s.add_argument("--cons-grow", type=int, default=12)
    s.add_argument("--force", action="store_true")
    s.add_argument("--sel", help="candidate to project (copied to sel_K.png); default: sel_K.png")
    for name in ("coverage", "preview", "glb"):
        s = sub.add_parser(name)
        s.add_argument("k", type=int)
        s.add_argument("--out", required=True)
        if name == "coverage":
            s.add_argument("--part", choices=["all", "body", "head"])
    s = sub.add_parser("grey")
    s.add_argument("cutout")
    s.add_argument("out")
    s.add_argument("--despill", action="store_true")
    s.add_argument("--alpha", action="store_true", help="keep the transparency instead of putting it on grey")
    a = p.parse_args(argv)
    {"init": cmd_init, "region": cmd_region, "look": cmd_look, "render": cmd_render, "mask": cmd_mask, "check": cmd_check, "project": cmd_project,
     "coverage": cmd_coverage, "preview": cmd_preview, "glb": cmd_glb, "grey": cmd_grey}[a.cmd](a)


if __name__ == "__main__":
    main()
