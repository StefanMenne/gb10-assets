# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "pillow>=10", "scipy>=1.11", "av>=14"]
# ///
"""Match the colors of an LTX video to its keyframe images, after the generation.

Run with `uv run colormatch.py COMMAND ...` (uv installs the dependencies above).

    match VIDEO --images A.png [B.png ...] --out OUT [--at 0,120] [--fps 24]
          [--residual-s 0.75 | --no-residual] [--exact] [--crf 12] [--audio SRC.mp4] [--sheet CHECK.jpg]
    find VIDEO... --candidates IMG... [--out MAP.json]
    batch LIST.json [--jobs 4]

VIDEO is the raw output of generate_video: video_<seed>_frames.zip (best), a directory of PNG frames or the MP4.
OUT is a .mp4 (H.264, BT.709, the audio of an MP4 source is copied), a .zip of PNGs (frame_0000.png, ...) or a
directory. Images bind like in the worker: one image at frame 0, several spread evenly over the clip
(frame round(i * (N - 1) / (n - 1))); --at gives other frame numbers (audio_to_video puts every image at 0).

The method only compares the images with the finished frames, LTX itself is not involved:
  1. global: per keyframe a color mapping from the generated frame to the image (2nd-order polynomial in RGB,
     pulled towards identity), fitted on the pixels that agree after a first fit, so moved content does not
     count. Applied to every frame; between two keyframes the mappings are blended linearly, before the first
     and after the last the nearest one holds.
  2. residual: what is left at the keyframe (image minus mapped frame), blurred to the low frequencies and
     masked to the agreeing pixels, added at full strength on the keyframe and faded out over --residual-s
     (at most up to the neighbouring keyframe), because the content moves away from it.
  3. --exact: the keyframe frame itself becomes the image, pixel for pixel (fine detail pops on the next frame;
     only for hard cuts from the still to the video).
`match` prints a JSON report: per keyframe the CIE76 Delta E between image and frame before and after, on the
agreeing pixels (and their share): "color" on blurred copies, which the correction brings close to 0, "all"
(mean, 95th percentile) including the fine detail that the VAE renders differently and no color correction
changes. Below ~1 a color difference is hard to see.

`find` recovers which images belong to old videos: frame 0 and the last frame against all candidates
(thumbnails, Delta E); it suggests `images` = [first, last] if the last frame matches about as well as frame 0,
else [first]. Middle keyframes are not searched.
`batch` runs `match` for a JSON list of {"video", "images", "out"} (optional "at", "exact", "residual_s",
"crf", "fps", "audio", "sheet") in parallel and prints one report per entry.
"""
import argparse
import io
import json
import math
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageDraw
from scipy import ndimage

FIT_WIDTH = 384        # fitting and residual resolution (long side)
RIDGE = 0.02           # pull of the polynomial towards identity, per pixel share
RESIDUAL_SIGMA = 3.0   # blur of the residual at FIT_WIDTH (~1/128 of the long side)


# ------------------------------------------------------------------------------------------------- images
def load_image(path):
    """sRGB uint8 RGB like LTX reads its keyframes (ICC profile converted, alpha dropped)."""
    with Image.open(path) as im:
        im = im.copy()
    icc = im.info.get("icc_profile")
    if im.mode == "RGBA":
        im = im.convert("RGB")
    if icc:
        try:
            im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                           ImageCms.createProfile("sRGB"), outputMode="RGB")
        except (ImageCms.PyCMSError, OSError, ValueError):
            im = im.convert("RGB")
    return np.asarray(im.convert("RGB"))


def cover_crop(rgb, width, height):
    """Scale to cover width x height and crop the center, like LTX's resize_and_center_crop."""
    h, w = rgb.shape[:2]
    scale = max(height / h, width / w)
    nw, nh = math.ceil(w * scale), math.ceil(h * scale)
    im = Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR)
    top, left = (nh - height) // 2, (nw - width) // 2
    return np.asarray(im)[top:top + height, left:left + width]


def small(rgb, long_side=FIT_WIDTH):
    """Area-downsampled float copy in [0, 1]."""
    h, w = rgb.shape[:2]
    s = long_side / max(h, w)
    size = (max(1, round(w * s)), max(1, round(h * s)))
    return np.asarray(Image.fromarray(rgb).resize(size, Image.BOX), dtype=np.float32) / 255


def to_lab(rgb):
    """sRGB [0, 1] -> CIELAB (D65)."""
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def delta_e(a, b, mask=None):
    d = np.linalg.norm(to_lab(a) - to_lab(b), axis=-1)
    d = d[mask] if mask is not None else d.ravel()
    return (round(float(d.mean()), 2), round(float(np.percentile(d, 95)), 2)) if d.size else (None, None)


def color_error(a, b, mask):
    """Delta E of the colors (both blurred like the residual, what the correction can reach) and of everything
    (colors plus the fine detail the VAE renders differently)."""
    blur = lambda x: np.stack([ndimage.gaussian_filter(x[..., c], RESIDUAL_SIGMA) for c in range(3)], -1)  # noqa: E731
    color, _ = delta_e(blur(a), blur(b), mask)
    total, p95 = delta_e(a, b, mask)
    return {"color": color, "all": total, "all_p95": p95}


# ------------------------------------------------------------------------------------------------- video I/O
YUV_K = {"709": (0.2126, 0.0722), "601": (0.299, 0.114)}


def yuv_to_rgb(y, u, v, matrix, full):
    kr, kb = YUV_K[matrix]
    kg = 1 - kr - kb
    h, w = y.shape
    u = np.repeat(np.repeat(u, 2, 0), 2, 1)[:h, :w].astype(np.float32)
    v = np.repeat(np.repeat(v, 2, 0), 2, 1)[:h, :w].astype(np.float32)
    if full:
        y, cb, cr = y / 255.0, (u - 128) / 255.0, (v - 128) / 255.0
    else:
        y, cb, cr = (y - 16) / 219.0, (u - 128) / 224.0, (v - 128) / 224.0
    r = y + 2 * (1 - kr) * cr
    b = y + 2 * (1 - kb) * cb
    g = (y - kr * r - kb * b) / kg
    return (np.clip(np.stack([r, g, b], -1), 0, 1) * 255 + 0.5).astype(np.uint8)


def rgb_to_i420(rgb):
    """uint8 RGB -> yuv420p (BT.709, limited range) as one (H * 3/2, W) plane array."""
    kr, kb = YUV_K["709"]
    x = rgb.astype(np.float32) / 255
    y = kr * x[..., 0] + (1 - kr - kb) * x[..., 1] + kb * x[..., 2]
    cb = (x[..., 2] - y) / (2 * (1 - kb))
    cr = (x[..., 0] - y) / (2 * (1 - kr))
    h, w = y.shape
    sub = lambda c: c.reshape(h // 2, 2, w // 2, 2).mean((1, 3))  # noqa: E731
    q = lambda a: np.clip(a + 0.5, 0, 255).astype(np.uint8)  # noqa: E731
    return np.concatenate([q(16 + 219 * y).ravel(), q(128 + 224 * sub(cb)).ravel(),
                           q(128 + 224 * sub(cr)).ravel()]).reshape(h * 3 // 2, w)


class Video:
    """Frames of a frames zip, a PNG directory or an MP4, as uint8 RGB (H, W, 3)."""

    def __init__(self, path, fps=None):
        self.path = Path(path)
        self.is_mp4 = self.path.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm")
        if self.is_mp4:
            import av

            with av.open(str(self.path)) as c:
                s = c.streams.video[0]
                self.fps = float(s.average_rate or 24)
                self.width, self.height = s.codec_context.width, s.codec_context.height
                self.count = sum(1 for _ in c.demux(s) if _.size)   # packets: exact without decoding
        else:
            if self.path.suffix.lower() == ".zip":
                with zipfile.ZipFile(self.path) as z:
                    self.names = sorted(n for n in z.namelist() if n.lower().endswith(".png"))
            else:
                self.names = sorted(str(p) for p in self.path.glob("*.png"))
            if not self.names:
                raise ValueError(f"{path}: no PNG frames")
            self.fps = 24.0
            self.width, self.height = Image.open(self._open(self.names[0])).size
            self.count = len(self.names)
        if fps:
            self.fps = float(fps)

    def _open(self, name):
        if self.path.suffix.lower() == ".zip":
            with zipfile.ZipFile(self.path) as z:
                return io.BytesIO(z.read(name))
        return name

    def frames(self, wanted=None):
        """(index, rgb) in order; only the indices in `wanted` if given."""
        if not self.is_mp4:
            names = self.names if wanted is None else [self.names[i] for i in sorted(wanted)]
            idx = range(self.count) if wanted is None else sorted(wanted)
            if self.path.suffix.lower() == ".zip":
                with zipfile.ZipFile(self.path) as z:
                    for i, n in zip(idx, names):
                        yield i, np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB"))
            else:
                for i, n in zip(idx, names):
                    yield i, np.asarray(Image.open(n).convert("RGB"))
            return
        import av

        last = max(wanted) if wanted else None
        with av.open(str(self.path)) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            for i, f in enumerate(c.decode(s)):
                if last is not None and i > last:
                    break
                if wanted is not None and i not in wanted:
                    continue
                yield i, self._rgb(f)

    @staticmethod
    def _rgb(frame):
        if frame.format.name not in ("yuv420p", "yuvj420p"):
            return frame.to_ndarray(format="rgb24")
        planes = frame.to_ndarray()   # (H * 3/2, W) for yuv420p
        h, w = frame.height, frame.width
        y = planes[:h].astype(np.float32)
        u = planes[h:h + h // 4].reshape(h // 2, w // 2)
        v = planes[h + h // 4:h + h // 2].reshape(h // 2, w // 2)
        cs = int(frame.colorspace) if frame.colorspace is not None else 2
        matrix = "601" if cs in (5, 6) or (cs == 2 and h < 720) else "709"
        full = frame.format.name == "yuvj420p" or int(frame.color_range or 0) == 2
        return yuv_to_rgb(y, u, v, matrix, full)


class Writer:
    """Writes uint8 RGB frames to .mp4, .zip or a directory."""

    def __init__(self, path, width, height, fps, crf=12, audio=None):
        self.path = Path(path)
        self.kind = "mp4" if self.path.suffix.lower() == ".mp4" else "zip" if self.path.suffix.lower() == ".zip" \
            else "dir"
        self.count = 0
        self.src = self.src_audio = self.out_audio = None
        if self.kind == "mp4":
            import av
            from fractions import Fraction

            self.c = av.open(str(self.path), "w", options={"movflags": "+faststart"})
            rate = Fraction(fps).limit_denominator(1001)
            self.s = self.c.add_stream("libx264", rate=rate, options={"crf": str(crf), "preset": "medium"})
            self.s.width, self.s.height, self.s.pix_fmt = width, height, "yuv420p"
            cc = self.s.codec_context
            cc.colorspace, cc.color_range = 1, 1           # BT.709, limited range
            cc.color_primaries, cc.color_trc = 1, 1
            if audio:   # streams must exist before the first packet is written
                self.src = av.open(str(audio))
                if self.src.streams.audio:
                    self.src_audio = self.src.streams.audio[0]
                    self.out_audio = self.c.add_stream_from_template(self.src_audio)
        else:
            self.pool = ThreadPoolExecutor(8)
            self.pending = []
            if self.kind == "zip":
                self.z = zipfile.ZipFile(self.path, "w", zipfile.ZIP_STORED)
            else:
                self.path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _png(rgb):
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, "PNG", compress_level=6)
        return buf.getvalue()

    def _flush(self, keep):
        while len(self.pending) > keep:
            name, fut = self.pending.pop(0)
            if self.kind == "zip":
                self.z.writestr(name, fut.result())
            else:
                (self.path / name).write_bytes(fut.result())

    def write(self, rgb):
        if self.kind == "mp4":
            import av

            f = av.VideoFrame.from_ndarray(rgb_to_i420(rgb), format="yuv420p")
            f.colorspace, f.color_range = 1, 1
            for p in self.s.encode(f):
                self.c.mux(p)
        else:
            self.pending.append((f"frame_{self.count:04d}.png", self.pool.submit(self._png, rgb)))
            self._flush(16)
        self.count += 1

    def close(self):
        if self.kind == "mp4":
            for p in self.s.encode(None):
                self.c.mux(p)
            try:
                if self.out_audio is not None:
                    for p in self.src.demux(self.src_audio):
                        if p.dts is not None:
                            p.stream = self.out_audio
                            self.c.mux(p)
            finally:
                if self.src is not None:
                    self.src.close()
                self.c.close()
        else:
            self._flush(0)
            self.pool.shutdown()
            if self.kind == "zip":
                self.z.close()


# ------------------------------------------------------------------------------------------------- fit
def features(x):
    """(..., 3) -> (..., 10): r, g, b, r², g², b², rg, rb, gb, 1."""
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    return np.stack([r, g, b, r * r, g * g, b * b, r * g, r * b, g * b, np.ones_like(r)], -1)


IDENTITY = np.zeros((10, 3), np.float32)
IDENTITY[0, 0] = IDENTITY[1, 1] = IDENTITY[2, 2] = 1


def apply(coef, rgb_u8):
    x = rgb_u8.astype(np.float32) / 255
    return np.clip(features(x) @ coef, 0, 1)


def fit(source, target):
    """Polynomial color mapping source -> target (both (h, w, 3) in [0, 1]) and the mask of agreeing pixels.

    Weighted ridge regression towards identity; after each pass pixels whose error is far above the typical
    one (moved or changed content) are dropped."""
    phi = features(source).reshape(-1, 10).astype(np.float64)
    t = target.reshape(-1, 3).astype(np.float64)
    keep = np.ones(len(t), bool)
    coef = IDENTITY.astype(np.float64)
    for _ in range(4):
        p, y = phi[keep], t[keep]
        lam = RIDGE * len(p)
        coef = np.linalg.solve(p.T @ p + lam * np.eye(10), p.T @ y + lam * IDENTITY)
        err = np.linalg.norm(phi @ coef - t, axis=1)
        base = np.median(err[keep])
        keep = err < max(4 * base, 0.04)
    return coef.astype(np.float32), keep.reshape(source.shape[:2])


def residual_map(source, target, coef, mask, width, height):
    """Low-frequency rest (target - mapped source) on the agreeing pixels, at full size."""
    diff = (target - np.clip(features(source) @ coef, 0, 1)) * mask[..., None]
    w = ndimage.gaussian_filter(mask.astype(np.float32), RESIDUAL_SIGMA)
    d = np.stack([ndimage.gaussian_filter(diff[..., c], RESIDUAL_SIGMA) for c in range(3)], -1)
    d = d / np.maximum(w, 1e-3)[..., None] * np.clip(w / 0.2, 0, 1)[..., None]   # fade where few pixels agree
    return np.stack([np.asarray(Image.fromarray(d[..., c].astype(np.float32), "F").resize((width, height),
                                Image.BILINEAR)) for c in range(3)], -1)


def keyframe_positions(n_images, count, at=None):
    if at:
        pos = [int(a) for a in at]
        if len(pos) != n_images:
            raise ValueError(f"--at has {len(pos)} positions for {n_images} images")
    else:
        pos = [round(i * (count - 1) / max(1, n_images - 1)) for i in range(n_images)]
    if len(set(pos)) != len(pos) or any(p < 0 or p >= count for p in pos):
        raise ValueError(f"keyframe positions {pos} invalid for {count} frames")
    return pos


# ------------------------------------------------------------------------------------------------- match
def match(video, images, out, at=None, fps=None, residual_s=0.75, exact=False, crf=12, audio=None, sheet=None):
    v = Video(video, fps)
    pos = keyframe_positions(len(images), v.count, at)
    order = sorted(range(len(images)), key=lambda i: pos[i])
    pos, images = [pos[i] for i in order], [images[i] for i in order]
    targets = [cover_crop(load_image(p), v.width, v.height) for p in images]
    frames = dict(v.frames(set(pos)))
    keys = []
    for p, img, tgt in zip(pos, images, targets):
        s, t = small(frames[p]), small(tgt)
        coef, mask = fit(s, t)
        res = residual_map(s, t, coef, mask, v.width, v.height) if residual_s > 0 else None
        after = np.clip(features(s) @ coef, 0, 1)
        if res is not None:
            after = np.clip(after + small_float(res, s.shape), 0, 1)
        keys.append({"frame": p, "image": str(img), "coef": coef, "residual": res, "target": tgt,
                     "agreeing": round(float(mask.mean()), 3),
                     "before": color_error(s, t, mask), "after": color_error(after, t, mask)})

    span = residual_s * v.fps
    writer = Writer(out, v.width, v.height, v.fps, crf, audio or (video if v.is_mp4 else None))
    shots = {}
    try:
        for i, rgb in v.frames():
            out_rgb = correct(i, rgb, keys, span, exact)
            if sheet is not None and i in pos:
                shots[i] = (rgb, out_rgb)
            writer.write(out_rgb)
    finally:
        writer.close()
    if writer.count != v.count:
        raise RuntimeError(f"{video}: wrote {writer.count} of {v.count} frames")
    if sheet:
        make_sheet(sheet, keys, shots)
    return {"video": str(video), "out": str(out), "frames": v.count, "fps": round(v.fps, 3),
            "keyframes": [{k: kf[k] for k in ("frame", "image", "agreeing")}
                          | {"delta_e_before": kf["before"], "delta_e_after": kf["after"]} for kf in keys]}


def small_float(full, shape):
    h, w = shape[:2]
    return np.stack([np.asarray(Image.fromarray(full[..., c], "F").resize((w, h), Image.BOX))
                     for c in range(3)], -1)


def correct(i, rgb, keys, span, exact):
    """Corrected frame i: blended global mapping plus the fading residuals of the keyframes."""
    if exact:
        for k in keys:
            if k["frame"] == i:
                return k["target"]
    pos = [k["frame"] for k in keys]
    if i <= pos[0]:
        coef = keys[0]["coef"]
    elif i >= pos[-1]:
        coef = keys[-1]["coef"]
    else:
        j = next(j for j in range(len(pos) - 1) if pos[j] <= i < pos[j + 1])
        a = (i - pos[j]) / (pos[j + 1] - pos[j])
        coef = (1 - a) * keys[j]["coef"] + a * keys[j + 1]["coef"]
    x = features(rgb.astype(np.float32) / 255) @ coef
    for j, k in enumerate(keys):
        if k["residual"] is None:
            continue
        reach = span
        for nb in (j - 1, j + 1):
            if 0 <= nb < len(keys):
                reach = min(reach, abs(pos[nb] - pos[j]))
        d = abs(i - pos[j])
        if d < reach:
            x += (0.5 + 0.5 * math.cos(math.pi * d / reach)) * k["residual"]
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def make_sheet(path, keys, shots, width=360):
    """Per keyframe one row: image | LTX frame | corrected, with Delta E."""
    rows = []
    for k in keys:
        raw, fixed = shots[k["frame"]]
        h = round(width * raw.shape[0] / raw.shape[1])
        row = Image.new("RGB", (3 * width, h + 22), "white")
        d = ImageDraw.Draw(row)
        for c, (rgb, label) in enumerate([(k["target"], f"image  {Path(k['image']).name}"),
                                          (raw, f"LTX frame {k['frame']}  dE color {k['before']['color']}"),
                                          (fixed, f"corrected  dE color {k['after']['color']}")]):
            row.paste(Image.fromarray(rgb).resize((width, h), Image.BILINEAR), (c * width, 22))
            d.text((c * width + 6, 5), label, fill="black")
        rows.append(row)
    sheet = Image.new("RGB", (3 * width, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    sheet.save(path, quality=90)


# ------------------------------------------------------------------------------------------------- find
def find(videos, candidates, long_side=64):
    """Best matching candidate for frame 0 and the last frame of each video."""
    cand = {p: load_image(p) for p in candidates}
    thumbs = {}
    result = []
    for video in videos:
        v = Video(video)
        aspect = (v.width, v.height)
        if aspect not in thumbs:
            thumbs[aspect] = {p: small(cover_crop(rgb, v.width, v.height), long_side) for p, rgb in cand.items()}
        ends = dict(v.frames({0, v.count - 1}))
        entry = {"video": str(video), "frames": v.count}
        for name, idx in (("first", 0), ("last", v.count - 1)):
            f = small(ends[idx], long_side)
            scores = sorted((delta_e(f, t)[0], p) for p, t in thumbs[aspect].items())
            entry[name] = {"image": scores[0][1], "delta_e": scores[0][0],
                           "runner_up_delta_e": scores[1][0] if len(scores) > 1 else None}
        first, last = entry["first"], entry["last"]
        # the last frame was a keyframe if it matches about as well as frame 0 (which LTX replaces)
        entry["images"] = [first["image"]] + ([last["image"]] if last["delta_e"] < max(5, 2 * first["delta_e"])
                                              else [])
        result.append(entry)
    return result


# ------------------------------------------------------------------------------------------------- CLI
def _batch_one(entry):
    try:
        kw = {k: entry[k] for k in ("at", "fps", "residual_s", "exact", "crf", "audio", "sheet") if k in entry}
        return match(entry["video"], entry["images"], entry["out"], **kw)
    except Exception as e:   # one broken entry must not stop the batch
        return {"video": entry.get("video"), "error": f"{type(e).__name__}: {e}"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("match", help="correct one video")
    m.add_argument("video")
    m.add_argument("--images", nargs="+", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--at", type=lambda s: [int(x) for x in s.split(",")], help="frame numbers, e.g. 0,120")
    m.add_argument("--fps", type=float, help="frame rate of PNG frames (default 24)")
    m.add_argument("--residual-s", type=float, default=0.75, help="fade-out of the residual in seconds")
    m.add_argument("--no-residual", action="store_true", help="global mapping only")
    m.add_argument("--exact", action="store_true", help="keyframe frames become the images exactly")
    m.add_argument("--crf", type=int, default=12, help="H.264 quality of an .mp4 output")
    m.add_argument("--audio", help="take the audio from this file (default: the source MP4)")
    m.add_argument("--sheet", help="JPEG with image | LTX frame | corrected per keyframe")
    f = sub.add_parser("find", help="which images belong to which video")
    f.add_argument("videos", nargs="+")
    f.add_argument("--candidates", nargs="+", required=True)
    f.add_argument("--out")
    b = sub.add_parser("batch", help="match a JSON list of videos in parallel")
    b.add_argument("list")
    b.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)

    if a.cmd == "match":
        report = match(a.video, a.images, a.out, at=a.at, fps=a.fps,
                       residual_s=0 if a.no_residual else a.residual_s, exact=a.exact, crf=a.crf,
                       audio=a.audio, sheet=a.sheet)
        print(json.dumps(report, indent=1))
    elif a.cmd == "find":
        result = find(a.videos, a.candidates)
        if a.out:
            Path(a.out).write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))
    else:
        entries = json.loads(Path(a.list).read_text())
        with ProcessPoolExecutor(a.jobs) as pool:
            for report in pool.map(_batch_one, entries):
                print(json.dumps(report), flush=True)
                if "error" in report:
                    print(f"error: {report['video']}: {report['error']}", file=sys.stderr)


if __name__ == "__main__":
    main()
