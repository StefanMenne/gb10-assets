"""plugin/skills/video/scripts/colormatch.py: color match of a synthetic video with a color shift and drift."""
import importlib.util
import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from gb10_assets.server.config import REPO_ROOT

SCRIPT = REPO_ROOT / "plugin" / "skills" / "video" / "scripts" / "colormatch.py"
W, H, N = 320, 192, 25


@pytest.fixture(scope="module")
def cm():
    spec = importlib.util.spec_from_file_location("colormatch", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scene(seed=0):
    """Smooth gradients plus a few colored blocks, uint8 RGB."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W] / np.array([H, W])[:, None, None]
    img = np.stack([0.2 + 0.6 * x, 0.3 + 0.5 * y, 0.7 - 0.4 * x * y], -1)
    for _ in range(6):
        y0, x0 = rng.integers(0, H - 40), rng.integers(0, W - 60)
        img[y0:y0 + 40, x0:x0 + 60] = rng.uniform(0.05, 0.95, 3)
    return (img * 255).astype(np.uint8)


def distort(rgb, t):
    """LTX-like deviation: warmer, less contrast, drifting darker over the clip."""
    x = rgb / 255.0
    x = 0.08 + 0.85 * x ** 1.1 + np.array([0.03, 0.0, -0.03]) - 0.002 * t
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def frames_zip(path, frames):
    with zipfile.ZipFile(path, "w") as z:
        for i, f in enumerate(frames):
            buf = Image.fromarray(f)
            with z.open(f"frame_{i:04d}.png", "w") as fh:
                buf.save(fh, "PNG")


def read_zip(path):
    with zipfile.ZipFile(path) as z:
        return [np.asarray(Image.open(z.open(n)).convert("RGB")) for n in sorted(z.namelist())]


def de(cm, a, b):
    return float(np.linalg.norm(cm.to_lab(a / 255.0) - cm.to_lab(b / 255.0), axis=-1).mean())


@pytest.fixture
def clip(tmp_path):
    """A panning scene (2 px per frame), distorted, as a frames zip; the images of frame 0 and the last frame."""
    wide = np.concatenate([scene(0), scene(1)], 1)
    truth = [wide[:, 2 * t:2 * t + W] for t in range(N)]
    frames_zip(tmp_path / "video.zip", [distort(f, t) for t, f in enumerate(truth)])
    Image.fromarray(truth[0]).save(tmp_path / "first.png")
    Image.fromarray(truth[-1]).save(tmp_path / "last.png")
    return tmp_path, truth


def test_keyframes_match_after_correction(cm, clip):
    d, truth = clip
    report = cm.match(d / "video.zip", [d / "first.png", d / "last.png"], d / "out.zip")
    assert [k["frame"] for k in report["keyframes"]] == [0, N - 1]
    for k in report["keyframes"]:
        assert k["delta_e_before"]["color"] > 5
        assert k["delta_e_after"]["color"] < 0.5
        assert k["delta_e_after"]["all"] < 1.5
    out = read_zip(d / "out.zip")
    assert len(out) == N
    # the drift in the middle is corrected too, by blending the two mappings
    mid = N // 2
    assert de(cm, out[mid], truth[mid]) < 0.4 * de(cm, distort(truth[mid], mid), truth[mid])


def test_single_image_holds_its_mapping(cm, clip):
    d, truth = clip
    cm.match(d / "video.zip", [d / "first.png"], d / "out", residual_s=0)
    out = [np.asarray(Image.open(p)) for p in sorted((d / "out").glob("*.png"))]
    assert de(cm, out[0], truth[0]) < 1.5
    assert de(cm, out[-1], truth[-1]) < de(cm, distort(truth[-1], N - 1), truth[-1])


def test_exact_replaces_keyframe(cm, clip):
    d, truth = clip
    cm.match(d / "video.zip", [d / "first.png"], d / "out.zip", exact=True)
    assert np.array_equal(read_zip(d / "out.zip")[0], truth[0])


def test_positions(cm):
    assert cm.keyframe_positions(1, 121) == [0]
    assert cm.keyframe_positions(3, 121) == [0, 60, 120]
    assert cm.keyframe_positions(2, 121, [0, 64]) == [0, 64]
    with pytest.raises(ValueError):
        cm.keyframe_positions(2, 121, [0, 0])


def test_mp4_roundtrip_keeps_colors(cm, tmp_path):
    pytest.importorskip("av")
    frames = [scene(s) for s in range(3)]
    w = cm.Writer(tmp_path / "v.mp4", W, H, 24, crf=0)
    for f in frames:
        w.write(f)
    w.close()
    v = cm.Video(tmp_path / "v.mp4")
    assert v.count == 3 and v.fps == 24
    back = [rgb for _, rgb in v.frames()]
    for a, b in zip(frames, back):
        assert de(cm, a, b) < 1.5   # 4:2:0 at the block edges only


def test_find(cm, clip):
    d, truth = clip
    other = d / "other.png"
    Image.fromarray(scene(7)).save(other)
    result = cm.find([d / "video.zip"], [other, d / "first.png", d / "last.png"])
    assert result[0]["first"]["image"] == d / "first.png"
    assert result[0]["images"] == [d / "first.png", d / "last.png"]
    json.dumps(result, default=str)
