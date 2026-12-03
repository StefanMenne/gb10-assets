"""Dashboard previews: small WebP copies of the image inputs and outputs of each job, and its full parameters.

They live in <jobs_dir>/previews/<job_id>/ and outlast the job, which the client usually deletes right after
fetching it. Inputs and parameters are stored when the job starts, outputs while it runs (on request of the
dashboard) and when it ends. The longer side is at most PREVIEW_PX; above MAX_BYTES in all, the previews of
the oldest jobs are deleted. Only with DASHBOARD_DETAILS=1: the dashboard shows job content only then.
"""
from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

PREVIEW_PX = 640
QUALITY = 82
MAX_BYTES = 200 * 1024**2
MAX_FILES = 32                  # per job and side (in, out): sprite and frame jobs can write hundreds
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SKIPPED = {"sheet.png"}         # contact sheet: the same images again, smaller
META = "meta.json"


class Previews:
    def __init__(self, root: Path, enabled: bool):
        self.root = root
        self.enabled = enabled
        self._lock = threading.Lock()

    def _dir(self, job_id: str) -> Path:
        return self.root / job_id

    def _meta(self, job_id: str) -> dict | None:
        try:
            return json.loads((self._dir(job_id) / META).read_text())
        except (OSError, ValueError):
            return None

    def update(self, job_id: str, job_path: Path, tool: str, params: dict | None = None) -> None:
        """Make previews of image files in job_path/in and job_path/out that are new or changed since the last call;
        params (the full job parameters) only once, at the start. Never raises: previews must not fail a job."""
        if not self.enabled:
            return
        try:
            with self._lock:
                self._update(job_id, job_path, tool, params)
        except Exception:  # noqa: BLE001 - a broken image or a full disk only costs the preview
            pass

    def _update(self, job_id: str, job_path: Path, tool: str, params: dict | None) -> None:
        d = self._dir(job_id)
        d.mkdir(parents=True, exist_ok=True)
        meta = self._meta(job_id) or {"tool": tool, "params": None, "files": {"in": [], "out": []}}
        if params is not None:
            meta["params"] = {k: (f"<{len(v)} characters of code>" if k == "code" and isinstance(v, str) else v)
                              for k, v in params.items() if v is not None}
        for side in ("in", "out"):
            known = {f["name"]: f for f in meta["files"][side]}
            try:
                names = sorted(p.name for p in (job_path / side).iterdir()
                               if p.suffix.lower() in IMAGE_SUFFIXES and p.name not in SKIPPED)
            except OSError:
                names = []
            if side == "in":  # in the order of the parameters: image 1, 2, 3, then the mask
                order = {name: i for i, name in enumerate(dict.fromkeys(_strings(meta["params"])))}
                names.sort(key=lambda n: order.get(n, len(order)))
            entries = []
            for name in names[:MAX_FILES]:
                src = job_path / side / name
                st = src.stat()
                old = known.get(name)
                if old and old["mtime"] == st.st_mtime and old["size"] == st.st_size:
                    entries.append(old)
                    continue
                entry = _preview(src, d / f"{side}-{name}.webp")
                if entry:
                    entries.append({"name": name, "file": f"{side}-{name}.webp", "mtime": st.st_mtime,
                                    "size": st.st_size, **entry})
            meta["files"][side] = entries
            meta[f"{side}_more"] = max(0, len(names) - MAX_FILES)
        tmp = d / (META + ".tmp")
        tmp.write_text(json.dumps(meta))
        tmp.replace(d / META)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            return self._meta(job_id)

    def file(self, job_id: str, name: str) -> Path | None:
        meta = self.get(job_id)
        if not meta or not any(f["file"] == name for side in ("in", "out") for f in meta["files"][side]):
            return None
        return self._dir(job_id) / name

    def prune(self) -> None:
        """Delete the previews of the oldest jobs while all together are above MAX_BYTES."""
        if not self.enabled:
            return
        with self._lock:
            try:
                jobs = []
                for d in self.root.iterdir():
                    size = sum(f.stat().st_size for f in d.iterdir())
                    jobs.append(((d / META).stat().st_mtime if (d / META).exists() else 0, size, d))
            except OSError:
                return
            total = sum(size for _, size, _ in jobs)
            for _, size, d in sorted(jobs):
                if total <= MAX_BYTES:
                    break
                shutil.rmtree(d, ignore_errors=True)
                total -= size


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    return [s for v in value for s in _strings(v)] if isinstance(value, list) else []


def _preview(src: Path, dst: Path) -> dict | None:
    """WebP of at most PREVIEW_PX on the longer side; None if src cannot be read (yet: still being written)."""
    from PIL import Image

    try:
        with Image.open(src) as im:
            im.load()
            size = im.size
            if im.mode.startswith("I"):  # 16-bit, e.g. a depth map
                im = im.convert("I").point(lambda v: v * (1 / 256)).convert("L")
            if im.mode not in ("RGB", "RGBA"):
                im = im.convert("RGBA" if "A" in im.getbands() or "transparency" in im.info else "RGB")
            im.thumbnail((PREVIEW_PX, PREVIEW_PX), Image.LANCZOS)
            tmp = dst.with_suffix(".tmp")
            im.save(tmp, "WEBP", quality=QUALITY, method=4)
            tmp.replace(dst)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    return {"width": size[0], "height": size[1]}
