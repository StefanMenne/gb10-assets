import io
import os
import time

import pytest
from conftest import FakeWorker, wait_for
from fastapi.testclient import TestClient
from PIL import Image
from test_server import AUTH, make_queue, submit

from gb10_assets.server import previews as previews_mod
from gb10_assets.server.app import create_app
from gb10_assets.server.monitor import log_progress
from gb10_assets.server.previews import Previews


def png(size=(1200, 800), mode="RGB", color=(200, 30, 30)):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def job(tmp_path):
    path = tmp_path / "job"
    (path / "in").mkdir(parents=True)
    (path / "out").mkdir()
    (path / "in" / "a.png").write_bytes(png())
    (path / "in" / "depth.png").write_bytes(png((512, 512), "I;16", 40000))
    (path / "in" / "voice.wav").write_bytes(b"RIFF")
    return path


def test_previews_of_inputs_and_outputs(tmp_path, job):
    pv = Previews(tmp_path / "previews", enabled=True)
    pv.update("j1", job, "qwen-image-edit", {"prompt": "p" * 500, "images": ["depth.png", "a.png"], "seed": None,
                                             "code": "x = 1"})
    meta = pv.get("j1")
    assert meta["params"] == {"prompt": "p" * 500, "images": ["depth.png", "a.png"], "code": "<5 characters of code>"}
    assert [f["name"] for f in meta["files"]["in"]] == ["depth.png", "a.png"]  # images only, as in the params
    assert meta["files"]["out"] == []
    a = meta["files"]["in"][1]
    assert (a["width"], a["height"]) == (1200, 800)
    with Image.open(pv.file("j1", a["file"])) as im:
        assert im.format == "WEBP" and im.size == (640, 427)
    with Image.open(pv.file("j1", "in-depth.png.webp")) as im:
        assert im.convert("L").getpixel((0, 0)) == 40000 // 256  # 16 bit scaled, not clipped

    (job / "out" / "image_1.png").write_bytes(b"half a png")  # still being written: skipped, retried later
    (job / "out" / "sheet.png").write_bytes(png())
    pv.update("j1", job, "qwen-image-edit")
    assert pv.get("j1")["files"]["out"] == []
    (job / "out" / "image_1.png").write_bytes(png((300, 200)))
    pv.update("j1", job, "qwen-image-edit")
    meta = pv.get("j1")
    assert [f["name"] for f in meta["files"]["out"]] == ["image_1.png"]  # no contact sheet
    assert meta["params"]["prompt"] == "p" * 500  # kept from the start
    assert pv.file("j1", "../meta.json") is None and pv.file("j1", "out-sheet.png.webp") is None


def test_previews_off(tmp_path, job):
    pv = Previews(tmp_path / "previews", enabled=False)
    pv.update("j1", job, "qwen-image-edit", {"prompt": "x"})
    assert not (tmp_path / "previews").exists() and pv.get("j1") is None


def test_prune_drops_oldest_jobs(tmp_path, job, monkeypatch):
    pv = Previews(tmp_path / "previews", enabled=True)
    for i in range(3):
        pv.update(f"j{i}", job, "qwen-image-edit", {"prompt": "x"})
        meta = tmp_path / "previews" / f"j{i}" / "meta.json"
        os.utime(meta, (time.time() - 100 + i, time.time() - 100 + i))
    one = sum(f.stat().st_size for f in (tmp_path / "previews" / "j0").iterdir())
    monkeypatch.setattr(previews_mod, "MAX_BYTES", 2 * one)
    pv.prune()
    assert sorted(d.name for d in (tmp_path / "previews").iterdir()) == ["j1", "j2"]


class ImageWorker(FakeWorker):
    def run(self, job_dir, params):
        (job_dir / "out" / "image_1.png").write_bytes(png((256, 256)))
        return ["image_1.png"]


@pytest.fixture
def api(settings):
    settings.dashboard_details = True
    queue = make_queue(settings)
    queue._worker_factory = ImageWorker
    with TestClient(create_app(settings, queue)) as client:
        yield client


def test_previews_outlast_the_job(api):
    job_id = submit(api, {"prompt": "fox", "images": ["ref.png"]}, [("ref.png", png())], "qwen-image-edit").json()["id"]
    wait_for(lambda: api.get(f"/jobs/{job_id}", headers=AUTH).json()["state"] == "done")
    assert api.delete(f"/jobs/{job_id}", headers=AUTH).status_code == 204
    assert api.get(f"/dashboard/jobs/{job_id}").status_code == 401
    data = api.get(f"/dashboard/jobs/{job_id}", headers=AUTH).json()
    assert data["params"]["prompt"] == "fox" and data["state"] is None  # job deleted, previews kept
    assert [f["name"] for f in data["files"]["in"]] == ["ref.png"]
    out = data["files"]["out"][0]
    r = api.get(f"/dashboard/jobs/{job_id}/{out['file']}", headers=AUTH)
    assert r.status_code == 200 and r.headers["content-type"] == "image/webp"
    assert api.get(f"/dashboard/jobs/{job_id}/meta.json", headers=AUTH).status_code == 404
    assert api.get("/dashboard/jobs/nothing", headers=AUTH).status_code == 404


def test_no_previews_without_details(settings):
    queue = make_queue(settings)
    with TestClient(create_app(settings, queue)) as client:
        job_id = submit(client, {"prompt": "fox"}).json()["id"]
        wait_for(lambda: client.get(f"/jobs/{job_id}", headers=AUTH).json()["state"] == "done")
        assert client.get(f"/dashboard/jobs/{job_id}", headers=AUTH).status_code == 404
    assert not (settings.jobs_dir / "previews").exists()


def test_log_progress(tmp_path):
    log = tmp_path / "log.txt"
    assert log_progress(log) is None
    log.write_text("Loading pipeline components...: 100%|██████████| 6/6 [00:00<00:00,  8.95it/s]\n"
                   "[worker] reloaded in 11s\n\n"
                   "  0%|          | 0/13 [00:00<?, ?it/s]\n"
                   " 23%|██▎       | 3/13 [00:29<01:36,  9.68s/it]\n")
    p = log_progress(log)
    assert p["bar"] == {"desc": None, "n": 3, "total": 13, "elapsed_s": 29, "eta_s": 96, "s_per_it": 9.68}
    assert p["line"] == "[worker] reloaded in 11s"
    log.write_text("Loading pipeline components...:  83%|████████▎ | 5/6 [00:00<00:00, 12.5it/s]\n")
    bar = log_progress(log)["bar"]
    assert bar["desc"] == "Loading pipeline components..." and bar["s_per_it"] == pytest.approx(0.08)
    assert log_progress(log)["line"] is None


def test_running_job_progress_on_dashboard(settings):
    settings.dashboard_details = True
    queue = make_queue(settings, job_seconds=5)
    with TestClient(create_app(settings, queue)) as client:
        job_id = submit(client, {"prompt": "fox"}).json()["id"]
        wait_for(lambda: queue.status()["running"] == job_id)
        with open(queue.path(job_id) / "log.txt", "a") as f:
            f.write(" 50%|█████     | 2/4 [00:10<00:10,  5.00s/it]\n")
        row = next(t for t in client.get("/dashboard/data").json()["tools"] if t["tool"] == "qwen-image")
        assert row["running"]["progress"]["bar"]["n"] == 2
        client.delete(f"/jobs/{job_id}", headers=AUTH)


