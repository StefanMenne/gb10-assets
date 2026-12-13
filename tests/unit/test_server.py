import json
from functools import partial

import pytest
from conftest import TOKEN, FakeWorker, wait_for
from fastapi.testclient import TestClient

from gb10_assets import __version__
from gb10_assets.server import runners
from gb10_assets.server.app import create_app
from gb10_assets.server.config import Settings
from gb10_assets.server.queue import JobQueue
from gb10_assets.shared.schemas import API_VERSION, JobState

AUTH = {"Authorization": f"Bearer {TOKEN}"}


def make_queue(settings, mem=200.0, **worker_kw):
    return JobQueue(settings, worker_factory=partial(FakeWorker, **worker_kw), mem_gb=lambda: mem)


@pytest.fixture
def api(settings):
    queue = make_queue(settings)
    with TestClient(create_app(settings, queue)) as client:
        yield client


def submit(api, params, files=(), tool="qwen-image"):
    body = {"request": (None, json.dumps({"tool": tool, "params": params}))}
    return api.post("/jobs", headers=AUTH, files=list(body.items()) + [("files", f) for f in files])


def test_studio_pages_without_auth(api):
    for page, title in (("/create", "image studio"), ("/video", "video studio"), ("/audio", "audio studio")):
        r = api.get(page)
        assert r.status_code == 200 and f"<title>gb10-assets {title}</title>" in r.text


def test_health_without_auth(api):
    h = api.get("/health").json()
    assert h["api_version"] == API_VERSION and h["status"] == "ok"


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN}])
def test_auth_required(api, headers):
    assert api.get("/jobs", headers=headers).status_code == 401


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer anything"}])
def test_auth_disabled(settings, headers):
    settings.token = None
    with TestClient(create_app(settings, make_queue(settings))) as client:
        assert client.get("/jobs", headers=headers).status_code == 200


@pytest.mark.parametrize("value", ["none", "NONE"])
def test_token_none_disables_auth(monkeypatch, value):
    monkeypatch.setenv("GB10_ASSETS_TOKEN", value)
    assert Settings.from_env().token is None


@pytest.mark.parametrize("value", ["", "short"])
def test_token_too_short(monkeypatch, value):
    monkeypatch.setenv("GB10_ASSETS_TOKEN", value)
    with pytest.raises(SystemExit, match="none"):
        Settings.from_env()


def test_job_roundtrip(api):
    r = submit(api, {"prompt": "fox", "images": ["ref.png"]}, [("ref.png", b"img")], "qwen-image-edit")
    assert r.status_code == 201, r.text
    job_id = r.json()["id"]
    wait_for(lambda: api.get(f"/jobs/{job_id}", headers=AUTH).json()["state"] == "done")
    info = api.get(f"/jobs/{job_id}", headers=AUTH).json()
    assert info["outputs"] == ["image_1.png"]
    assert info["version"] == __version__
    assert api.get(f"/jobs/{job_id}/files/image_1.png", headers=AUTH).content == b"png:fox"
    assert api.get(f"/jobs/{job_id}/files/log.txt", headers=AUTH).status_code == 404  # only listed outputs
    assert api.delete(f"/jobs/{job_id}", headers=AUTH).status_code == 204
    assert api.get(f"/jobs/{job_id}", headers=AUTH).status_code == 404


def test_tools_lists_schemas(api):
    tools = api.get("/tools", headers=AUTH).json()
    assert "prompt" in tools["qwen-image"]["properties"]


@pytest.mark.parametrize("params,files,tool,needle", [
    ({"prompt": "x"}, [], "nope", "unknown tool"),
    ({"prompt": "x", "width": 1001}, [], "qwen-image", "multiple of 16"),
    ({"prompt": "x", "images": ["a.png"]}, [], "qwen-image-edit", "not uploaded"),
    ({"prompt": "x", "images": ["../evil.png"]}, [("../evil.png", b"x")], "qwen-image-edit", "invalid file name"),
])
def test_rejects_bad_requests(api, params, files, tool, needle):
    r = submit(api, params, files, tool)
    assert r.status_code == 422 and needle in r.text


def test_rejects_tool_not_installed(api, monkeypatch):
    monkeypatch.setattr("gb10_assets.server.app.install_problem", runners.install_problem)
    r = submit(api, {"prompt": "x"})
    assert r.status_code == 409 and "scripts/docker.sh install qwen-image" in r.text


@pytest.mark.parametrize("allowed", [True, False])
def test_blender_code_can_be_disabled(settings, allowed):
    settings.blender_code = allowed
    with TestClient(create_app(settings, make_queue(settings))) as client:
        code = submit(client, {"code": "print(1)"}, tool="blender")
        script = submit(client, {"script": "rig_hop", "args": ["a.glb", "b.glb"]}, tool="blender")
    assert code.status_code == (201 if allowed else 403) and script.status_code == 201
    assert allowed or "BLENDER_CODE=0" in code.text


@pytest.mark.parametrize("value, allowed", [(None, True), ("1", True), ("0", False), ("false", False)])
def test_blender_code_setting(monkeypatch, value, allowed):
    monkeypatch.setenv("GB10_ASSETS_TOKEN", TOKEN)
    if value is None:
        monkeypatch.delenv("BLENDER_CODE", raising=False)
    else:
        monkeypatch.setenv("BLENDER_CODE", value)
    assert Settings.from_env().blender_code is allowed


def test_failed_job_reports_error(api):
    job_id = submit(api, {"prompt": "fail"}).json()["id"]
    wait_for(lambda: api.get(f"/jobs/{job_id}", headers=AUTH).json()["state"] == "failed")
    assert "bad prompt" in api.get(f"/jobs/{job_id}", headers=AUTH).json()["error"]


# ---------------------------------------------------------------- queue behaviour


@pytest.fixture
def two_tools(monkeypatch):
    monkeypatch.setitem(runners.TOOLS, "other", runners.ToolSpec("other", min_free_gb=1))


def enqueue(q, tool="qwen-image", prompt="p"):
    return q.enqueue(q.create(tool, {"prompt": prompt})).id


def run_queue(q, ids):
    q.start()
    try:
        wait_for(lambda: all(q.get(i).state.finished for i in ids))
    finally:
        q.shutdown()
    return [q.get(i) for i in ids]


def test_sticky_worker_reused_for_same_tool(settings, two_tools):
    q = make_queue(settings)
    ids = [enqueue(q), enqueue(q), enqueue(q, "other"), enqueue(q)]
    assert [i.state for i in run_queue(q, ids)] == [JobState.done] * 4
    assert FakeWorker.started == ["qwen-image", "other", "qwen-image"]


def test_idle_worker_kept_for_later_job(settings):
    settings.worker_idle_s = 60
    q = make_queue(settings)
    q.start()
    try:
        first = enqueue(q)
        wait_for(lambda: q.get(first).state.finished)
        assert q.status()["worker"] == "qwen-image"
        second = enqueue(q)
        wait_for(lambda: q.get(second).state.finished)
    finally:
        q.shutdown()
    assert FakeWorker.started == ["qwen-image"]


def test_job_error_keeps_worker(settings):
    q = make_queue(settings)
    ids = [enqueue(q), enqueue(q, prompt="fail"), enqueue(q)]
    assert [i.state for i in run_queue(q, ids)] == [JobState.done, JobState.failed, JobState.done]
    assert FakeWorker.started == ["qwen-image"]


def test_worker_released_when_queue_empty(settings):
    q = make_queue(settings)
    run_queue(q, [enqueue(q)])
    assert q.status()["worker"] is None


def test_not_enough_memory_fails_without_killing(settings):
    q = make_queue(settings, mem=10.0)
    [info] = run_queue(q, [enqueue(q)])
    assert info.state == JobState.failed and "only 10 GB" in info.error
    assert FakeWorker.started == []


def test_load_failure(settings):
    q = make_queue(settings, fail_load=True)
    [info] = run_queue(q, [enqueue(q)])
    assert info.state == JobState.failed and "boom" in info.error


def test_cancel_queued_and_running(settings):
    q = make_queue(settings, job_seconds=30)
    running, queued = enqueue(q), enqueue(q)
    q.start()
    try:
        wait_for(lambda: q.get(running).state == JobState.running)
        assert q.get(queued).queue_position == 1   # the running job is ahead of it
        assert q.cancel(queued).state == JobState.cancelled
        q.cancel(running)
        wait_for(lambda: q.get(running).state == JobState.cancelled)
    finally:
        q.shutdown()


def test_restore_after_restart(settings):
    q = make_queue(settings)
    done = enqueue(q)
    run_queue(q, [done])
    lost = enqueue(q)  # queued, never run
    q2 = make_queue(settings)
    assert q2.get(done).state == JobState.done and q2.get(done).outputs == ["image_1.png"]
    assert q2.get(lost).state == JobState.failed and "restarted" in q2.get(lost).error


def test_unload_idle_worker(settings):
    settings.worker_idle_s = 3600
    queue = make_queue(settings)
    with TestClient(create_app(settings, queue)) as client:
        assert client.post("/unload").status_code == 401
        assert client.post("/unload", headers=AUTH).json() == {"unloaded": None}
        job_id = submit(client, {"prompt": "fox"}).json()["id"]
        wait_for(lambda: client.get(f"/jobs/{job_id}", headers=AUTH).json()["state"] == "done")
        worker = queue._worker
        assert worker is not None and worker.alive()  # kept for WORKER_IDLE_S
        assert client.post("/unload", headers=AUTH).json() == {"unloaded": "qwen-image"}
        assert worker.stopped and queue.status()["worker"] is None
        assert queue.events.recent()[-1] | {"time": None} == {
            "time": None, "kind": "unload", "tool": "qwen-image", "reason": "requested on the dashboard"}


def test_unload_refused_while_a_job_runs(settings):
    queue = make_queue(settings, job_seconds=10)
    with TestClient(create_app(settings, queue)) as client:
        job_id = submit(client, {"prompt": "fox"}).json()["id"]
        wait_for(lambda: client.get(f"/jobs/{job_id}", headers=AUTH).json()["state"] == "running"
                 and queue._worker is not None)
        r = client.post("/unload", headers=AUTH)
        assert r.status_code == 409 and "qwen-image job is running" in r.text
        assert queue._worker.alive()
        queue.cancel(job_id)


def test_connections_are_not_kept_alive(api):
    assert api.get("/health").headers["connection"] == "close"
    assert api.get("/jobs", headers=AUTH).headers["connection"] == "close"


def save_voice(api, name, text="Hallo zusammen.", replace=False, filename="voice.wav", language="de"):
    voice = json.dumps({"name": name, "text": text, "language": language, "description": "warm"})
    return api.post("/voices", headers=AUTH, data={"voice": voice, "replace": str(replace).lower()},
                    files={"audio": (filename, b"RIFF-fake")})


def test_saved_voices(api, settings):
    assert api.get("/voices").status_code == 401
    assert save_voice(api, "Erzählerin").status_code == 201
    assert save_voice(api, "erzählerin").status_code == 409  # names are case-insensitive
    assert save_voice(api, "Erzählerin", text="Neu.", replace=True, filename="x.MP3").status_code == 201
    voices = api.get("/voices", headers=AUTH).json()
    assert [(v["name"], v["text"], v["audio"]) for v in voices] == [("Erzählerin", "Neu.", "voice.mp3")]
    assert sorted(p.name for p in (settings.jobs_dir / "voices").iterdir()) == ["Erzählerin"]
    r = api.get("/voices/Erzählerin/audio", headers=AUTH)
    assert r.status_code == 200 and r.content == b"RIFF-fake"
    for bad in ("../x", "", " a", "a/b", "x" * 41):
        assert save_voice(api, bad).status_code == 422
    assert save_voice(api, "Doc", filename="notes.txt").status_code == 422
    assert api.delete("/voices/Erzählerin", headers=AUTH).status_code == 204
    assert api.delete("/voices/Erzählerin", headers=AUTH).status_code == 404
    assert api.get("/voices", headers=AUTH).json() == []


def test_speak_with_saved_voice(api, settings):
    assert submit(api, {"texts": ["x"], "voice": "Nobody"}, tool="qwen-tts").status_code == 422
    save_voice(api, "Narrator", text="Guten Tag.")
    r = submit(api, {"texts": ["Ein langer Text."], "voice": "Narrator"}, tool="qwen-tts")
    assert r.status_code == 201
    job_dir = settings.jobs_dir / r.json()["id"]
    params = json.loads((job_dir / "job.json").read_text())["params"]
    assert (params["reference_audio"], params["reference_text"], params["language"]) == ("voice.wav", "Guten Tag.", "de")
    assert (job_dir / "in" / "voice.wav").read_bytes() == b"RIFF-fake"
    # an explicit language wins; a voice together with a recording is rejected
    r = submit(api, {"texts": ["Hello."], "voice": "Narrator", "language": "en"}, tool="qwen-tts")
    assert json.loads((settings.jobs_dir / r.json()["id"] / "job.json").read_text())["params"]["language"] == "en"
    assert submit(api, {"texts": ["x"], "voice": "Narrator", "reference_audio": "a.wav"}, tool="qwen-tts",
                  files=[("a.wav", b"x")]).status_code == 422
    assert wait_for(lambda: api.get(f"/jobs/{r.json()['id']}", headers=AUTH).json()["state"] == "done")
