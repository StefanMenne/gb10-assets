"""HTTP API (FastAPI). Everything except /health and the dashboard requires
``Authorization: Bearer $GB10_ASSETS_TOKEN`` (unless GB10_ASSETS_TOKEN=none, then any request is accepted).

    GET    /health                     API version, queue state (no auth, used for the client version check)
    GET    /dashboard                  monitoring page for the browser (no auth)
    GET    /create                     page to generate and edit images in the browser (no auth; its jobs need it)
    GET    /video                      page to generate videos in the browser (no auth; its jobs need it)
    GET    /audio                      page to generate speech from text or a text file (no auth; its jobs need it)
    GET    /dashboard/data?since=T     its data: system metrics after time T, tools, event log, shutdown (no auth)
    GET    /dashboard/jobs/{id}        previews of a job's images and its full parameters (DASHBOARD_DETAILS=1)
    GET    /dashboard/jobs/{id}/{file} one preview (WebP, at most 640 px)
    POST   /unload                     stop the idle worker and free its memory (409 while a job runs)
    POST   /shutdown                   shut the host down (409 without the host helper, see power.py)
    PUT    /shutdown/idle              JSON {"enabled": bool, "minutes": int}: shut down after that time without jobs
    GET    /power-on                   PowerOn: how a client switches the host on when it is off (404: not set up)
    GET    /tools                      tool names and their parameter JSON schemas
    POST   /jobs                       multipart: field "request" = SubmitJob JSON, files "files" = inputs
    GET    /voices                     saved voices for qwen-tts (Voice: name, transcript, language, description)
    POST   /voices                     multipart: field "voice" = Voice JSON, file "audio", field "replace" = true|false
    GET    /voices/{name}/audio        the recording of a saved voice
    DELETE /voices/{name}              delete a saved voice
    GET    /jobs                       all jobs
    GET    /jobs/{id}                  JobInfo
    GET    /jobs/{id}/files/{name}     one result file
    GET    /jobs/{id}/log              worker log (text)
    DELETE /jobs/{id}                  cancel and delete the job with all files
"""
from __future__ import annotations

import secrets
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import ValidationError

from .. import __version__
from ..shared.schemas import (REQUESTS, BlenderScript, Health, JobInfo, JobState, PowerOn, Speak, SubmitJob, Voice,
                              check_file_name)
from .config import Settings
from .monitor import Monitor
from .power import IdleShutdown, Power
from .queue import JobQueue
from .runners import TOOLS, install_problem
from .voices import VoiceStore

MAX_UPLOAD_BYTES = 512 * 1024**2
DASHBOARD_HTML = Path(__file__).with_name("dashboard.html")
CREATE_HTML = Path(__file__).with_name("create.html")
VIDEO_HTML = Path(__file__).with_name("video.html")
AUDIO_HTML = Path(__file__).with_name("audio.html")


def create_app(settings: Settings, queue: JobQueue | None = None) -> FastAPI:
    queue = queue or JobQueue(settings)
    monitor = Monitor(settings, queue)
    power = Power(settings, queue)
    voices = VoiceStore(settings.jobs_dir / "voices")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        queue.start()
        monitor.start()
        power.start()
        yield
        power.stop()
        monitor.stop()
        queue.shutdown()

    app = FastAPI(title="gb10-assets", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def no_keep_alive(request: Request, call_next):
        # a new connection per request: uvicorn closes an idle kept-alive one after 5 s, and a client that reuses
        # it at that moment fails without reaching the server (seen as "Failed to fetch" in Chromium, 1 of 24
        # POSTs after ~5 s idle); POSTs cannot be repeated safely. On a LAN a new connection costs well under 1 ms.
        response = await call_next(request)
        response.headers["Connection"] = "close"
        return response
    app.state.queue = queue
    app.state.power = power

    def auth(request: Request) -> None:
        if settings.token is None:
            return
        header = request.headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        if scheme.lower() != "bearer" or not secrets.compare_digest(token.encode(), settings.token.encode()):
            raise HTTPException(401, "invalid or missing bearer token", headers={"WWW-Authenticate": "Bearer"})

    def job_or_404(job_id: str) -> JobInfo:
        info = queue.get(job_id)
        if info is None:
            raise HTTPException(404, f"job {job_id} not found")
        return info

    @app.get("/health")
    def health() -> Health:
        return Health(version=__version__, **queue.status())

    @app.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
    def dashboard() -> str:
        return DASHBOARD_HTML.read_text()

    @app.get("/create", response_class=HTMLResponse, include_in_schema=False)
    def create_page() -> str:
        return CREATE_HTML.read_text()

    @app.get("/video", response_class=HTMLResponse, include_in_schema=False)
    def video_page() -> str:
        return VIDEO_HTML.read_text()

    @app.get("/audio", response_class=HTMLResponse, include_in_schema=False)
    def audio_page() -> str:
        return AUDIO_HTML.read_text()

    @app.get("/dashboard/data")
    def dashboard_data(since: float = 0.0) -> dict:
        data = monitor.dashboard(since)
        data["server"]["auth"] = settings.token is not None
        data["power"] = power.state()
        return data

    def previews_on() -> None:
        if not settings.dashboard_details:
            raise HTTPException(404, "previews are off: DASHBOARD_DETAILS=0")

    @app.get("/dashboard/jobs/{job_id}", dependencies=[Depends(auth)])
    def dashboard_job(job_id: str) -> dict:
        previews_on()
        info = queue.get(job_id)
        if info and info.state == JobState.running:  # outputs so far
            queue.previews.update(job_id, queue.path(job_id), info.tool)
        meta = queue.previews.get(job_id)
        if meta is None:
            raise HTTPException(404, f"no previews of job {job_id}")
        return {**meta, "state": info.state.value if info else None}

    @app.get("/dashboard/jobs/{job_id}/{name}", dependencies=[Depends(auth)])
    def dashboard_preview(job_id: str, name: str) -> FileResponse:
        previews_on()
        path = queue.previews.file(job_id, name)
        if path is None or not path.exists():
            raise HTTPException(404, f"no preview {name} of job {job_id}")
        return FileResponse(path, media_type="image/webp", headers={"Cache-Control": "private, max-age=86400"})

    @app.post("/shutdown", dependencies=[Depends(auth)], status_code=202)
    def shutdown() -> dict:
        if not power.installed():
            raise HTTPException(409, "the shutdown helper is not installed on the host: "
                                     "scripts/docker.sh install-shutdown")
        power.request("dashboard")
        return power.state()

    @app.put("/shutdown/idle", dependencies=[Depends(auth)])
    def shutdown_idle(idle: IdleShutdown) -> dict:
        power.set_idle(idle)
        return power.state()

    @app.get("/power-on", dependencies=[Depends(auth)])
    def power_on() -> PowerOn:
        if settings.power_on is None:
            raise HTTPException(404, "switching the host on is not set up: scripts/docker.sh power-on")
        return PowerOn.parse(settings.power_on)

    @app.post("/unload", dependencies=[Depends(auth)])
    def unload() -> dict:
        try:
            return {"unloaded": queue.unload()}
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from None

    @app.get("/tools", dependencies=[Depends(auth)])
    def tools() -> dict:
        return {name: model.model_json_schema() for name, model in REQUESTS.items() if name in TOOLS}

    @app.post("/jobs", dependencies=[Depends(auth)], status_code=201)
    def submit(request: str = Form(...), files: list[UploadFile] = File(default=[])) -> JobInfo:
        try:
            sub = SubmitJob.model_validate_json(request)
            if sub.tool not in REQUESTS or sub.tool not in TOOLS:
                raise HTTPException(422, f"unknown tool {sub.tool!r}, available: {sorted(TOOLS)}")
            if problem := install_problem(settings, sub.tool):
                raise HTTPException(409, problem)
            params = REQUESTS[sub.tool].model_validate(sub.params)
            names = [check_file_name(f.filename or "") for f in files]
        except ValidationError as e:
            raise HTTPException(422, e.errors(include_url=False, include_context=False)) from None
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        if isinstance(params, BlenderScript) and params.code is not None and not settings.blender_code:
            raise HTTPException(403, "own Blender code is disabled on this server (BLENDER_CODE=0), "
                                     "only the bundled scripts run")
        missing = set(params.input_files()) - set(names)
        if missing:
            raise HTTPException(422, f"input files referenced but not uploaded: {sorted(missing)}")
        values = params.model_dump(mode="json")
        voice_audio = None
        if isinstance(params, Speak) and params.voice is not None:
            # a saved voice: its recording and transcript become the clone reference
            voice, voice_audio = voices.get(params.voice), voices.audio_path(params.voice)
            if voice is None or voice_audio is None or not voice_audio.is_file():
                raise HTTPException(422, f"no saved voice {params.voice!r}, see GET /voices")
            values.update(reference_audio=voice.audio, reference_text=voice.text)
            if params.language == "auto":
                values["language"] = voice.language
        job = queue.create(sub.tool, values)
        try:
            if voice_audio is not None:
                shutil.copyfile(voice_audio, job.path / "in" / values["reference_audio"])
            for f, name in zip(files, names):
                with open(job.path / "in" / name, "wb") as out:
                    copied = 0
                    while chunk := f.file.read(1024**2):
                        copied += len(chunk)
                        if copied > MAX_UPLOAD_BYTES:
                            raise HTTPException(413, f"{name} exceeds {MAX_UPLOAD_BYTES // 1024**2} MB")
                        out.write(chunk)
        except BaseException:
            shutil.rmtree(job.path, ignore_errors=True)
            raise
        return queue.enqueue(job)

    @app.get("/voices", dependencies=[Depends(auth)])
    def list_voices() -> list[Voice]:
        return voices.list()

    @app.post("/voices", dependencies=[Depends(auth)], status_code=201)
    def save_voice(voice: str = Form(...), audio: UploadFile = File(...), replace: bool = Form(False)) -> Voice:
        try:
            return voices.save(Voice.model_validate_json(voice), audio.file, audio.filename or "", replace)
        except ValidationError as e:
            raise HTTPException(422, e.errors(include_url=False, include_context=False)) from None
        except FileExistsError as e:
            raise HTTPException(409, f"{e}; save with replace=true to overwrite it") from None
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    @app.get("/voices/{name}/audio", dependencies=[Depends(auth)])
    def voice_audio(name: str) -> FileResponse:
        path = voices.audio_path(name)
        if path is None or not path.is_file():
            raise HTTPException(404, f"no saved voice {name!r}")
        return FileResponse(path, filename=f"{name}{path.suffix}")

    @app.delete("/voices/{name}", dependencies=[Depends(auth)], status_code=204)
    def delete_voice(name: str) -> None:
        if not voices.delete(name):
            raise HTTPException(404, f"no saved voice {name!r}")

    @app.get("/jobs", dependencies=[Depends(auth)])
    def list_jobs() -> list[JobInfo]:
        return queue.list()

    @app.get("/jobs/{job_id}", dependencies=[Depends(auth)])
    def get_job(job_id: str) -> JobInfo:
        return job_or_404(job_id)

    @app.get("/jobs/{job_id}/files/{name}", dependencies=[Depends(auth)])
    def get_file(job_id: str, name: str) -> FileResponse:
        info = job_or_404(job_id)
        if name not in info.outputs:
            raise HTTPException(404, f"{name} is not a result of job {job_id}")
        return FileResponse(queue.path(job_id) / "out" / name, filename=name)

    @app.get("/jobs/{job_id}/log", dependencies=[Depends(auth)], response_class=PlainTextResponse)
    def get_log(job_id: str) -> str:
        job_or_404(job_id)
        log = queue.path(job_id) / "log.txt"
        return log.read_text(errors="replace") if log.exists() else ""

    @app.delete("/jobs/{job_id}", dependencies=[Depends(auth)], status_code=204)
    def delete_job(job_id: str) -> None:
        if not queue.delete(job_id):
            raise HTTPException(404, f"job {job_id} not found")

    return app


def serve(host: str = "0.0.0.0", port: int = 8750) -> None:
    import sys

    import uvicorn

    settings = Settings.from_env()
    if settings.token is None:
        print("WARNING: GB10_ASSETS_TOKEN=none, authentication is disabled: everyone who can reach "
              f"port {port} can submit, read and delete jobs"
              + (", and run own code in Blender (BLENDER_CODE=0 turns that off)" if settings.blender_code else ""),
              file=sys.stderr)
    uvicorn.run(create_app(settings), host=host, port=port)
