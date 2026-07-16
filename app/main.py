from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from .auth import LoginRateLimiter, load_password_hash, verify_password
from .config import Settings
from .dimensions import (
    DimensionValidationError,
    outpaint_size,
    validate_generation_size,
    validate_output_size,
)
from .image_ops import ImageValidationError, decode_image, decode_mask, prepare_inpaint
from .pose import PoseDocument, render_pose
from .runner import JobRunner, NcnnExecutor
from .storage import Database


SESSION_COOKIE = "zimage_session"
FINAL_STATUSES = {"succeeded", "failed", "cancelled", "interrupted"}


class LoginRequest(BaseModel):
    password: str = Field(min_length=1, max_length=1024)


class TextJobRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    negative_prompt: str = Field(default="", max_length=2000)
    width: int = 512
    height: int = 512
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    steps: int | None = Field(default=None, ge=1, le=30)
    gpu_id: int = Field(default=0, ge=-1, le=15)

    @model_validator(mode="after")
    def validate_dimensions(self):
        try:
            validate_generation_size(self.width, self.height)
        except DimensionValidationError as error:
            raise ValueError(str(error)) from error
        return self


class PoseJobRequest(BaseModel):
    pose: PoseDocument
    prompt: str = Field(min_length=1, max_length=2000)
    negative_prompt: str = Field(default="", max_length=2000)
    width: int = 512
    height: int = 768
    control_strength: float = Field(default=0.75, ge=0.0, le=1.5)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    steps: int | None = Field(default=None, ge=1, le=30)
    gpu_id: int = Field(default=0, ge=-1, le=15)

    @model_validator(mode="after")
    def validate_dimensions(self):
        try:
            validate_generation_size(self.width, self.height)
        except DimensionValidationError as error:
            raise ValueError(str(error)) from error
        return self


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_app(settings: Settings | None = None, *, runner=None) -> FastAPI:
    settings = settings or Settings.default()
    settings.initialize_directories()
    database = Database(settings.database_path)
    database.initialize()
    if runner is None:
        settings.validate_runtime()
        runner = JobRunner(
            database,
            NcnnExecutor(settings.executable_path, settings.ncnn_dir, settings.data_dir),
        )
    limiter = LoginRateLimiter()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await runner.start()
        try:
            yield
        finally:
            await runner.stop()

    app = FastAPI(title="Z-Image Local", lifespan=lifespan)
    app.state.settings = settings
    app.state.database = database
    app.state.runner = runner

    def require_auth(request: Request) -> str:
        token = request.cookies.get(SESSION_COOKIE)
        now = datetime.now(timezone.utc)
        if not token or not database.session_is_valid(token_hash(token), now):
            raise HTTPException(status_code=401, detail="Authentication required")
        return token

    @app.post("/api/auth/login")
    async def login(payload: LoginRequest, request: Request, response: Response):
        client_ip = request.client.host if request.client else "unknown"
        now = datetime.now(timezone.utc)
        if not limiter.allow(client_ip, now):
            raise HTTPException(status_code=429, detail="Too many login attempts")
        if not verify_password(payload.password, load_password_hash(settings.password_config_path)):
            raise HTTPException(status_code=401, detail="Invalid password")
        limiter.reset(client_ip)
        token = secrets.token_urlsafe(32)
        database.create_session(token_hash(token), now + timedelta(hours=settings.session_hours))
        response.set_cookie(
            SESSION_COOKIE,
            token,
            max_age=settings.session_hours * 3600,
            httponly=True,
            samesite="strict",
            secure=False,
        )
        return {"authenticated": True}

    @app.post("/api/auth/logout")
    async def logout(response: Response, token: str = Depends(require_auth)):
        database.delete_session(token_hash(token))
        response.delete_cookie(SESSION_COOKIE)
        return {"authenticated": False}

    @app.get("/api/auth/session")
    async def session(_: str = Depends(require_auth)):
        return {"authenticated": True}

    @app.get("/api/status")
    async def service_status(_: str = Depends(require_auth)):
        jobs = database.list_jobs()
        running = next((job for job in jobs if job["status"] == "running"), None)
        return {
            "running": running,
            "queued": sum(job["status"] == "queued" for job in jobs),
            "controlnet_ready": settings.controlnet_ready,
        }

    @app.post("/api/jobs/text", status_code=202)
    async def create_text_job(payload: TextJobRequest, _: str = Depends(require_auth)):
        params = payload.model_dump()
        params["prompt"] = params["prompt"].strip()
        if not params["prompt"]:
            raise HTTPException(status_code=422, detail="Prompt cannot be empty")
        params["seed"] = params["seed"] if params["seed"] is not None else secrets.randbelow(2**32)
        job_id = str(uuid.uuid4())
        relative_directory = f"jobs/{job_id}"
        job_dir = settings.data_dir / relative_directory
        job_dir.mkdir(parents=True)
        job = database.create_job("text", params, job_id)
        job = database.update_job(job_id, directory=relative_directory)
        await runner.wake()
        return job

    async def read_upload(upload: UploadFile) -> bytes:
        data = await upload.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Upload exceeds 25MB")
        return data

    @app.post("/api/jobs/inpaint", status_code=202)
    async def create_inpaint_job(
        image: UploadFile = File(...),
        mask: UploadFile = File(...),
        prompt: str = Form(..., min_length=1, max_length=2000),
        negative_prompt: str = Form("", max_length=2000),
        seed: int | None = Form(None, ge=0, le=2**32 - 1),
        steps: int | None = Form(None, ge=1, le=30),
        gpu_id: int = Form(0, ge=-1, le=15),
        expand_px: int = Form(12, ge=0, le=64),
        feather_px: int = Form(8, ge=0, le=64),
        padding_pct: int = Form(25, ge=0, le=100),
        max_side: int = Form(1024),
        _: str = Depends(require_auth),
    ):
        if max_side not in {512, 768, 1024}:
            raise HTTPException(status_code=422, detail="max_side must be 512, 768, or 1024")
        try:
            original = decode_image(await read_upload(image))
            user_mask = decode_mask(await read_upload(mask), original.size)
            prepared = prepare_inpaint(
                original,
                user_mask,
                expand_px=expand_px,
                feather_px=feather_px,
                padding_pct=padding_pct,
                max_side=max_side,
            )
        except ImageValidationError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        prompt = prompt.strip()
        if not prompt:
            raise HTTPException(status_code=422, detail="Prompt cannot be empty")
        params = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "seed": seed if seed is not None else secrets.randbelow(2**32),
            "steps": steps,
            "gpu_id": gpu_id,
            "expand_px": expand_px,
            "feather_px": feather_px,
            "padding_pct": padding_pct,
            "max_side": max_side,
        }
        job_id = str(uuid.uuid4())
        relative_directory = f"jobs/{job_id}"
        job_dir = settings.data_dir / relative_directory
        job_dir.mkdir(parents=True)
        original.save(job_dir / "input.png")
        user_mask.save(job_dir / "mask.png")
        prepared.model_image.save(job_dir / "model-input.png")
        prepared.model_mask.save(job_dir / "model-mask.png")
        job = database.create_job("inpaint", params, job_id)
        job = database.update_job(job_id, directory=relative_directory)
        await runner.wake()
        return job

    @app.post("/api/jobs/outpaint", status_code=202)
    async def create_outpaint_job(
        image: UploadFile = File(...),
        prompt: str = Form(..., min_length=1, max_length=2000),
        negative_prompt: str = Form("", max_length=2000),
        seed: int | None = Form(None, ge=0, le=2**32 - 1),
        steps: int | None = Form(None, ge=1, le=30),
        gpu_id: int = Form(0, ge=-1, le=15),
        left: int = Form(128, ge=0, le=1024),
        top: int = Form(128, ge=0, le=1024),
        right: int = Form(128, ge=0, le=1024),
        bottom: int = Form(128, ge=0, le=1024),
        _: str = Depends(require_auth),
    ):
        prompt = prompt.strip()
        if not prompt:
            raise HTTPException(status_code=422, detail="Prompt cannot be empty")
        if not any((left, top, right, bottom)):
            raise HTTPException(status_code=422, detail="At least one outpaint side must be greater than zero")
        try:
            original = decode_image(await read_upload(image))
            output_width, output_height = outpaint_size(original.size, left, top, right, bottom)
            validate_output_size(output_width, output_height)
        except (ImageValidationError, DimensionValidationError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        params = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "seed": seed if seed is not None else secrets.randbelow(2**32),
            "steps": steps,
            "gpu_id": gpu_id,
            "left": left,
            "top": top,
            "right": right,
            "bottom": bottom,
            "input_width": original.width,
            "input_height": original.height,
            "output_width": output_width,
            "output_height": output_height,
        }
        job_id = str(uuid.uuid4())
        relative_directory = f"jobs/{job_id}"
        job_dir = settings.data_dir / relative_directory
        job_dir.mkdir(parents=True)
        original.save(job_dir / "input.png")
        job = database.create_job("outpaint", params, job_id)
        job = database.update_job(job_id, directory=relative_directory)
        await runner.wake()
        return job

    @app.post("/api/jobs/pose", status_code=202)
    async def create_pose_job(payload: PoseJobRequest, _: str = Depends(require_auth)):
        missing = settings.missing_control_model_files
        if missing:
            raise HTTPException(
                status_code=503,
                detail="Missing ControlNet runtime files: " + ", ".join(missing),
            )
        prompt = payload.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=422, detail="Prompt cannot be empty")
        params = payload.model_dump(exclude={"pose"})
        params["prompt"] = prompt
        params["seed"] = (
            params["seed"] if params["seed"] is not None else secrets.randbelow(2**32)
        )
        job_id = str(uuid.uuid4())
        relative_directory = f"jobs/{job_id}"
        job_dir = settings.data_dir / relative_directory
        try:
            job_dir.mkdir(parents=True)
            (job_dir / "pose.json").write_text(
                payload.pose.model_dump_json(indent=2),
                encoding="utf-8",
            )
            render_pose(payload.pose, payload.width, payload.height).save(
                job_dir / "control.png"
            )
        except Exception as error:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(
                status_code=500,
                detail="Failed to render pose control image",
            ) from error
        job = database.create_job("pose", params, job_id)
        job = database.update_job(job_id, directory=relative_directory)
        await runner.wake()
        return job

    @app.get("/api/jobs")
    async def list_jobs(_: str = Depends(require_auth)):
        return database.list_jobs()

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str, _: str = Depends(require_auth)):
        job = database.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str, _: str = Depends(require_auth)):
        if database.get_job(job_id) is None:
            raise HTTPException(status_code=404, detail="Job not found")

        async def stream():
            previous = None
            while True:
                job = database.get_job(job_id)
                payload = json.dumps(job, ensure_ascii=False)
                if payload != previous:
                    yield f"data: {payload}\n\n"
                    previous = payload
                if job["status"] in FINAL_STATUSES:
                    return
                await asyncio.sleep(0.5)

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str, _: str = Depends(require_auth)):
        if database.get_job(job_id) is None:
            raise HTTPException(status_code=404, detail="Job not found")
        await runner.cancel(job_id)
        return database.get_job(job_id)

    def safe_job_directory(relative: str | None) -> Path | None:
        if not relative:
            return None
        candidate = (settings.data_dir / relative).resolve()
        jobs_root = settings.jobs_dir.resolve()
        if candidate != jobs_root and jobs_root not in candidate.parents:
            raise HTTPException(status_code=500, detail="Invalid stored job path")
        return candidate

    @app.delete("/api/jobs/{job_id}", status_code=204)
    async def delete_job(job_id: str, _: str = Depends(require_auth)):
        job = database.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="Cancel the active job before deleting it")
        directory = safe_job_directory(database.delete_job(job_id))
        if directory and directory.exists():
            shutil.rmtree(directory)
        return Response(status_code=204)

    @app.delete("/api/jobs", status_code=204)
    async def clear_jobs(_: str = Depends(require_auth)):
        if any(job["status"] in {"queued", "running"} for job in database.list_jobs()):
            raise HTTPException(status_code=409, detail="Cancel active jobs before clearing history")
        for relative in database.delete_all_jobs():
            directory = safe_job_directory(relative)
            if directory and directory.exists():
                shutil.rmtree(directory)
        return Response(status_code=204)

    @app.get("/api/jobs/{job_id}/files/{kind}")
    async def get_job_file(
        job_id: str,
        kind: Literal["input", "mask", "raw", "final", "control"],
        _: str = Depends(require_auth),
    ):
        job = database.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        directory = safe_job_directory(job["directory"])
        path = directory / f"{kind}.png"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(path, media_type="image/png", filename=f"{job_id}-{kind}.png")

    @app.get("/api/jobs/{job_id}/pose")
    async def get_job_pose(job_id: str, _: str = Depends(require_auth)):
        job = database.get_job(job_id)
        if job is None or job["kind"] != "pose":
            raise HTTPException(status_code=404, detail="Pose not found")
        directory = safe_job_directory(job["directory"])
        path = directory / "pose.json"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Pose not found")
        return json.loads(path.read_text(encoding="utf-8"))

    app.mount("/static", StaticFiles(directory=settings.static_dir), name="static")

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(settings.static_dir / "index.html")

    return app
