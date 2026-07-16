from __future__ import annotations

import asyncio
import os
import queue
import re
import subprocess
import threading
from pathlib import Path
from typing import Callable

from PIL import Image

from .image_ops import decode_mask, finalize_inpaint, prepare_inpaint
from .storage import Database


ProgressCallback = Callable[[str], None]
STEP_PATTERN = re.compile(r"step\s+(\d+)/(\d+)\s+done", re.IGNORECASE)


class JobCancelled(Exception):
    pass


class JobExecutionError(RuntimeError):
    def __init__(self, exit_code: int):
        self.exit_code = exit_code
        super().__init__(f"ncnn exited with code {exit_code}")


def parse_progress_line(line: str) -> tuple[str, int, int] | None:
    match = STEP_PATTERN.search(line)
    if match:
        return "denoise", int(match.group(1)), int(match.group(2))
    if "vae done" in line.lower():
        return "vae", 0, 0
    return None


def build_ncnn_command(executable: Path, job_dir: Path, job: dict) -> list[str]:
    params = job["params"]
    output = job_dir / ("model-output.png" if job["kind"] == "inpaint" else "final.png")
    command = [str(executable), "-p", params["prompt"], "-o", str(output)]
    if params.get("negative_prompt"):
        command.extend(["-n", params["negative_prompt"]])
    if job["kind"] == "text":
        command.extend(["-s", f"{params['width']},{params['height']}"])
    elif job["kind"] == "inpaint":
        command.extend(["-i", str(job_dir / "model-input.png"), "-k", str(job_dir / "model-mask.png")])
    elif job["kind"] == "outpaint":
        command.extend(["-i", str(job_dir / "input.png")])
        command.extend(
            ["-x", f"{params['left']},{params['top']},{params['right']},{params['bottom']}"]
        )
    elif job["kind"] == "pose":
        command.extend(
            [
                "-c",
                str(job_dir / "control.png"),
                "-w",
                str(params["control_strength"]),
                "-s",
                f"{params['width']},{params['height']}",
            ]
        )
    else:
        raise ValueError(f"Unsupported job kind: {job['kind']}")
    if params.get("steps") is not None:
        command.extend(["-l", str(params["steps"])])
    command.extend(["-r", str(params["seed"]), "-g", str(params.get("gpu_id", 0))])
    return command


class NcnnExecutor:
    def __init__(
        self,
        executable: Path,
        working_directory: Path,
        data_directory: Path,
        *,
        process_factory=subprocess.Popen,
    ):
        self.executable = Path(executable)
        self.working_directory = Path(working_directory)
        self.data_directory = Path(data_directory).resolve()
        self.process_factory = process_factory

    def resolve_job_directory(self, job: dict) -> Path:
        directory = (self.data_directory / job["directory"]).resolve()
        if self.data_directory not in directory.parents:
            raise RuntimeError("Job directory is outside data directory")
        return directory

    async def execute(self, job: dict, on_line: ProgressCallback, cancel_event: asyncio.Event) -> None:
        job_dir = self.resolve_job_directory(job)
        command = build_ncnn_command(self.executable, job_dir, job)
        await asyncio.to_thread(self._execute_sync, command, on_line, cancel_event)

        if job["kind"] == "inpaint":
            self._finalize_inpaint(job, job_dir)

    def _execute_sync(
        self,
        command: list[str],
        on_line: ProgressCallback,
        cancel_event: asyncio.Event,
    ) -> None:
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        process = self.process_factory(
            command,
            cwd=self.working_directory,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
        )
        output: queue.Queue = queue.Queue()
        finished = object()

        def read_output() -> None:
            try:
                for line in process.stdout:
                    output.put(line)
            finally:
                output.put(finished)

        reader = threading.Thread(target=read_output, name="ncnn-output", daemon=True)
        reader.start()
        try:
            while True:
                if cancel_event.is_set():
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    raise JobCancelled()
                try:
                    item = output.get(timeout=0.2)
                except queue.Empty:
                    if process.poll() is not None and not reader.is_alive():
                        break
                    continue
                if item is finished:
                    break
                on_line(item.rstrip())
            exit_code = process.wait()
            if exit_code != 0:
                raise JobExecutionError(exit_code)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()

    @staticmethod
    def _finalize_inpaint(job: dict, job_dir: Path) -> None:
        params = job["params"]
        with Image.open(job_dir / "input.png") as source:
            original = source.convert("RGB")
        mask = decode_mask((job_dir / "mask.png").read_bytes(), original.size)
        prepared = prepare_inpaint(
            original,
            mask,
            expand_px=params["expand_px"],
            feather_px=params["feather_px"],
            padding_pct=params["padding_pct"],
            max_side=params["max_side"],
        )
        with Image.open(job_dir / "model-output.png") as source:
            generated = source.convert("RGB")
        raw, final = finalize_inpaint(prepared, generated)
        raw.save(job_dir / "raw.png")
        final.save(job_dir / "final.png")


class JobRunner:
    def __init__(self, database: Database, executor):
        self.database = database
        self.executor = executor
        self._wake = asyncio.Event()
        self._stopping = False
        self._worker_task: asyncio.Task | None = None
        self._active_job_id: str | None = None
        self._active_cancel: asyncio.Event | None = None

    async def start(self) -> None:
        self.database.interrupt_running_jobs()
        self._stopping = False
        self._worker_task = asyncio.create_task(self._worker())
        self._wake.set()

    async def stop(self) -> None:
        self._stopping = True
        if self._active_cancel is not None:
            self._active_cancel.set()
        self._wake.set()
        if self._worker_task is not None:
            await self._worker_task
            self._worker_task = None

    async def wake(self) -> None:
        self._wake.set()

    async def cancel(self, job_id: str) -> None:
        job = self.database.get_job(job_id)
        if job is None:
            return
        if job["status"] == "queued":
            self.database.update_job(job_id, status="cancelled", phase="cancelled")
        elif job["status"] == "running" and self._active_job_id == job_id:
            self._active_cancel.set()

    def _on_line(self, job_id: str, line: str) -> None:
        progress = parse_progress_line(line)
        if progress is None:
            return
        phase, current, total = progress
        if phase == "vae" and total == 0:
            job = self.database.get_job(job_id)
            total = job["progress_total"] or job["params"].get("steps") or 9
            current = total
        self.database.update_job(
            job_id,
            phase=phase,
            progress_current=current,
            progress_total=total,
        )

    async def _worker(self) -> None:
        while True:
            jobs = self.database.queued_jobs()
            if not jobs:
                if self._stopping:
                    return
                self._wake.clear()
                await self._wake.wait()
                continue
            job = jobs[0]
            if self._stopping:
                return
            self._active_job_id = job["id"]
            self._active_cancel = asyncio.Event()
            job = self.database.update_job(job["id"], status="running", phase="loading")
            try:
                await self.executor.execute(
                    job,
                    lambda line: self._on_line(job["id"], line),
                    self._active_cancel,
                )
            except JobCancelled:
                self.database.update_job(job["id"], status="cancelled", phase="cancelled")
            except JobExecutionError as error:
                self.database.update_job(
                    job["id"],
                    status="failed",
                    phase="failed",
                    error=str(error),
                    exit_code=error.exit_code,
                )
            except Exception as error:
                self.database.update_job(job["id"], status="failed", phase="failed", error=str(error))
            else:
                self.database.update_job(
                    job["id"],
                    status="succeeded",
                    phase="complete",
                    exit_code=0,
                )
            finally:
                self._active_job_id = None
                self._active_cancel = None
