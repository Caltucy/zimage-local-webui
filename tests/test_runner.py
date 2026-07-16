import asyncio

import pytest

from app.runner import (
    JobCancelled,
    JobExecutionError,
    JobRunner,
    NcnnExecutor,
    build_ncnn_command,
    parse_progress_line,
)
from app.storage import Database


def wait_for_status(database, job_id, status, timeout=2):
    async def wait():
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            if database.get_job(job_id)["status"] == status:
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"Job {job_id} did not reach {status}")

    return wait()


def test_progress_parser_understands_denoise_and_vae():
    assert parse_progress_line("step 2/9 done") == ("denoise", 2, 9)
    assert parse_progress_line("vae done") == ("vae", 0, 0)
    assert parse_progress_line("loading weights") is None


def test_vae_progress_preserves_the_observed_custom_step_total(workspace_tmp_path):
    database = Database(workspace_tmp_path / "jobs.db")
    database.initialize()
    database.create_job("text", {"prompt": "custom"}, "job-1")
    database.update_job("job-1", status="running", progress_current=4, progress_total=4)
    runner = JobRunner(database, ControlledExecutor())

    runner._on_line("job-1", "vae done")

    job = database.get_job("job-1")
    assert job["phase"] == "vae"
    assert (job["progress_current"], job["progress_total"]) == (4, 4)


def test_command_builder_uses_only_validated_job_parameters(workspace_tmp_path):
    job = {
        "kind": "text",
        "params": {
            "prompt": "quiet garden",
            "negative_prompt": "blurry",
            "width": 512,
            "height": 512,
            "steps": 9,
            "seed": 42,
            "gpu_id": 0,
        },
    }

    command = build_ncnn_command(workspace_tmp_path / "zimage.exe", workspace_tmp_path, job)

    assert command[0].endswith("zimage.exe")
    assert command[command.index("-p") + 1] == "quiet garden"
    assert command[command.index("-s") + 1] == "512,512"
    assert command[command.index("-o") + 1].endswith("final.png")
    assert "shell" not in " ".join(command).lower()


def test_command_builder_uses_outpaint_expansion_in_left_top_right_bottom_order(workspace_tmp_path):
    job = {
        "kind": "outpaint",
        "params": {
            "prompt": "extend garden",
            "negative_prompt": "blurry",
            "left": 64,
            "top": 32,
            "right": 128,
            "bottom": 16,
            "steps": None,
            "seed": 42,
            "gpu_id": 0,
        },
    }

    command = build_ncnn_command(workspace_tmp_path / "zimage.exe", workspace_tmp_path, job)

    assert command[command.index("-i") + 1].endswith("input.png")
    assert command[command.index("-x") + 1] == "64,32,128,16"
    assert command[command.index("-o") + 1].endswith("final.png")
    assert "-k" not in command


def test_command_builder_adds_pose_control_image_strength_and_size(workspace_tmp_path):
    job = {
        "kind": "pose",
        "params": {
            "prompt": "dancer",
            "negative_prompt": "",
            "width": 512,
            "height": 768,
            "control_strength": 0.75,
            "steps": 9,
            "seed": 42,
            "gpu_id": 0,
        },
    }

    command = build_ncnn_command(
        workspace_tmp_path / "zimage.exe",
        workspace_tmp_path,
        job,
    )

    assert command[command.index("-c") + 1].endswith("control.png")
    assert command[command.index("-w") + 1] == "0.75"
    assert command[command.index("-s") + 1] == "512,768"
    assert command[command.index("-o") + 1].endswith("final.png")


def test_executor_resolves_only_job_directories_below_data_root(workspace_tmp_path):
    executor = NcnnExecutor(
        workspace_tmp_path / "zimage.exe",
        workspace_tmp_path / "ncnn",
        workspace_tmp_path / "data",
    )

    assert executor.resolve_job_directory({"directory": "jobs/job-1"}) == (
        workspace_tmp_path / "data" / "jobs" / "job-1"
    ).resolve()
    with pytest.raises(RuntimeError, match="outside data directory"):
        executor.resolve_job_directory({"directory": "../escape"})


def test_executor_streams_progress_through_injected_sync_process(workspace_tmp_path):
    class FakeProcess:
        def __init__(self):
            self.stdout = iter(["step 1/2 done\n", "step 2/2 done\n", "vae done\n"])
            self.returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

        def terminate(self):
            self.returncode = -1

        def kill(self):
            self.returncode = -9

    created = []

    def process_factory(*args, **kwargs):
        created.append((args, kwargs))
        return FakeProcess()

    data_dir = workspace_tmp_path / "data"
    (data_dir / "jobs" / "job-1").mkdir(parents=True)
    executor = NcnnExecutor(
        workspace_tmp_path / "zimage.exe",
        workspace_tmp_path / "ncnn",
        data_dir,
        process_factory=process_factory,
    )
    job = {
        "id": "job-1",
        "kind": "text",
        "directory": "jobs/job-1",
        "params": {"prompt": "test", "width": 512, "height": 512, "seed": 1, "gpu_id": 0, "steps": None},
    }
    lines = []

    asyncio.run(executor.execute(job, lines.append, asyncio.Event()))

    assert len(created) == 1
    assert lines == ["step 1/2 done", "step 2/2 done", "vae done"]


class ControlledExecutor:
    def __init__(self):
        self.gates = {}
        self.order = []
        self.active = 0
        self.max_active = 0

    async def execute(self, job, on_line, cancel_event):
        self.order.append(job["id"])
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        gate = self.gates.setdefault(job["id"], asyncio.Event())
        try:
            while not gate.is_set():
                if cancel_event.is_set():
                    raise JobCancelled()
                await asyncio.sleep(0.01)
        finally:
            self.active -= 1


def test_runner_is_fifo_and_never_executes_two_jobs_at_once(workspace_tmp_path):
    async def scenario():
        database = Database(workspace_tmp_path / "jobs.db")
        database.initialize()
        database.create_job("text", {"prompt": "first"}, "job-1")
        database.create_job("text", {"prompt": "second"}, "job-2")
        executor = ControlledExecutor()
        runner = JobRunner(database, executor)
        await runner.start()
        try:
            await wait_for_status(database, "job-1", "running")
            assert database.get_job("job-2")["status"] == "queued"
            executor.gates["job-1"].set()
            await wait_for_status(database, "job-2", "running")
            executor.gates["job-2"].set()
            await wait_for_status(database, "job-2", "succeeded")
            assert executor.order == ["job-1", "job-2"]
            assert executor.max_active == 1
            assert database.get_job("job-2")["exit_code"] == 0
        finally:
            await runner.stop()

    asyncio.run(scenario())


def test_runner_cancels_queued_and_running_jobs(workspace_tmp_path):
    async def scenario():
        database = Database(workspace_tmp_path / "jobs.db")
        database.initialize()
        database.create_job("text", {"prompt": "first"}, "job-1")
        database.create_job("text", {"prompt": "second"}, "job-2")
        runner = JobRunner(database, ControlledExecutor())
        await runner.start()
        try:
            await wait_for_status(database, "job-1", "running")
            await runner.cancel("job-2")
            assert database.get_job("job-2")["status"] == "cancelled"
            await runner.cancel("job-1")
            await wait_for_status(database, "job-1", "cancelled")
        finally:
            await runner.stop()

    asyncio.run(scenario())


def test_runner_persists_nonzero_process_exit_code(workspace_tmp_path):
    class FailingExecutor:
        async def execute(self, job, on_line, cancel_event):
            raise JobExecutionError(7)

    async def scenario():
        database = Database(workspace_tmp_path / "jobs.db")
        database.initialize()
        database.create_job("text", {"prompt": "fail"}, "job-1")
        runner = JobRunner(database, FailingExecutor())
        await runner.start()
        try:
            await wait_for_status(database, "job-1", "failed")
            job = database.get_job("job-1")
            assert job["exit_code"] == 7
            assert "code 7" in job["error"]
        finally:
            await runner.stop()

    asyncio.run(scenario())
