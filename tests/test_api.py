from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.auth import save_password_config
from app.config import Settings
from app.main import create_app


class DummyRunner:
    def __init__(self):
        self.wake_count = 0

    async def start(self):
        return None

    async def stop(self):
        return None

    async def wake(self):
        self.wake_count += 1

    async def cancel(self, job_id):
        return None


def png_bytes(mode="RGB", size=(64, 64), color="white"):
    image = Image.new(mode, size, color)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def make_client(workspace_tmp_path):
    static_dir = workspace_tmp_path / "static"
    static_dir.mkdir()
    (static_dir / "index.html").write_text("<h1>Z-Image</h1>", encoding="utf-8")
    settings = Settings.for_test(workspace_tmp_path, static_dir=static_dir)
    save_password_config(settings.password_config_path, "test-password")
    runner = DummyRunner()
    app = create_app(settings, runner=runner)
    return TestClient(app), settings, runner


def login(client):
    response = client.post("/api/auth/login", json={"password": "test-password"})
    assert response.status_code == 200
    assert response.cookies.get("zimage_session")


def test_authentication_is_required_and_login_sets_session_cookie(workspace_tmp_path):
    client, _, _ = make_client(workspace_tmp_path)
    with client:
        assert client.get("/api/jobs").status_code == 401
        assert client.post("/api/auth/login", json={"password": "wrong"}).status_code == 401
        login(client)
        assert client.get("/api/auth/session").json()["authenticated"] is True
        assert client.get("/api/jobs").status_code == 200
        assert client.post("/api/auth/logout").status_code == 200
        assert client.get("/api/jobs").status_code == 401


def test_submit_text_job_validates_parameters_and_wakes_runner(workspace_tmp_path):
    client, _, runner = make_client(workspace_tmp_path)
    with client:
        login(client)
        invalid = client.post("/api/jobs/text", json={"prompt": "", "width": 640, "height": 640})
        assert invalid.status_code == 422

        response = client.post(
            "/api/jobs/text",
            json={"prompt": "quiet garden", "width": 512, "height": 512, "seed": 42},
        )

        assert response.status_code == 202
        assert response.json()["status"] == "queued"
        assert response.json()["params"]["seed"] == 42
        assert runner.wake_count == 1


def test_submit_text_job_accepts_custom_width_then_height_and_rejects_unsafe_sizes(workspace_tmp_path):
    client, _, runner = make_client(workspace_tmp_path)
    with client:
        login(client)
        response = client.post(
            "/api/jobs/text",
            json={"prompt": "wide garden", "width": 2048, "height": 512},
        )
        assert response.status_code == 202
        assert response.json()["params"]["width"] == 2048
        assert response.json()["params"]["height"] == 512

        assert client.post(
            "/api/jobs/text",
            json={"prompt": "bad multiple", "width": 513, "height": 512},
        ).status_code == 422
        assert client.post(
            "/api/jobs/text",
            json={"prompt": "too many pixels", "width": 2048, "height": 1024},
        ).status_code == 422
        assert runner.wake_count == 1


def test_submit_inpaint_rejects_empty_mask_and_saves_valid_inputs(workspace_tmp_path):
    client, settings, runner = make_client(workspace_tmp_path)
    with client:
        login(client)
        image = png_bytes()
        empty_mask = png_bytes(mode="L", color=0)
        response = client.post(
            "/api/jobs/inpaint",
            data={"prompt": "replace cup"},
            files={"image": ("input.png", image, "image/png"), "mask": ("mask.png", empty_mask, "image/png")},
        )
        assert response.status_code == 422

        mask_image = Image.new("L", (64, 64), 0)
        mask_image.putpixel((32, 32), 255)
        output = BytesIO()
        mask_image.save(output, format="PNG")
        response = client.post(
            "/api/jobs/inpaint",
            data={"prompt": "replace cup", "expand_px": "12", "feather_px": "8", "max_side": "512"},
            files={"image": ("input.png", image, "image/png"), "mask": ("mask.png", output.getvalue(), "image/png")},
        )

        assert response.status_code == 202
        job = response.json()
        job_dir = settings.data_dir / job["directory"]
        assert (job_dir / "input.png").exists()
        assert (job_dir / "mask.png").exists()
        assert (job_dir / "model-input.png").exists()
        assert job["params"]["max_side"] == 512
        assert runner.wake_count == 1


def test_submit_outpaint_saves_input_and_records_predicted_size(workspace_tmp_path):
    client, settings, runner = make_client(workspace_tmp_path)
    with client:
        login(client)
        response = client.post(
            "/api/jobs/outpaint",
            data={
                "prompt": "extend the garden",
                "left": "64",
                "top": "32",
                "right": "128",
                "bottom": "16",
                "seed": "42",
            },
            files={"image": ("input.png", png_bytes(size=(512, 384)), "image/png")},
        )

        assert response.status_code == 202
        job = response.json()
        assert job["kind"] == "outpaint"
        assert job["params"]["output_width"] == 704
        assert job["params"]["output_height"] == 432
        with Image.open(settings.data_dir / job["directory"] / "input.png") as saved:
            assert saved.mode == "RGB"
            assert saved.size == (512, 384)
        assert runner.wake_count == 1


def test_submit_outpaint_rejects_zero_expansion_and_unsafe_output(workspace_tmp_path):
    client, _, runner = make_client(workspace_tmp_path)
    with client:
        login(client)
        image = png_bytes(size=(512, 512))
        zero = client.post(
            "/api/jobs/outpaint",
            data={"prompt": "extend", "left": "0", "top": "0", "right": "0", "bottom": "0"},
            files={"image": ("input.png", image, "image/png")},
        )
        assert zero.status_code == 422

        excessive = client.post(
            "/api/jobs/outpaint",
            data={"prompt": "extend", "left": "1024", "top": "1024", "right": "1024", "bottom": "1024"},
            files={"image": ("input.png", image, "image/png")},
        )
        assert excessive.status_code == 422
        assert runner.wake_count == 0


def test_history_delete_removes_database_row_and_job_files(workspace_tmp_path):
    client, settings, _ = make_client(workspace_tmp_path)
    with client:
        login(client)
        response = client.post(
            "/api/jobs/text",
            json={"prompt": "quiet garden", "width": 512, "height": 512},
        )
        job = response.json()
        job_dir = settings.data_dir / job["directory"]
        (job_dir / "final.png").write_bytes(png_bytes())

        assert client.delete(f"/api/jobs/{job['id']}").status_code == 409
        client.app.state.database.update_job(job["id"], status="cancelled", phase="cancelled")
        assert client.delete(f"/api/jobs/{job['id']}").status_code == 204
        assert not job_dir.exists()
        assert client.get(f"/api/jobs/{job['id']}").status_code == 404
