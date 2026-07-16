from app.config import CONTROL_MODEL_FILES, Settings


def test_controlnet_ready_requires_all_four_model_files(workspace_tmp_path):
    static_dir = workspace_tmp_path / "static"
    static_dir.mkdir()
    settings = Settings.for_test(workspace_tmp_path, static_dir=static_dir)

    assert settings.controlnet_ready is False
    assert set(settings.missing_control_model_files) == set(CONTROL_MODEL_FILES)

    settings.control_model_dir.mkdir(parents=True)
    for name in CONTROL_MODEL_FILES:
        (settings.control_model_dir / name).write_bytes(b"model")

    assert settings.controlnet_ready is True
    assert settings.missing_control_model_files == []


def test_controlnet_files_are_not_required_for_base_runtime_validation(workspace_tmp_path):
    static_dir = workspace_tmp_path / "static"
    static_dir.mkdir()
    settings = Settings.for_test(workspace_tmp_path, static_dir=static_dir)
    settings.executable_path.parent.mkdir(parents=True)
    settings.executable_path.write_bytes(b"exe")
    settings.model_dir.mkdir(parents=True)

    settings.validate_runtime()
