from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


CONTROL_MODEL_FILES = (
    "z_image_control_refiner.ncnn.bin",
    "z_image_control_refiner.ncnn.param",
    "z_image_control_unified.ncnn.bin",
    "z_image_control_unified.ncnn.param",
)


@dataclass(frozen=True)
class Settings:
    root: Path
    data_dir: Path
    static_dir: Path
    ncnn_dir: Path
    executable_path: Path
    model_dir: Path
    control_model_dir: Path
    database_path: Path
    password_config_path: Path
    max_upload_bytes: int = 25 * 1024 * 1024
    session_hours: int = 12

    @classmethod
    def default(cls) -> "Settings":
        root = Path(__file__).resolve().parents[1]
        ncnn_dir = (
            root.parent
            / "zimage-ncnn-vulkan"
            / "zimage-ncnn-vulkan-20260626-windows"
        )
        data_dir = root / "data"
        return cls(
            root=root,
            data_dir=data_dir,
            static_dir=root / "static",
            ncnn_dir=ncnn_dir,
            executable_path=ncnn_dir / "zimage-ncnn-vulkan.exe",
            model_dir=ncnn_dir / "z-image-turbo",
            control_model_dir=ncnn_dir / "z-image-control",
            database_path=data_dir / "zimage.db",
            password_config_path=data_dir / "config.json",
        )

    @classmethod
    def for_test(cls, root: Path, *, static_dir: Path) -> "Settings":
        root = Path(root)
        data_dir = root / "data"
        ncnn_dir = root / "ncnn"
        return cls(
            root=root,
            data_dir=data_dir,
            static_dir=Path(static_dir),
            ncnn_dir=ncnn_dir,
            executable_path=ncnn_dir / "zimage.exe",
            model_dir=ncnn_dir / "z-image-turbo",
            control_model_dir=ncnn_dir / "z-image-control",
            database_path=data_dir / "zimage.db",
            password_config_path=data_dir / "config.json",
        )

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def missing_control_model_files(self) -> list[str]:
        return [
            name
            for name in CONTROL_MODEL_FILES
            if not (self.control_model_dir / name).is_file()
        ]

    @property
    def controlnet_ready(self) -> bool:
        return not self.missing_control_model_files

    def initialize_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    def validate_runtime(self) -> None:
        missing = []
        if not self.executable_path.is_file():
            missing.append(str(self.executable_path))
        if not self.model_dir.is_dir():
            missing.append(str(self.model_dir))
        if missing:
            raise RuntimeError("Missing ncnn runtime files:\n" + "\n".join(missing))

