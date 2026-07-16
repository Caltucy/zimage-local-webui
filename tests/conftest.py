import shutil
import uuid
from pathlib import Path

import pytest


@pytest.fixture
def workspace_tmp_path():
    root = Path(__file__).resolve().parents[1] / "test-runtime"
    path = root / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=False)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)

