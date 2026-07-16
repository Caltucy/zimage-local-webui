from copy import deepcopy
from hashlib import sha256

import pytest
from pydantic import ValidationError

from app.pose import JOINT_NAMES, PoseDocument, render_pose


def pose_payload():
    joints = {name: {"x": 0.5, "y": 0.5} for name in JOINT_NAMES}
    joints.update(
        {
            "nose": {"x": 0.50, "y": 0.15},
            "neck": {"x": 0.50, "y": 0.24},
            "right_shoulder": {"x": 0.42, "y": 0.27},
            "right_elbow": {"x": 0.36, "y": 0.40},
            "right_wrist": {"x": 0.32, "y": 0.53},
            "left_shoulder": {"x": 0.58, "y": 0.27},
            "left_elbow": {"x": 0.64, "y": 0.40},
            "left_wrist": {"x": 0.68, "y": 0.53},
            "right_hip": {"x": 0.45, "y": 0.52},
            "right_knee": {"x": 0.43, "y": 0.70},
            "right_ankle": {"x": 0.42, "y": 0.89},
            "left_hip": {"x": 0.55, "y": 0.52},
            "left_knee": {"x": 0.57, "y": 0.70},
            "left_ankle": {"x": 0.58, "y": 0.89},
            "right_eye": {"x": 0.48, "y": 0.14},
            "left_eye": {"x": 0.52, "y": 0.14},
            "right_ear": {"x": 0.46, "y": 0.15},
            "left_ear": {"x": 0.54, "y": 0.15},
        }
    )
    return {"version": 1, "skeleton": "coco18", "joints": joints}


def test_pose_document_requires_exact_coco18_joint_set():
    missing = pose_payload()
    del missing["joints"]["nose"]
    with pytest.raises(ValidationError, match="missing"):
        PoseDocument.model_validate(missing)

    extra = pose_payload()
    extra["joints"]["tail"] = {"x": 0.5, "y": 0.5}
    with pytest.raises(ValidationError, match="unknown"):
        PoseDocument.model_validate(extra)


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan"), float("inf")])
def test_pose_document_rejects_invalid_coordinates(value):
    payload = deepcopy(pose_payload())
    payload["joints"]["nose"]["x"] = value
    with pytest.raises(ValidationError):
        PoseDocument.model_validate(payload)


def test_render_pose_is_deterministic_rgb_at_requested_size():
    pose = PoseDocument.model_validate(pose_payload())
    first = render_pose(pose, 512, 768)

    assert first.mode == "RGB"
    assert first.size == (512, 768)
    assert sha256(first.tobytes()).hexdigest() == (
        "a8e7c078833391379ed1a91ffd1bb0e4"
        "722f5393fac7dcf70c042b747b4945fd"
    )
    assert first.getpixel((0, 0)) == (0, 0, 0)
    nose = (round(0.5 * 511), round(0.15 * 767))
    assert first.getpixel(nose) == (255, 0, 0)
    assert first.getbbox() is not None
