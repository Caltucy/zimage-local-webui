from __future__ import annotations

import math
from typing import Literal

from PIL import Image, ImageDraw
from pydantic import BaseModel, Field, field_validator, model_validator


JOINT_NAMES = (
    "nose",
    "neck",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "right_hip",
    "right_knee",
    "right_ankle",
    "left_hip",
    "left_knee",
    "left_ankle",
    "right_eye",
    "left_eye",
    "right_ear",
    "left_ear",
)

LIMBS = (
    ("neck", "right_shoulder"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("neck", "left_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("neck", "right_hip"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("neck", "left_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("neck", "nose"),
    ("nose", "right_eye"),
    ("right_eye", "right_ear"),
    ("nose", "left_eye"),
    ("left_eye", "left_ear"),
)

OPENPOSE_COLORS = (
    (255, 0, 0),
    (255, 85, 0),
    (255, 170, 0),
    (255, 255, 0),
    (170, 255, 0),
    (85, 255, 0),
    (0, 255, 0),
    (0, 255, 85),
    (0, 255, 170),
    (0, 255, 255),
    (0, 170, 255),
    (0, 85, 255),
    (0, 0, 255),
    (85, 0, 255),
    (170, 0, 255),
    (255, 0, 255),
    (255, 0, 170),
    (255, 0, 85),
)


class PosePoint(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)

    @field_validator("x", "y")
    @classmethod
    def finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("coordinate must be finite")
        return value


class PoseDocument(BaseModel):
    version: Literal[1]
    skeleton: Literal["coco18"]
    joints: dict[str, PosePoint]

    @model_validator(mode="after")
    def exact_joint_set(self):
        names = set(self.joints)
        expected = set(JOINT_NAMES)
        missing = sorted(expected - names)
        unknown = sorted(names - expected)
        if missing or unknown:
            raise ValueError(f"invalid joints: missing={missing}, unknown={unknown}")
        return self


def render_pose(pose: PoseDocument, width: int, height: int) -> Image.Image:
    image = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(image)
    scale = min(width, height) / 512
    line_width = max(2, round(4 * scale))
    radius = max(3, round(4 * scale))
    pixels = {
        name: (
            round(point.x * (width - 1)),
            round(point.y * (height - 1)),
        )
        for name, point in pose.joints.items()
    }

    for index, (start, end) in enumerate(LIMBS):
        draw.line(
            (pixels[start], pixels[end]),
            fill=OPENPOSE_COLORS[index % len(OPENPOSE_COLORS)],
            width=line_width,
        )
    for index, name in enumerate(JOINT_NAMES):
        x, y = pixels[name]
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=OPENPOSE_COLORS[index],
        )
    return image
