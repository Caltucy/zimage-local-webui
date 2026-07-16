from __future__ import annotations


MIN_DIMENSION = 256
MAX_DIMENSION = 2048
MAX_PIXELS = 1_048_576


class DimensionValidationError(ValueError):
    pass


def validate_output_size(width: int, height: int) -> tuple[int, int]:
    if not MIN_DIMENSION <= width <= MAX_DIMENSION or not MIN_DIMENSION <= height <= MAX_DIMENSION:
        raise DimensionValidationError("Width and height must be between 256 and 2048")
    if width * height > MAX_PIXELS:
        raise DimensionValidationError("Width x height cannot exceed 1,048,576 pixels")
    return width, height


def validate_generation_size(width: int, height: int) -> tuple[int, int]:
    validate_output_size(width, height)
    if width % 16 or height % 16:
        raise DimensionValidationError("Width and height must be divisible by 16")
    return width, height


def outpaint_size(
    input_size: tuple[int, int],
    left: int,
    top: int,
    right: int,
    bottom: int,
) -> tuple[int, int]:
    return input_size[0] + left + right, input_size[1] + top + bottom

