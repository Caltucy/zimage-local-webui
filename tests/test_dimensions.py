import pytest

from app.dimensions import (
    DimensionValidationError,
    outpaint_size,
    validate_generation_size,
    validate_output_size,
)


def test_generation_size_accepts_width_height_order_and_area_limit():
    assert validate_generation_size(2048, 512) == (2048, 512)


def test_generation_size_rejects_non_multiple_of_sixteen():
    with pytest.raises(DimensionValidationError, match="divisible by 16"):
        validate_generation_size(513, 512)


def test_generation_size_rejects_dimensions_outside_limits():
    with pytest.raises(DimensionValidationError, match="between 256 and 2048"):
        validate_generation_size(240, 512)


def test_generation_size_rejects_excess_pixel_area():
    with pytest.raises(DimensionValidationError, match="1,048,576"):
        validate_generation_size(2048, 1024)


def test_outpaint_size_uses_left_top_right_bottom_order():
    assert outpaint_size((512, 384), 64, 32, 128, 16) == (704, 432)


def test_outpaint_output_does_not_require_a_multiple_of_sixteen():
    assert validate_output_size(701, 499) == (701, 499)

