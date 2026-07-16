from io import BytesIO

import pytest
from PIL import Image

from app.image_ops import ImageValidationError, decode_image, decode_mask, finalize_inpaint, prepare_inpaint


def png_bytes(image):
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_decode_rejects_invalid_and_oversized_images():
    with pytest.raises(ImageValidationError, match="valid image"):
        decode_image(b"not an image")

    oversized = Image.new("RGB", (8193, 2), "white")
    with pytest.raises(ImageValidationError, match="8192"):
        decode_image(png_bytes(oversized))


def test_decode_mask_requires_matching_non_empty_mask():
    empty = Image.new("L", (64, 64), 0)
    with pytest.raises(ImageValidationError, match="empty"):
        decode_mask(png_bytes(empty), (64, 64))

    painted = empty.copy()
    painted.putpixel((20, 20), 255)
    with pytest.raises(ImageValidationError, match="dimensions"):
        decode_mask(png_bytes(painted), (32, 32))


def test_prepare_inpaint_crops_resizes_and_pads_to_multiple_of_16():
    original = Image.new("RGB", (2000, 1200), "navy")
    mask = Image.new("L", original.size, 0)
    for y in range(300, 700):
        for x in range(800, 1300):
            mask.putpixel((x, y), 255)

    prepared = prepare_inpaint(
        original,
        mask,
        expand_px=12,
        feather_px=8,
        padding_pct=25,
        max_side=512,
    )

    assert prepared.model_image.size == prepared.model_mask.size
    assert prepared.model_image.width % 16 == 0
    assert prepared.model_image.height % 16 == 0
    assert max(prepared.resized_size) <= 512
    assert prepared.crop_box[0] < 800
    assert prepared.crop_box[2] > 1300


def test_finalize_preserves_every_pixel_outside_the_user_mask():
    original = Image.new("RGB", (96, 96), (10, 20, 30))
    mask = Image.new("L", original.size, 0)
    for y in range(32, 64):
        for x in range(32, 64):
            mask.putpixel((x, y), 255)
    prepared = prepare_inpaint(original, mask, expand_px=8, feather_px=4, padding_pct=25, max_side=512)
    generated = Image.new("RGB", prepared.model_image.size, (220, 50, 40))

    raw, final = finalize_inpaint(prepared, generated)

    assert raw.size == original.size
    assert final.size == original.size
    for y in range(original.height):
        for x in range(original.width):
            if mask.getpixel((x, y)) == 0:
                assert final.getpixel((x, y)) == original.getpixel((x, y))
