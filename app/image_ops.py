from __future__ import annotations

import math
from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageChops, ImageFilter, ImageOps, UnidentifiedImageError


MAX_DIMENSION = 8192


class ImageValidationError(ValueError):
    pass


@dataclass
class PreparedInpaint:
    original: Image.Image
    user_mask: Image.Image
    generation_mask: Image.Image
    composite_mask: Image.Image
    crop_box: tuple[int, int, int, int]
    resized_size: tuple[int, int]
    model_image: Image.Image
    model_mask: Image.Image


def decode_image(data: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(data)) as source:
            source.load()
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ImageValidationError("Upload is not a valid image") from error
    if image.width > MAX_DIMENSION or image.height > MAX_DIMENSION:
        raise ImageValidationError(f"Image dimensions cannot exceed {MAX_DIMENSION}x{MAX_DIMENSION}")
    return image


def decode_mask(data: bytes, expected_size: tuple[int, int]) -> Image.Image:
    try:
        with Image.open(BytesIO(data)) as source:
            source.load()
            mask = source.convert("L")
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ImageValidationError("Mask is not a valid image") from error
    if mask.size != expected_size:
        raise ImageValidationError("Mask dimensions must match the input image")
    mask = mask.point(lambda value: 255 if value >= 128 else 0)
    if mask.getbbox() is None:
        raise ImageValidationError("Mask is empty")
    return mask


def _expand_mask(mask: Image.Image, radius: int) -> Image.Image:
    if radius <= 0:
        return mask.copy()
    return mask.filter(ImageFilter.MaxFilter(radius * 2 + 1))


def _inner_feather(mask: Image.Image, radius: int) -> Image.Image:
    if radius <= 0:
        return mask.copy()
    blurred = mask.filter(ImageFilter.GaussianBlur(radius))
    return ImageChops.multiply(mask, blurred)


def _pad_edge(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    width, height = size
    if image.size == size:
        return image.copy()
    padded = Image.new(image.mode, size)
    padded.paste(image, (0, 0))
    if width > image.width:
        right = image.crop((image.width - 1, 0, image.width, image.height)).resize(
            (width - image.width, image.height), Image.Resampling.NEAREST
        )
        padded.paste(right, (image.width, 0))
    if height > image.height:
        bottom = padded.crop((0, image.height - 1, width, image.height)).resize(
            (width, height - image.height), Image.Resampling.NEAREST
        )
        padded.paste(bottom, (0, image.height))
    return padded


def prepare_inpaint(
    original: Image.Image,
    mask: Image.Image,
    *,
    expand_px: int,
    feather_px: int,
    padding_pct: int,
    max_side: int,
) -> PreparedInpaint:
    if mask.size != original.size or mask.getbbox() is None:
        raise ImageValidationError("Mask is empty or has invalid dimensions")
    generation_mask = _expand_mask(mask, expand_px)
    composite_mask = _inner_feather(mask, feather_px)
    left, top, right, bottom = generation_mask.getbbox()
    width, height = right - left, bottom - top
    pad_x = round(width * padding_pct / 100)
    pad_y = round(height * padding_pct / 100)
    crop_box = (
        max(0, left - pad_x),
        max(0, top - pad_y),
        min(original.width, right + pad_x),
        min(original.height, bottom + pad_y),
    )
    crop_image = original.crop(crop_box)
    crop_mask = generation_mask.crop(crop_box)
    scale = min(1.0, max_side / max(crop_image.size))
    resized_size = (
        max(1, round(crop_image.width * scale)),
        max(1, round(crop_image.height * scale)),
    )
    resized_image = crop_image.resize(resized_size, Image.Resampling.LANCZOS)
    resized_mask = crop_mask.resize(resized_size, Image.Resampling.NEAREST)
    padded_size = (
        math.ceil(resized_size[0] / 16) * 16,
        math.ceil(resized_size[1] / 16) * 16,
    )
    return PreparedInpaint(
        original=original.copy(),
        user_mask=mask.copy(),
        generation_mask=generation_mask,
        composite_mask=composite_mask,
        crop_box=crop_box,
        resized_size=resized_size,
        model_image=_pad_edge(resized_image, padded_size),
        model_mask=_pad_edge(resized_mask, padded_size),
    )


def finalize_inpaint(prepared: PreparedInpaint, generated: Image.Image) -> tuple[Image.Image, Image.Image]:
    if generated.size != prepared.model_image.size:
        raise ImageValidationError("Generated image dimensions do not match the prepared crop")
    generated = generated.convert("RGB").crop((0, 0, *prepared.resized_size))
    crop_width = prepared.crop_box[2] - prepared.crop_box[0]
    crop_height = prepared.crop_box[3] - prepared.crop_box[1]
    generated_crop = generated.resize((crop_width, crop_height), Image.Resampling.LANCZOS)
    raw = prepared.original.copy()
    raw.paste(generated_crop, prepared.crop_box[:2])
    final = Image.composite(raw, prepared.original, prepared.composite_mask)
    return raw, final

