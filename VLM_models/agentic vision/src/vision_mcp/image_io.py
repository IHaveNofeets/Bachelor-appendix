"""Safe raster image decoding and encoding helpers."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import VisionConfig
from .errors import VisionError

SUPPORTED_MIME_TYPES = {
    "image/png": "PNG",
    "image/jpeg": "JPEG",
    "image/webp": "WEBP",
    "image/tiff": "TIFF",
}


def decode_image(
    data: bytes,
    *,
    config: VisionConfig,
) -> tuple[np.ndarray, str, list[dict[str, str]]]:
    if len(data) > config.max_input_bytes:
        raise VisionError(
            "LIMIT_EXCEEDED",
            "image input exceeds the configured byte limit",
            details={"max_input_bytes": config.max_input_bytes},
        )
    try:
        warnings: list[dict[str, str]] = []
        with Image.open(io.BytesIO(data)) as opened:
            source_format = (opened.format or "PNG").upper()
            orientation = opened.getexif().get(274, 1)
            image = ImageOps.exif_transpose(opened)
            if orientation != 1:
                warnings.append(
                    {
                        "code": "EXIF_ORIENTATION_APPLIED",
                        "message": "EXIF orientation was applied before decoding.",
                    }
                )
            image.load()
            if image.mode in {"I;16", "I;16L", "I;16B"}:
                raw = np.asarray(image, dtype=np.uint16)
                array = np.rint(raw.astype(np.float32) / 257.0).astype(np.uint8)
                warnings.append(
                    {
                        "code": "BIT_DEPTH_REDUCED",
                        "message": "16-bit image values were scaled to the 8-bit artifact range.",
                    }
                )
            elif image.mode in {"I", "F"}:
                raw = np.asarray(image, dtype=np.float32)
                finite = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
                minimum = float(finite.min()) if finite.size else 0.0
                maximum = float(finite.max()) if finite.size else 0.0
                if maximum > minimum:
                    array = np.rint((finite - minimum) * 255.0 / (maximum - minimum)).astype(np.uint8)
                else:
                    array = np.zeros_like(finite, dtype=np.uint8)
                warnings.append(
                    {
                        "code": "DYNAMIC_RANGE_NORMALIZED",
                        "message": "Integer or floating-point image values were min-max normalized to 8-bit.",
                    }
                )
            elif image.mode == "P" and "transparency" in image.info:
                array = np.asarray(image.convert("RGBA")).copy()
            elif image.mode in {"1", "L"}:
                array = np.asarray(image.convert("L")).copy()
            elif "A" in image.getbands():
                array = np.asarray(image.convert("RGBA")).copy()
            else:
                array = np.asarray(image.convert("RGB")).copy()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise VisionError("INVALID_IMAGE", "the image could not be decoded") from exc

    if array.shape[0] * array.shape[1] > config.max_pixels:
        raise VisionError(
            "LIMIT_EXCEEDED",
            "image exceeds the configured pixel limit",
            details={"max_pixels": config.max_pixels},
        )
    mime_type = next(
        (mime for mime, fmt in SUPPORTED_MIME_TYPES.items() if fmt == source_format),
        "image/png",
    )
    return array, mime_type, warnings


def read_image_path(
    path: Path,
    *,
    config: VisionConfig,
) -> tuple[np.ndarray, str, list[dict[str, str]]]:
    resolved = path.expanduser().resolve()
    if config.allowed_input_roots and not any(
        resolved.is_relative_to(root) for root in config.allowed_input_roots
    ):
        raise VisionError(
            "PERMISSION_DENIED",
            "image path is outside the configured input roots",
        )
    try:
        data = resolved.read_bytes()
    except OSError as exc:
        raise VisionError("INVALID_IMAGE", "image path could not be read") from exc
    return decode_image(data, config=config)


def encode_image(array: np.ndarray, *, format_name: str = "png", quality: int = 90) -> bytes:
    image = Image.fromarray(_encoding_array(array))
    if format_name == "jpeg" and image.mode not in {"L", "RGB"}:
        if image.mode == "RGBA":
            background = Image.new("RGB", image.size, (255, 255, 255))
            background.paste(image, mask=image.getchannel("A"))
            image = background
        else:
            image = image.convert("RGB")
    output = io.BytesIO()
    save_kwargs: dict[str, Any] = {}
    if format_name in {"jpeg", "webp"}:
        save_kwargs["quality"] = quality
    image.save(output, format=SUPPORTED_MIME_TYPES.get(f"image/{format_name}", format_name.upper()), **save_kwargs)
    return output.getvalue()


def _encoding_array(array: np.ndarray) -> np.ndarray:
    if array.dtype == np.bool_:
        return array.astype(np.uint8) * 255
    if np.issubdtype(array.dtype, np.floating):
        finite = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0)
        if finite.size and float(finite.max()) <= 1.0:
            finite = finite * 255.0
        return np.clip(finite, 0, 255).astype(np.uint8)
    if array.dtype == np.uint16:
        return np.rint(array.astype(np.float32) * (255.0 / np.iinfo(np.uint16).max)).astype(np.uint8)
    if array.dtype != np.uint8:
        return np.clip(array, 0, 255).astype(np.uint8)
    return array


def color_space_for(array: np.ndarray) -> str:
    if array.ndim == 2 or array.shape[2] == 1:
        return "gray"
    return "srgb"


def channel_count(array: np.ndarray) -> int:
    return 1 if array.ndim == 2 else int(array.shape[2])