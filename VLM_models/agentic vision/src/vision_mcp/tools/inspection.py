"""Image loading, inspection, quality, and comparison tools."""

from __future__ import annotations

from typing import Any, Literal

import cv2
import numpy as np

from ..artifacts import ImageArtifact
from ..errors import VisionError
from ..image_io import channel_count
from ..runtime import STORE
from ..schemas import Box, ImageInput, Point
from .common import (
    OperationOutput,
    artifact_gray,
    artifact_to_rgb,
    binary_mask,
    channel_names,
    execute,
    input_ids,
    is_hue,
    resolve,
    same_size,
)


def vision_load_image(image: ImageInput) -> dict[str, Any]:
    """Decode and register a raster image, returning an immutable image reference."""

    artifact = resolve(image)
    return execute(
        "vision_load_image",
        input_ids(artifact),
        lambda: OperationOutput(
            images=(artifact,),
            data={"source_hash": artifact.source_hash, "created_at": artifact.created_at},
            warnings=list(artifact.warnings),
        ),
    )


def vision_get_image_info(image: ImageInput) -> dict[str, Any]:
    """Read dimensions, channels, color space, dtype, and source metadata."""

    try:
        artifact = resolve(image)
    except VisionError as error:
        return {"ok": False, "error": error.as_dict()}

    return execute(
        "vision_get_image_info",
        input_ids(artifact),
        lambda: OperationOutput(
            data={
                **artifact.ref().model_dump(exclude_none=True),
                "dtype": str(artifact.array.dtype),
                "min_value": float(np.min(artifact.array)),
                "max_value": float(np.max(artifact.array)),
                "source_hash": artifact.source_hash,
                "created_at": artifact.created_at,
            }
        ),
    )


def vision_validate_image(image: ImageInput) -> dict[str, Any]:
    """Validate dimensions, channels, finite values, and contiguous storage."""

    try:
        artifact = resolve(image)
    except VisionError as error:
        return {"ok": False, "error": error.as_dict()}

    def operation() -> OperationOutput:
        array = artifact.array
        valid_channels = array.ndim == 2 or (
            array.ndim == 3 and array.shape[2] in {1, 3, 4}
        )
        finite = bool(np.isfinite(array).all())
        valid = bool(valid_channels and finite and array.size > 0)
        return OperationOutput(
            data={
                "valid": valid,
                "width": int(array.shape[1]),
                "height": int(array.shape[0]),
                "channels": channel_count(array),
                "finite": finite,
                "contiguous": bool(array.flags.c_contiguous),
                "writeable": bool(array.flags.writeable),
            }
        )

    return execute("vision_validate_image", input_ids(artifact), operation)


def vision_measure_quality(
    image: ImageInput,
    metrics: list[Literal["blur", "noise", "exposure", "contrast", "saturation", "clipping"]] | None = None,
) -> dict[str, Any]:
    """Measure blur, noise, exposure, contrast, saturation, and clipping."""

    try:
        artifact = resolve(image)
    except VisionError as error:
        return {"ok": False, "error": error.as_dict()}

    requested = metrics or ["blur", "noise", "exposure", "contrast", "saturation", "clipping"]

    def operation() -> OperationOutput:
        gray = artifact_gray(artifact).astype(np.float32)
        values: dict[str, float] = {}
        if "blur" in requested:
            values["blur"] = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        if "noise" in requested:
            smooth = cv2.GaussianBlur(gray, (3, 3), 0)
            values["noise"] = float(np.std(gray - smooth))
        if "exposure" in requested:
            values["exposure"] = float(np.mean(gray) / 255.0)
        if "contrast" in requested:
            values["contrast"] = float(np.std(gray) / 255.0)
        if "saturation" in requested:
            rgb = artifact_to_rgb(artifact)
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            values["saturation"] = float(np.mean(hsv[:, :, 1]) / 255.0)
        if "clipping" in requested:
            values["clipping_low"] = float(np.mean(gray <= 0))
            values["clipping_high"] = float(np.mean(gray >= 255))
        return OperationOutput(data={"metrics": values})

    return execute("vision_measure_quality", input_ids(artifact), operation, gray_inputs=True)


def vision_histogram(
    image: ImageInput,
    bins: int = 256,
    channel: Literal["all", "luminance"] = "all",
    normalized: bool = False,
    mask: ImageInput | None = None,
    region: Box | None = None,
) -> dict[str, Any]:
    """Compute per-channel or luminance histograms, optionally within a mask or box."""

    try:
        artifact = resolve(image)
        mask_artifact = resolve(mask) if mask is not None else None
    except VisionError as error:
        return {"ok": False, "error": error.as_dict()}
    if bins < 2 or bins > 4096:
        return {"ok": False, "error": VisionError("INVALID_ARGUMENT", "bins must be between 2 and 4096").as_dict()}

    def operation() -> OperationOutput:
        array = artifact.array
        selection = np.ones(array.shape[:2], dtype=bool)
        if mask_artifact is not None:
            same_size(artifact, mask_artifact)
            selection &= binary_mask(mask_artifact.array) > 0
        if region is not None:
            box = region if isinstance(region, Box) else Box.model_validate(region)
            inside = np.zeros_like(selection)
            inside[box.y : box.y + box.height, box.x : box.x + box.width] = True
            selection &= inside
        planes: dict[str, tuple[np.ndarray, int]]
        if channel == "luminance":
            planes = {"luminance": (artifact_gray(artifact), 256)}
        elif array.ndim == 2:
            planes = {"gray": (array, 256)}
        else:
            names = channel_names(artifact.color_space, array.shape[2])
            # OpenCV 8-bit hue spans 0-179.
            planes = {name: (array[:, :, index], 180 if is_hue(artifact.color_space, index) else 256) for index, name in enumerate(names)}
        histograms: dict[str, list[int | float]] = {}
        ranges: dict[str, list[int]] = {}
        for name, (plane, upper) in planes.items():
            counts, edges = np.histogram(plane[selection], bins=bins, range=(0, upper))
            values: np.ndarray = counts.astype(np.float64)
            if normalized and values.sum():
                values /= values.sum()
            histograms[name] = [float(value) for value in values] if normalized else [int(value) for value in values]
            ranges[name] = [int(edges[0]), int(edges[-1])]
        return OperationOutput(data={"bins": bins, "histograms": histograms, "ranges": ranges, "normalized": normalized, "color_space": artifact.color_space, "pixel_count": int(np.count_nonzero(selection))})

    inputs = [artifact] + ([mask_artifact] if mask_artifact is not None else [])
    return execute("vision_histogram", input_ids(*inputs), operation)


def vision_sample_pixels(
    image: ImageInput,
    points: list[Point] | None = None,
    region: Box | None = None,
    max_samples: int = 1000,
) -> dict[str, Any]:
    """Read pixels at explicit points or deterministic samples in a region."""

    try:
        artifact = resolve(image)
    except VisionError as error:
        return {"ok": False, "error": error.as_dict()}
    if max_samples < 1 or max_samples > 100_000:
        return {"ok": False, "error": VisionError("INVALID_ARGUMENT", "max_samples is out of range").as_dict()}
    if points is None and region is None:
        return {"ok": False, "error": VisionError("INVALID_ARGUMENT", "points or region is required").as_dict()}
    normalized_points = [
        point if isinstance(point, Point) else Point.model_validate(point)
        for point in (points or [])
    ]
    normalized_region = (
        region if isinstance(region, Box) else Box.model_validate(region)
    ) if region is not None else None

    def operation() -> OperationOutput:
        height, width = artifact.array.shape[:2]
        coordinates: list[tuple[int, int]] = []
        if normalized_points:
            coordinates = [(int(point.x), int(point.y)) for point in normalized_points]
        else:
            assert normalized_region is not None
            x_end = min(width, normalized_region.x + normalized_region.width)
            y_end = min(height, normalized_region.y + normalized_region.height)
            candidates = [(x, y) for y in range(normalized_region.y, y_end) for x in range(normalized_region.x, x_end)]
            step = max(1, int(np.ceil(len(candidates) / max_samples)))
            coordinates = candidates[::step][:max_samples]
        samples: list[dict[str, Any]] = []
        for x, y in coordinates:
            if x < 0 or y < 0 or x >= width or y >= height:
                raise VisionError("INVALID_ARGUMENT", f"pixel coordinate ({x}, {y}) is outside the image")
            value = artifact.array[y, x]
            values = np.atleast_1d(value).tolist()
            samples.append({"x": x, "y": y, "value": values})
        return OperationOutput(data={"samples": samples})

    return execute("vision_sample_pixels", input_ids(artifact), operation)


def vision_compare_images(
    image_a: ImageInput,
    image_b: ImageInput,
    return_diff: bool = False,
) -> dict[str, Any]:
    """Compare two images with deterministic pixel metrics."""

    try:
        first = resolve(image_a)
        second = resolve(image_b)
    except VisionError as error:
        return {"ok": False, "error": error.as_dict()}

    def operation() -> OperationOutput:
        left = first.array.astype(np.float32)
        right = second.array.astype(np.float32)
        same_shape = left.shape == right.shape
        if same_shape:
            delta = np.abs(left - right)
            mae = float(np.mean(delta))
            mse = float(np.mean(np.square(left - right)))
            max_error = float(np.max(delta)) if delta.size else 0.0
            identical = bool(np.array_equal(first.array, second.array))
        else:
            mae = mse = max_error = float("nan")
            identical = False
        images: tuple[ImageArtifact, ...] = ()
        if return_diff and same_shape:
            diff = np.clip(np.abs(left - right), 0, 255).astype(np.uint8)
            images = (STORE.put(diff, mime_type="image/png"),)
        return OperationOutput(
            images=images,
            data={
                "same_shape": same_shape,
                "identical": identical,
                "mae": mae,
                "mse": mse,
                "max_absolute_error": max_error,
            },
            parameters={"return_diff": return_diff},
        )

    return execute("vision_compare_images", input_ids(first, second), operation)


def vision_release_image(image_id: str) -> dict[str, Any]:
    """Release an image artifact before session cleanup."""

    try:
        STORE.release(image_id)
    except VisionError as error:
        return {"ok": False, "error": error.as_dict()}
    return execute(
        "vision_release_image",
        [image_id],
        lambda: OperationOutput(data={"released": True, "image_id": image_id}),
    )


TOOLS = [
    vision_load_image,
    vision_get_image_info,
    vision_validate_image,
    vision_measure_quality,
    vision_histogram,
    vision_sample_pixels,
    vision_compare_images,
    vision_release_image,
]