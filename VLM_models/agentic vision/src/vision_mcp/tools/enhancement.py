"""Intensity, filtering, morphology, threshold, and edge tools."""

from __future__ import annotations

from typing import Any, Literal

import cv2
import numpy as np

from ..errors import VisionError, failure
from ..runtime import STORE
from ..schemas import ImageInput
from .common import (
    OperationOutput,
    artifact_gray,
    artifact_to_rgb,
    channel_names,
    convert_space,
    execute,
    input_ids,
    is_hue,
    put_image,
    resolve,
    to_gray,
    to_rgb,
)


def _resolve(image: ImageInput) -> tuple[Any, dict[str, Any] | None]:
    try:
        return resolve(image), None
    except VisionError as error:
        return None, failure(error)


def _odd(value: int, name: str) -> int:
    if value < 1 or value % 2 == 0:
        raise VisionError("INVALID_ARGUMENT", f"{name} must be a positive odd number")
    return value


def _gray_mask(array: np.ndarray) -> np.ndarray:
    gray = to_gray(array)
    return gray if gray.dtype == np.uint8 else np.clip(gray, 0, 255).astype(np.uint8)


def _luma(artifact: Any) -> np.ndarray:
    gray = artifact_gray(artifact)
    return np.ascontiguousarray(gray if gray.dtype == np.uint8 else np.clip(gray, 0, 255).astype(np.uint8))


def vision_brightness_contrast(
    image: ImageInput,
    brightness: float = 0.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
) -> dict[str, Any]:
    """Adjust brightness, contrast, and optional RGB saturation."""

    source, error = _resolve(image)
    if error:
        return error
    if contrast < 0 or saturation < 0:
        return failure(VisionError("INVALID_ARGUMENT", "contrast and saturation cannot be negative"))

    def operation() -> OperationOutput:
        adjusted = np.clip(source.array.astype(np.float32) * contrast + brightness, 0, 255).astype(np.uint8)
        if saturation != 1.0 and adjusted.ndim == 3 and adjusted.shape[2] >= 3:
            rgb = to_rgb(adjusted)
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
            adjusted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        artifact = put_image(adjusted, mime_type=source.mime_type, color_space=source.color_space)
        return OperationOutput(images=(artifact,), parameters={"brightness": brightness, "contrast": contrast, "saturation": saturation})

    return execute("vision_brightness_contrast", input_ids(source), operation)


def vision_gamma(image: ImageInput, gamma: float) -> dict[str, Any]:
    """Apply gamma correction to an image."""

    source, error = _resolve(image)
    if error:
        return error
    if gamma <= 0:
        return failure(VisionError("INVALID_ARGUMENT", "gamma must be positive"))

    def operation() -> OperationOutput:
        table = np.array([((index / 255.0) ** gamma) * 255 for index in range(256)], dtype=np.uint8)
        result = cv2.LUT(source.array, table)
        artifact = put_image(result, mime_type=source.mime_type, color_space=source.color_space)
        return OperationOutput(images=(artifact,), parameters={"gamma": gamma})

    return execute("vision_gamma", input_ids(source), operation)


def vision_normalize(
    image: ImageInput,
    minimum: float = 0.0,
    maximum: float = 255.0,
    per_channel: bool = False,
) -> dict[str, Any]:
    """Linearly normalize image intensities to an explicit range."""

    source, error = _resolve(image)
    if error:
        return error
    if maximum <= minimum:
        return failure(VisionError("INVALID_ARGUMENT", "maximum must be greater than minimum"))

    def operation() -> OperationOutput:
        array = source.array.astype(np.float32)
        if per_channel and array.ndim == 3:
            low = array.min(axis=(0, 1), keepdims=True)
            high = array.max(axis=(0, 1), keepdims=True)
        else:
            low = array.min()
            high = array.max()
        scale = np.divide(maximum - minimum, high - low, out=np.zeros_like(array, dtype=np.float32), where=high != low)
        result = np.where(high == low, minimum, (array - low) * scale + minimum)
        result = np.clip(result, 0, 255).astype(np.uint8)
        artifact = put_image(result, mime_type=source.mime_type, color_space=source.color_space)
        return OperationOutput(images=(artifact,), data={"input_minimum": float(np.min(array)), "input_maximum": float(np.max(array))}, parameters={"minimum": minimum, "maximum": maximum, "per_channel": per_channel})

    return execute("vision_normalize", input_ids(source), operation)


def vision_equalize_histogram(
    image: ImageInput,
    method: Literal["global", "adaptive"] = "global",
    clip_limit: float = 2.0,
    tile_grid_size: int = 8,
) -> dict[str, Any]:
    """Equalize grayscale intensity globally or with CLAHE."""

    source, error = _resolve(image)
    if error:
        return error
    if clip_limit <= 0 or tile_grid_size < 1:
        return failure(VisionError("INVALID_ARGUMENT", "equalization parameters are invalid"))

    def operation() -> OperationOutput:
        if source.array.ndim == 2:
            if method == "global":
                result = cv2.equalizeHist(_gray_mask(source.array))
            else:
                clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))
                result = clahe.apply(_gray_mask(source.array))
            color_space = source.color_space
        else:
            rgb = artifact_to_rgb(source)
            ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
            if method == "global":
                ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
            else:
                clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))
                ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
            result = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
            color_space = "srgb"
        artifact = put_image(result, mime_type=source.mime_type, color_space=color_space)
        return OperationOutput(images=(artifact,), parameters={"method": method, "clip_limit": clip_limit, "tile_grid_size": tile_grid_size})

    return execute("vision_equalize_histogram", input_ids(source), operation, gray_inputs=True)


def vision_blur(
    image: ImageInput,
    method: Literal["box", "gaussian", "median", "bilateral"] = "gaussian",
    kernel_size: int = 3,
    sigma: float = 0.0,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> dict[str, Any]:
    """Apply a named classical blur filter."""

    source, error = _resolve(image)
    if error:
        return error

    def operation() -> OperationOutput:
        size = _odd(kernel_size, "kernel_size")
        if method == "box":
            result = cv2.blur(source.array, (size, size))
        elif method == "gaussian":
            result = cv2.GaussianBlur(source.array, (size, size), sigma)
        elif method == "median":
            result = cv2.medianBlur(source.array, size)
        else:
            result = cv2.bilateralFilter(source.array, size, sigma_color, sigma_space)
        artifact = put_image(result, mime_type=source.mime_type, color_space=source.color_space)
        return OperationOutput(images=(artifact,), parameters={"method": method, "kernel_size": size, "sigma": sigma})

    return execute("vision_blur", input_ids(source), operation)


def vision_sharpen(
    image: ImageInput,
    method: Literal["unsharp", "laplacian"] = "unsharp",
    amount: float = 1.0,
    radius: int = 3,
) -> dict[str, Any]:
    """Sharpen with an unsharp mask or Laplacian kernel."""

    source, error = _resolve(image)
    if error:
        return error
    if amount < 0:
        return failure(VisionError("INVALID_ARGUMENT", "amount cannot be negative"))

    def operation() -> OperationOutput:
        size = _odd(radius, "radius")
        if method == "unsharp":
            blurred = cv2.GaussianBlur(source.array, (size, size), 0)
            result = cv2.addWeighted(source.array, 1.0 + amount, blurred, -amount, 0)
        else:
            laplacian = cv2.Laplacian(source.array, cv2.CV_16S)
            result = cv2.convertScaleAbs(source.array.astype(np.int16) - amount * laplacian)
        artifact = put_image(result, mime_type=source.mime_type, color_space=source.color_space)
        return OperationOutput(images=(artifact,), parameters={"method": method, "amount": amount, "radius": size})

    return execute("vision_sharpen", input_ids(source), operation)


def vision_denoise(
    image: ImageInput,
    method: Literal["median", "gaussian", "non_local_means"] = "median",
    kernel_size: int = 3,
    strength: float = 10.0,
) -> dict[str, Any]:
    """Reduce noise with a deterministic classical filter."""

    source, error = _resolve(image)
    if error:
        return error

    def operation() -> OperationOutput:
        size = _odd(kernel_size, "kernel_size")
        if method == "median":
            result = cv2.medianBlur(source.array, size)
        elif method == "gaussian":
            result = cv2.GaussianBlur(source.array, (size, size), 0)
        elif source.array.ndim == 2:
            result = cv2.fastNlMeansDenoising(source.array, None, strength, size, 7)
        else:
            result = cv2.fastNlMeansDenoisingColored(to_rgb(source.array), None, strength, strength, size, 7)
        artifact = put_image(result, mime_type=source.mime_type, color_space=source.color_space)
        return OperationOutput(images=(artifact,), parameters={"method": method, "kernel_size": size, "strength": strength})

    return execute("vision_denoise", input_ids(source), operation)


def vision_morphology(
    image: ImageInput,
    operation: Literal["erode", "dilate", "open", "close", "gradient", "top_hat", "black_hat"],
    kernel_size: int = 3,
    iterations: int = 1,
    shape: Literal["rect", "ellipse", "cross"] = "rect",
) -> dict[str, Any]:
    """Apply a morphology operation to a grayscale or mask image."""

    source, error = _resolve(image)
    if error:
        return error
    if iterations < 1:
        return failure(VisionError("INVALID_ARGUMENT", "iterations must be positive"))

    def operation_call() -> OperationOutput:
        size = _odd(kernel_size, "kernel_size")
        shape_code = {"rect": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}[shape]
        kernel = cv2.getStructuringElement(shape_code, (size, size))
        code = {"erode": cv2.MORPH_ERODE, "dilate": cv2.MORPH_DILATE, "open": cv2.MORPH_OPEN, "close": cv2.MORPH_CLOSE, "gradient": cv2.MORPH_GRADIENT, "top_hat": cv2.MORPH_TOPHAT, "black_hat": cv2.MORPH_BLACKHAT}[operation]
        result = cv2.morphologyEx(source.array, code, kernel, iterations=iterations)
        artifact = put_image(result, mime_type=source.mime_type, color_space=source.color_space)
        return OperationOutput(images=(artifact,), parameters={"operation": operation, "kernel_size": size, "iterations": iterations, "shape": shape})

    return execute("vision_morphology", input_ids(source), operation_call)


def vision_threshold(
    image: ImageInput,
    method: Literal["fixed", "otsu", "triangle", "adaptive_mean", "adaptive_gaussian", "range", "multi_level"] = "fixed",
    threshold: float = 127.0,
    maximum: float = 255.0,
    invert: bool = False,
    block_size: int = 11,
    c: float = 2.0,
    lower: float | None = None,
    upper: float | None = None,
    levels: list[float] | None = None,
    channel: str | int | None = None,
    color_space: Literal["native", "rgb", "gray", "hsv", "hsl", "lab", "ycrcb"] = "native",
) -> dict[str, Any]:
    """Create a binary mask (or multi-level label image) from luminance or one selected channel."""

    source, error = _resolve(image)
    if error:
        return error
    if maximum <= 0 or maximum > 255:
        return failure(VisionError("INVALID_ARGUMENT", "maximum must be in (0, 255]"))
    if method == "range" and (lower is None or upper is None):
        return failure(VisionError("INVALID_ARGUMENT", "range requires lower and upper"))
    if method == "multi_level" and not levels:
        return failure(VisionError("INVALID_ARGUMENT", "multi_level requires at least one level"))

    def operation() -> OperationOutput:
        if channel is None:
            gray = _luma(source)
            space, channel_name, hue = source.color_space, "luminance", False
        else:
            array, space = convert_space(source, color_space)
            planes = array if array.ndim == 3 else array[:, :, None]
            names = channel_names(space, planes.shape[2])
            if isinstance(channel, int):
                index = channel
            elif channel in names:
                index = names.index(channel)
            else:
                raise VisionError("INVALID_ARGUMENT", f"unknown channel {channel!r}", details={"channels": names})
            if not 0 <= index < planes.shape[2]:
                raise VisionError("INVALID_ARGUMENT", "channel index is out of range", details={"channels": names})
            gray = np.ascontiguousarray(np.clip(planes[:, :, index], 0, 255).astype(np.uint8))
            channel_name, hue = names[index], is_hue(space, index)
        flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        data: dict[str, Any] = {"channel": channel_name, "color_space": space}
        used: float | None = threshold
        if method == "fixed":
            used, result = cv2.threshold(gray, threshold, maximum, flag)
        elif method in {"otsu", "triangle"}:
            automatic = cv2.THRESH_OTSU if method == "otsu" else cv2.THRESH_TRIANGLE
            used, result = cv2.threshold(gray, 0, maximum, flag | automatic)
        elif method == "range":
            assert lower is not None and upper is not None
            if lower <= upper:
                selected = (gray >= lower) & (gray <= upper)
            elif hue:
                selected = (gray >= lower) | (gray <= upper)
            else:
                raise VisionError("INVALID_ARGUMENT", "lower exceeds upper; wrap-around is only valid for a hue channel")
            result = np.where(selected != invert, maximum, 0)
            used = None
            data["range"] = {"lower": lower, "upper": upper}
        elif method == "multi_level":
            ordered = sorted(float(level) for level in levels or [])
            result = np.digitize(gray, ordered)
            used = None
            data["levels"] = ordered
            data["class_counts"] = [int(value) for value in np.bincount(result.ravel(), minlength=len(ordered) + 1)]
        else:
            size = _odd(block_size, "block_size")
            adaptive = cv2.ADAPTIVE_THRESH_MEAN_C if method == "adaptive_mean" else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
            result = cv2.adaptiveThreshold(gray, maximum, adaptive, flag, size, c)
        artifact = put_image(result.astype(np.uint8), mime_type="image/png", color_space="gray")
        data["threshold"] = None if used is None else float(used)
        data["unique_values"] = [int(value) for value in np.unique(result)]
        return OperationOutput(images=(artifact,), data=data, parameters={"method": method, "threshold": threshold, "maximum": maximum, "invert": invert, "lower": lower, "upper": upper, "levels": levels, "channel": channel, "color_space": color_space})

    return execute("vision_threshold", input_ids(source), operation, gray_inputs=channel is None)


def vision_edges(
    image: ImageInput,
    method: Literal["canny", "sobel", "scharr", "laplacian"] = "canny",
    low_threshold: float = 50.0,
    high_threshold: float = 150.0,
    kernel_size: int = 3,
) -> dict[str, Any]:
    """Detect edges using Canny, Sobel, Scharr, or Laplacian operators."""

    source, error = _resolve(image)
    if error:
        return error

    def operation() -> OperationOutput:
        gray = _luma(source)
        size = _odd(kernel_size, "kernel_size")
        if method == "canny":
            result = cv2.Canny(gray, low_threshold, high_threshold, apertureSize=size)
        elif method == "sobel":
            result = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_64F, 1, 1, ksize=size))
        elif method == "scharr":
            result = cv2.convertScaleAbs(cv2.Scharr(gray, cv2.CV_64F, 1, 0))
        else:
            result = cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_64F, ksize=size))
        artifact = put_image(result, mime_type="image/png", color_space="gray")
        return OperationOutput(images=(artifact,), parameters={"method": method, "kernel_size": size, "low_threshold": low_threshold, "high_threshold": high_threshold})

    return execute("vision_edges", input_ids(source), operation, gray_inputs=True)


def vision_gradient(
    image: ImageInput,
    operator: Literal["sobel", "scharr"] = "sobel",
    kernel_size: int = 3,
) -> dict[str, Any]:
    """Return horizontal, vertical, magnitude, and direction gradient images."""

    source, error = _resolve(image)
    if error:
        return error

    def operation() -> OperationOutput:
        gray = _luma(source).astype(np.float32)
        size = _odd(kernel_size, "kernel_size")
        if operator == "scharr":
            gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
            gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
        else:
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=size)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=size)
        magnitude, direction = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        STORE.ensure_capacity(4)
        outputs = tuple(
            put_image(np.clip(value, 0, 255).astype(np.uint8), mime_type="image/png", color_space="gray")
            for value in (gx, gy, magnitude, direction)
        )
        return OperationOutput(images=outputs, data={"image_roles": ["x", "y", "magnitude", "direction_degrees"]}, parameters={"operator": operator, "kernel_size": size})

    return execute("vision_gradient", input_ids(source), operation, gray_inputs=True)


def vision_inpaint(
    image: ImageInput,
    mask: ImageInput,
    radius: float = 3.0,
    method: Literal["telea", "ns"] = "telea",
) -> dict[str, Any]:
    """Fill an explicit mask with OpenCV's classical inpainting methods."""

    source, error = _resolve(image)
    if error:
        return error
    mask_source, mask_error = _resolve(mask)
    if mask_error:
        return mask_error

    def operation() -> OperationOutput:
        if source.array.shape[:2] != mask_source.array.shape[:2]:
            raise VisionError("INVALID_ARGUMENT", "image and mask dimensions must match")
        flags = cv2.INPAINT_TELEA if method == "telea" else cv2.INPAINT_NS
        result = cv2.inpaint(source.array, _gray_mask(mask_source.array), radius, flags)
        artifact = put_image(result, mime_type=source.mime_type, color_space=source.color_space)
        return OperationOutput(images=(artifact,), parameters={"radius": radius, "method": method})

    return execute("vision_inpaint", input_ids(source, mask_source), operation)


TOOLS = [
    vision_brightness_contrast,
    vision_gamma,
    vision_normalize,
    vision_equalize_histogram,
    vision_blur,
    vision_sharpen,
    vision_denoise,
    vision_morphology,
    vision_threshold,
    vision_edges,
    vision_gradient,
    vision_inpaint,
]