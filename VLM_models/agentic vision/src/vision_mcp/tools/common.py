"""Shared helpers for tool implementations."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ..artifacts import STORE, ImageArtifact
from ..errors import VisionError, failure
from ..schemas import ImageInput


@dataclass(slots=True)
class OperationOutput:
    images: tuple[ImageArtifact, ...] = ()
    data: dict[str, Any] = field(default_factory=dict)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    deterministic: bool = True
    parameters: dict[str, Any] = field(default_factory=dict)


def execute(
    tool: str,
    input_ids: list[str],
    operation: Callable[[], OperationOutput],
    *,
    gray_inputs: bool = False,
) -> dict[str, Any]:
    try:
        output = operation()
    except VisionError as error:
        return failure(error)
    except (ValueError, TypeError, cv2.error) as error:
        return failure(VisionError("INVALID_ARGUMENT", str(error)))
    except Exception as error:  # noqa: BLE001 - tool boundaries must return stable errors
        return failure(
            VisionError(
                "INTERNAL_ERROR",
                f"tool {tool} failed",
                details={"exception": type(error).__name__},
            )
        )

    warnings = list(output.warnings)
    if gray_inputs:
        warnings.extend(_non_rgb_warnings(input_ids))
    return {
        "ok": True,
        "images": [image.ref().model_dump(exclude_none=True) for image in output.images],
        "data": output.data,
        "warnings": warnings,
        "provenance": {
            "tool": tool,
            "tool_version": "0.1.0",
            "inputs": input_ids,
            "deterministic": output.deterministic,
            "parameters": output.parameters,
        },
    }


def _non_rgb_warnings(image_ids: list[str]) -> list[dict[str, Any]]:
    warnings = []
    for image_id in image_ids:
        try:
            artifact = STORE.get(image_id)
        except VisionError:
            continue
        if artifact.color_space not in RGB_LIKE_SPACES and artifact.array.ndim == 3:
            warnings.append(
                {
                    "code": "NON_RGB_INPUT",
                    "message": "Input was converted from its color space to RGB luminance. To operate on a specific channel, use vision_split_channels or vision_threshold with channel.",
                    "details": {"image_id": image_id, "color_space": artifact.color_space},
                }
            )
    return warnings


RGB_LIKE_SPACES = {"srgb", "gray"}
COLOR_SPACES = ("rgb", "gray", "hsv", "hsl", "lab", "ycrcb")
_CHANNEL_NAMES = {
    "srgb": ("red", "green", "blue", "alpha"),
    "gray": ("gray",),
    "hsv": ("h", "s", "v"),
    "hsl": ("h", "l", "s"),
    "lab": ("l", "a", "b"),
    "ycrcb": ("y", "cr", "cb"),
}
_FROM_RGB = {"hsv": cv2.COLOR_RGB2HSV, "hsl": cv2.COLOR_RGB2HLS, "lab": cv2.COLOR_RGB2LAB, "ycrcb": cv2.COLOR_RGB2YCrCb}
_TO_RGB = {"hsv": cv2.COLOR_HSV2RGB, "hsl": cv2.COLOR_HLS2RGB, "lab": cv2.COLOR_LAB2RGB, "ycrcb": cv2.COLOR_YCrCb2RGB}


def space_name(color_space: str) -> str:
    """Map public color-space names to artifact color_space values."""

    return "srgb" if color_space == "rgb" else color_space


def channel_names(color_space: str, channels: int) -> list[str]:
    names = _CHANNEL_NAMES.get(color_space)
    if names is None or channels > len(names) or (channels == 1 and color_space != "gray"):
        return ["gray"] if channels == 1 else [f"c{index}" for index in range(channels)]
    return list(names[:channels])


def is_hue(color_space: str, index: int) -> bool:
    return color_space in {"hsv", "hsl"} and index == 0


def artifact_to_rgb(artifact: ImageArtifact) -> np.ndarray:
    """Return 8-bit RGB pixels, undoing OpenCV color-space encodings when needed."""

    array = artifact.array
    if artifact.color_space in _TO_RGB and array.ndim == 3 and array.shape[2] == 3:
        return cv2.cvtColor(np.ascontiguousarray(array, dtype=np.uint8), _TO_RGB[artifact.color_space])
    return to_rgb(array)


def artifact_gray(artifact: ImageArtifact) -> np.ndarray:
    """Return luminance, decoding HSV/HSL/Lab/YCrCb artifacts to RGB first."""

    if artifact.color_space in _TO_RGB and artifact.array.ndim == 3:
        return cv2.cvtColor(artifact_to_rgb(artifact), cv2.COLOR_RGB2GRAY)
    return to_gray(artifact.array)


def convert_space(artifact: ImageArtifact, target: str) -> tuple[np.ndarray, str]:
    """Return pixels in the target color space; ``native`` keeps the stored encoding."""

    target_space = space_name(target)
    if target == "native" or (artifact.color_space == target_space and target_space != "srgb"):
        return artifact.array, artifact.color_space
    if target_space == "gray":
        return cv2.cvtColor(artifact_to_rgb(artifact), cv2.COLOR_RGB2GRAY), "gray"
    rgb = artifact_to_rgb(artifact)
    if target_space == "srgb":
        return rgb, "srgb"
    if target_space not in _FROM_RGB:
        raise VisionError("INVALID_ARGUMENT", f"unsupported color space {target!r}")
    return cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), _FROM_RGB[target_space]), target_space


def rgb_to_space(rgb: np.ndarray, target: str) -> np.ndarray:
    target_space = space_name(target)
    if target_space == "srgb":
        return rgb
    if target_space == "gray":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(rgb, _FROM_RGB[target_space])


def space_to_rgb(array: np.ndarray, color_space: str) -> np.ndarray:
    if color_space in _TO_RGB:
        return cv2.cvtColor(array, _TO_RGB[color_space])
    return to_rgb(array)


def binary_mask(array: np.ndarray) -> np.ndarray:
    """Return a 0/255 uint8 mask where any nonzero channel selects the pixel."""

    selected = array != 0 if array.ndim == 2 else np.any(array != 0, axis=2)
    return np.where(selected, 255, 0).astype(np.uint8)


def label_array(array: np.ndarray) -> np.ndarray:
    if array.ndim == 3:
        if array.shape[2] != 1:
            raise VisionError("INVALID_ARGUMENT", "label images must have one channel")
        array = array[:, :, 0]
    return array.astype(np.int64)


def label_groups(labels: np.ndarray, max_labels: int) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Group pixel coordinates by nonzero label value in one sort."""

    flat = labels.ravel()
    order = np.argsort(flat, kind="stable")
    values, starts = np.unique(flat[order], return_index=True)
    ends = np.append(starts[1:], flat.size)
    groups: list[tuple[int, np.ndarray, np.ndarray]] = []
    width = labels.shape[1]
    for value, start, end in zip(values, starts, ends):
        if value == 0:
            continue
        if len(groups) >= max_labels:
            raise VisionError("LIMIT_EXCEEDED", "label image has too many labels", details={"max_labels": max_labels})
        indices = order[start:end]
        groups.append((int(value), indices // width, indices % width))
    return groups


def same_size(*artifacts: ImageArtifact) -> None:
    shapes = {artifact.array.shape[:2] for artifact in artifacts}
    if len(shapes) > 1:
        raise VisionError("INVALID_ARGUMENT", "image dimensions must match", details={"shapes": [list(shape) for shape in shapes]})


def box_dict(x: int | np.integer[Any], y: int | np.integer[Any], width: int | np.integer[Any], height: int | np.integer[Any]) -> dict[str, int]:
    return {"x": int(x), "y": int(y), "width": int(width), "height": int(height)}


def resolve(image: ImageInput) -> ImageArtifact:
    normalized = image if isinstance(image, ImageInput) else ImageInput.model_validate(image)
    return STORE.resolve(normalized)


def input_ids(*images: ImageArtifact) -> list[str]:
    return [image.image_id for image in images]


def put_image(array: np.ndarray, *, mime_type: str = "image/png", color_space: str | None = None) -> ImageArtifact:
    return STORE.put(np.asarray(array), mime_type=mime_type, color_space=color_space)


def to_gray(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        return array
    if array.shape[2] == 1:
        return array[:, :, 0]
    if array.shape[2] == 4:
        return cv2.cvtColor(array, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)


def to_rgb(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        return cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
    if array.shape[2] == 1:
        return cv2.cvtColor(array[:, :, 0], cv2.COLOR_GRAY2RGB)
    if array.shape[2] == 4:
        return cv2.cvtColor(array, cv2.COLOR_RGBA2RGB)
    return array


def json_number(value: Any) -> int | float:
    number = float(value)
    return int(number) if number.is_integer() else number


def boxes_from_contours(contours: Iterable[np.ndarray]) -> list[dict[str, int]]:
    return [
        {
            "x": int(x),
            "y": int(y),
            "width": int(width),
            "height": int(height),
        }
        for contour in contours
        for x, y, width, height in [cv2.boundingRect(contour)]
    ]