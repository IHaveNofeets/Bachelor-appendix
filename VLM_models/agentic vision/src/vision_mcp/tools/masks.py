"""Color-range masks, channel operations, mask logic, and image compositing."""

from __future__ import annotations

from typing import Any, Literal

import cv2
import numpy as np

from ..errors import VisionError, failure
from ..runtime import STORE
from ..schemas import Box, Circle, ColorRange, ImageInput, Point
from .common import (
    RGB_LIKE_SPACES,
    OperationOutput,
    artifact_to_rgb,
    binary_mask,
    box_dict,
    channel_names,
    convert_space,
    execute,
    input_ids,
    is_hue,
    put_image,
    resolve,
    same_size,
    space_name,
    space_to_rgb,
)

ColorSpace = Literal["native", "rgb", "gray", "hsv", "hsl", "lab", "ycrcb"]


def _resolve(image: ImageInput) -> tuple[Any, dict[str, Any] | None]:
    try:
        return resolve(image), None
    except VisionError as error:
        return None, failure(error)


def _model(value: Any, model: Any) -> Any:
    return value if isinstance(value, model) else model.model_validate(value)


def _mask_stats(mask: np.ndarray) -> dict[str, Any]:
    count = int(np.count_nonzero(mask))
    return {"pixel_count": count, "area_fraction": count / mask.size if mask.size else 0.0}


def _fill_value(array: np.ndarray, color: list[int] | None) -> Any:
    channels = 1 if array.ndim == 2 else array.shape[2]
    values = list(color or [0])
    values = (values * channels)[:channels] if len(values) < channels else values[:channels]
    return values[0] if array.ndim == 2 else np.asarray(values, dtype=array.dtype)


def vision_color_range_mask(
    image: ImageInput,
    ranges: list[ColorRange],
    color_space: ColorSpace = "hsv",
    invert: bool = False,
) -> dict[str, Any]:
    """Select pixels whose channel values fall inside one or more inclusive color ranges."""

    source, error = _resolve(image)
    if error:
        return error
    try:
        normalized = [_model(item, ColorRange) for item in ranges]
    except ValueError as exc:
        return failure(VisionError("INVALID_ARGUMENT", str(exc)))
    if not normalized:
        return failure(VisionError("INVALID_ARGUMENT", "at least one range is required"))

    def operation() -> OperationOutput:
        array, space = convert_space(source, color_space)
        pixels = array if array.ndim == 3 else array[:, :, None]
        names = channel_names(space, pixels.shape[2])
        selected_any = np.zeros(pixels.shape[:2], dtype=bool)
        range_counts = []
        for item in normalized:
            if len(item.lower) != len(item.upper):
                raise VisionError("INVALID_ARGUMENT", "lower and upper must have the same length")
            if len(item.lower) > pixels.shape[2]:
                raise VisionError("INVALID_ARGUMENT", "range has more values than the image has channels", details={"channels": names})
            selected = np.ones(pixels.shape[:2], dtype=bool)
            for index, (low, high) in enumerate(zip(item.lower, item.upper)):
                plane = pixels[:, :, index]
                if low > high:
                    if not is_hue(space, index):
                        raise VisionError("INVALID_ARGUMENT", f"lower exceeds upper for channel {names[index]!r}; wrap-around is only valid for hue")
                    selected &= (plane >= low) | (plane <= high)
                else:
                    selected &= (plane >= low) & (plane <= high)
            range_counts.append(int(np.count_nonzero(selected)))
            selected_any |= selected
        if invert:
            selected_any = ~selected_any
        mask = np.where(selected_any, 255, 0).astype(np.uint8)
        artifact = put_image(mask, color_space="gray")
        data = {"color_space": space, "channels": names, "range_pixel_counts": range_counts, **_mask_stats(mask)}
        return OperationOutput(images=(artifact,), data=data, parameters={"color_space": color_space, "ranges": [item.model_dump() for item in normalized], "invert": invert})

    return execute("vision_color_range_mask", input_ids(source), operation)


def vision_split_channels(image: ImageInput, color_space: ColorSpace = "native") -> dict[str, Any]:
    """Split an image into one single-channel artifact per channel."""

    source, error = _resolve(image)
    if error:
        return error

    def operation() -> OperationOutput:
        array, space = convert_space(source, color_space)
        planes = [array] if array.ndim == 2 else [array[:, :, index] for index in range(array.shape[2])]
        names = channel_names(space, len(planes))
        STORE.ensure_capacity(len(planes))
        artifacts = []
        records = []
        for name, plane in zip(names, planes):
            artifact = put_image(np.ascontiguousarray(plane), color_space="gray")
            artifacts.append(artifact)
            records.append({"name": name, "image_id": artifact.image_id, "minimum": float(plane.min()), "maximum": float(plane.max()), "mean": float(plane.mean())})
        return OperationOutput(images=tuple(artifacts), data={"color_space": space, "channels": records}, parameters={"color_space": color_space})

    return execute("vision_split_channels", input_ids(source), operation)


def vision_merge_channels(
    images: list[ImageInput],
    color_space: Literal["rgb", "gray", "hsv", "hsl", "lab", "ycrcb"] = "rgb",
    convert_to_rgb: bool = False,
) -> dict[str, Any]:
    """Combine single-channel images into one image in a declared color space."""

    try:
        sources = [resolve(image) for image in images]
    except VisionError as error:
        return failure(error)
    expected = {"gray": {1}, "rgb": {3, 4}}.get(color_space, {3})
    if len(sources) not in expected:
        return failure(VisionError("INVALID_ARGUMENT", f"{color_space} requires {sorted(expected)} channel images", details={"received": len(sources)}))

    def operation() -> OperationOutput:
        same_size(*sources)
        planes = []
        for source in sources:
            plane = source.array[:, :, 0] if source.array.ndim == 3 and source.array.shape[2] == 1 else source.array
            if plane.ndim != 2:
                raise VisionError("INVALID_ARGUMENT", "each input must be single-channel; use vision_split_channels first", details={"image_id": source.image_id})
            planes.append(np.clip(plane, 0, 255).astype(np.uint8))
        space = space_name(color_space)
        result = planes[0] if len(planes) == 1 else np.dstack(planes)
        if convert_to_rgb and space not in RGB_LIKE_SPACES:
            result = space_to_rgb(result, space)
            space = "srgb"
        artifact = put_image(result, color_space=space)
        return OperationOutput(images=(artifact,), data={"color_space": space, "channels": channel_names(space, len(planes))}, parameters={"color_space": color_space, "convert_to_rgb": convert_to_rgb})

    return execute("vision_merge_channels", input_ids(*sources), operation)


def vision_mask_logic(
    masks: list[ImageInput],
    operation: Literal["and", "or", "xor", "not", "subtract"],
) -> dict[str, Any]:
    """Combine binary masks with set logic; subtract removes all later masks from the first."""

    try:
        sources = [resolve(mask) for mask in masks]
    except VisionError as error:
        return failure(error)
    if operation == "not" and len(sources) != 1:
        return failure(VisionError("INVALID_ARGUMENT", "not requires exactly one mask"))
    if operation != "not" and len(sources) < 2:
        return failure(VisionError("INVALID_ARGUMENT", f"{operation} requires at least two masks"))

    def run() -> OperationOutput:
        same_size(*sources)
        selected = [binary_mask(source.array) > 0 for source in sources]
        if operation == "and":
            result = np.logical_and.reduce(selected)
        elif operation == "or":
            result = np.logical_or.reduce(selected)
        elif operation == "xor":
            result = np.logical_xor.reduce(selected)
        elif operation == "subtract":
            result = selected[0] & ~np.logical_or.reduce(selected[1:])
        else:
            result = ~selected[0]
        mask = np.where(result, 255, 0).astype(np.uint8)
        artifact = put_image(mask, color_space="gray")
        return OperationOutput(images=(artifact,), data=_mask_stats(mask), parameters={"operation": operation, "mask_count": len(sources)})

    return execute("vision_mask_logic", input_ids(*sources), run)


def vision_apply_mask(
    image: ImageInput,
    mask: ImageInput,
    background: list[int] | None = None,
    transparent: bool = False,
    invert: bool = False,
    crop_to_mask: bool = False,
) -> dict[str, Any]:
    """Keep image pixels under a mask and fill or make transparent everything else."""

    source, error = _resolve(image)
    if error:
        return error
    mask_source, error = _resolve(mask)
    if error:
        return error

    def operation() -> OperationOutput:
        same_size(source, mask_source)
        selected = binary_mask(mask_source.array) > 0
        if invert:
            selected = ~selected
        if transparent:
            if source.array.ndim == 3 and source.array.shape[2] == 4:
                result = source.array.copy()
            else:
                result = cv2.cvtColor(artifact_to_rgb(source), cv2.COLOR_RGB2RGBA)
            result[:, :, 3] = np.where(selected, result[:, :, 3], 0)
            color_space = "srgb"
        else:
            result = source.array.copy()
            result[~selected] = _fill_value(result, background)
            color_space = source.color_space
        data: dict[str, Any] = _mask_stats(selected)
        if crop_to_mask:
            ys, xs = np.nonzero(selected)
            if ys.size == 0:
                raise VisionError("INVALID_ARGUMENT", "mask is empty; nothing to crop")
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            result = result[y0:y1, x0:x1]
            data["box"] = box_dict(x0, y0, x1 - x0, y1 - y0)
        artifact = put_image(result, mime_type="image/png", color_space=color_space)
        return OperationOutput(images=(artifact,), data=data, parameters={"background": background, "transparent": transparent, "invert": invert, "crop_to_mask": crop_to_mask})

    return execute("vision_apply_mask", input_ids(source, mask_source), operation)


def vision_create_mask(
    width: int | None = None,
    height: int | None = None,
    image: ImageInput | None = None,
    boxes: list[Box] | None = None,
    polygons: list[list[Point]] | None = None,
    circles: list[Circle] | None = None,
    invert: bool = False,
) -> dict[str, Any]:
    """Rasterize filled boxes, polygons, and circles into a new binary mask."""

    reference = None
    if image is not None:
        reference, error = _resolve(image)
        if error:
            return error
        height, width = reference.array.shape[:2]
    if width is None or height is None or width < 1 or height < 1:
        return failure(VisionError("INVALID_ARGUMENT", "provide positive width and height or a reference image"))
    try:
        normalized_boxes = [_model(box, Box) for box in (boxes or [])]
        normalized_polygons = [[_model(point, Point) for point in polygon] for polygon in (polygons or [])]
        normalized_circles = [_model(circle, Circle) for circle in (circles or [])]
    except ValueError as exc:
        return failure(VisionError("INVALID_ARGUMENT", str(exc)))
    mask_width, mask_height = width, height

    def operation() -> OperationOutput:
        mask = np.zeros((mask_height, mask_width), dtype=np.uint8)
        for box in normalized_boxes:
            mask[box.y : box.y + box.height, box.x : box.x + box.width] = 255
        for polygon in normalized_polygons:
            if len(polygon) < 3:
                raise VisionError("INVALID_ARGUMENT", "polygons require at least three points")
            cv2.fillPoly(mask, [np.asarray([[round(point.x), round(point.y)] for point in polygon], dtype=np.int32)], 255)
        for circle in normalized_circles:
            cv2.circle(mask, (round(circle.center.x), round(circle.center.y)), round(circle.radius), 255, -1)
        if invert:
            mask = 255 - mask
        artifact = put_image(mask, color_space="gray")
        return OperationOutput(images=(artifact,), data={"width": mask_width, "height": mask_height, "shape_count": len(normalized_boxes) + len(normalized_polygons) + len(normalized_circles), **_mask_stats(mask)}, parameters={"invert": invert})

    return execute("vision_create_mask", input_ids(reference) if reference is not None else [], operation)


def _harmonize(first: Any, second: Any) -> tuple[np.ndarray, np.ndarray, str]:
    if first.array.shape == second.array.shape and first.color_space == second.color_space:
        return first.array, second.array, first.color_space
    return artifact_to_rgb(first), artifact_to_rgb(second), "srgb"


def _overlap(target: np.ndarray, patch: np.ndarray, x: int, y: int) -> tuple[slice, slice, slice, slice]:
    target_height, target_width = target.shape[:2]
    patch_height, patch_width = patch.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(target_width, x + patch_width), min(target_height, y + patch_height)
    if x0 >= x1 or y0 >= y1:
        raise VisionError("INVALID_ARGUMENT", "pasted image does not overlap the base image")
    return slice(y0, y1), slice(x0, x1), slice(y0 - y, y1 - y), slice(x0 - x, x1 - x)


def vision_image_arithmetic(
    image_a: ImageInput,
    image_b: ImageInput,
    operation: Literal["add", "subtract", "multiply", "absdiff", "blend", "min", "max", "paste", "alpha_composite"],
    weight: float = 0.5,
    x: int = 0,
    y: int = 0,
    mask: ImageInput | None = None,
) -> dict[str, Any]:
    """Combine two images pixelwise, or paste/alpha-composite image_b onto image_a at an offset."""

    first, error = _resolve(image_a)
    if error:
        return error
    second, error = _resolve(image_b)
    if error:
        return error
    mask_source = None
    if mask is not None:
        mask_source, error = _resolve(mask)
        if error:
            return error
    if not 0 <= weight <= 1:
        return failure(VisionError("INVALID_ARGUMENT", "weight must be between 0 and 1"))

    def run() -> OperationOutput:
        data: dict[str, Any] = {}
        if operation in {"paste", "alpha_composite"}:
            if operation == "alpha_composite" and not (second.array.ndim == 3 and second.array.shape[2] == 4):
                raise VisionError("INVALID_ARGUMENT", "alpha_composite requires image_b with an alpha channel")
            if first.array.ndim == 2 and second.array.ndim == 2 and first.color_space == second.color_space:
                base, patch, space = first.array.copy(), second.array, first.color_space
            else:
                base, patch, space = artifact_to_rgb(first).copy(), artifact_to_rgb(second), "srgb"
            target_y, target_x, patch_y, patch_x = _overlap(base, patch, x, y)
            region = patch[patch_y, patch_x]
            if operation == "alpha_composite":
                alpha = second.array[patch_y, patch_x, 3].astype(np.float32)[:, :, None] / 255.0
            else:
                alpha = np.ones((*region.shape[:2], 1), dtype=np.float32)
            if mask_source is not None:
                if mask_source.array.shape[:2] != patch.shape[:2]:
                    raise VisionError("INVALID_ARGUMENT", "paste mask must match image_b dimensions")
                alpha = alpha * (binary_mask(mask_source.array)[patch_y, patch_x] > 0)[:, :, None]
            current = base[target_y, target_x].astype(np.float32)
            if base.ndim == 2:
                blended = current * (1 - alpha[:, :, 0]) + region.astype(np.float32) * alpha[:, :, 0]
            else:
                blended = current * (1 - alpha) + region.astype(np.float32) * alpha
            base[target_y, target_x] = np.clip(np.rint(blended), 0, 255).astype(base.dtype)
            result = base
            data["placement"] = box_dict(target_x.start, target_y.start, target_x.stop - target_x.start, target_y.stop - target_y.start)
        else:
            same_size(first, second)
            left, right, space = _harmonize(first, second)
            a = left.astype(np.float32)
            b = right.astype(np.float32)
            if operation == "add":
                combined = a + b
            elif operation == "subtract":
                combined = a - b
            elif operation == "multiply":
                combined = a * b / 255.0
            elif operation == "absdiff":
                combined = np.abs(a - b)
            elif operation == "blend":
                combined = a * (1 - weight) + b * weight
            elif operation == "min":
                combined = np.minimum(a, b)
            else:
                combined = np.maximum(a, b)
            result = np.clip(np.rint(combined), 0, 255).astype(np.uint8)
            if mask_source is not None:
                same_size(first, mask_source)
                keep = binary_mask(mask_source.array) == 0
                result[keep] = left[keep]
        artifact = put_image(result, mime_type="image/png", color_space=space)
        return OperationOutput(images=(artifact,), data=data, parameters={"operation": operation, "weight": weight, "x": x, "y": y, "masked": mask_source is not None})

    inputs = [first, second] + ([mask_source] if mask_source is not None else [])
    return execute("vision_image_arithmetic", input_ids(*inputs), run)


TOOLS = [
    vision_color_range_mask,
    vision_split_channels,
    vision_merge_channels,
    vision_mask_logic,
    vision_apply_mask,
    vision_create_mask,
    vision_image_arithmetic,
]
