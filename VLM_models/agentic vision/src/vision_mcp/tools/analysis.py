"""Region statistics, mask agreement, line profiles, and coordinate transforms."""

from __future__ import annotations

from typing import Any, Literal

import cv2
import numpy as np

from ..errors import VisionError, failure
from ..schemas import Box, ImageInput, Point
from .common import (
    OperationOutput,
    binary_mask,
    box_dict,
    channel_names,
    convert_space,
    execute,
    input_ids,
    is_hue,
    label_array,
    label_groups,
    put_image,
    resolve,
    same_size,
)

ColorSpace = Literal["native", "rgb", "gray", "hsv", "hsl", "lab", "ycrcb"]
DEFAULT_PERCENTILES = [5.0, 25.0, 75.0, 95.0]


def _resolve(image: ImageInput | None) -> tuple[Any, dict[str, Any] | None]:
    if image is None:
        return None, None
    try:
        return resolve(image), None
    except VisionError as error:
        return None, failure(error)


def _model(value: Any, model: Any) -> Any:
    return value if isinstance(value, model) else model.model_validate(value)


def _channel_stats(values: np.ndarray, names: list[str], space: str, percentiles: list[float]) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    for index, name in enumerate(names):
        plane = values[:, index].astype(np.float64)
        levels = np.percentile(plane, [50.0, *percentiles])
        record: dict[str, Any] = {
            "mean": float(plane.mean()),
            "std": float(plane.std()),
            "minimum": float(plane.min()),
            "maximum": float(plane.max()),
            "median": float(levels[0]),
            "percentiles": {f"p{value:g}": float(level) for value, level in zip(percentiles, levels[1:])},
        }
        if is_hue(space, index):
            # OpenCV 8-bit hue spans 0-179, i.e. two degrees per unit.
            angles = np.deg2rad(plane * 2.0)
            sine, cosine = float(np.sin(angles).mean()), float(np.cos(angles).mean())
            record["circular_mean"] = float(np.rad2deg(np.arctan2(sine, cosine)) % 360.0 / 2.0)
            record["circular_concentration"] = float(np.hypot(sine, cosine))
        stats[name] = record
    return stats


def vision_region_stats(
    image: ImageInput,
    mask: ImageInput | None = None,
    box: Box | None = None,
    labels: ImageInput | None = None,
    color_space: ColorSpace = "native",
    percentiles: list[float] | None = None,
    max_labels: int = 1000,
) -> dict[str, Any]:
    """Compute per-channel statistics over the image, a mask, a box, or each label."""

    source, error = _resolve(image)
    if error:
        return error
    mask_source, error = _resolve(mask)
    if error:
        return error
    label_source, error = _resolve(labels)
    if error:
        return error
    levels = DEFAULT_PERCENTILES if percentiles is None else percentiles
    if any(not 0 <= value <= 100 for value in levels):
        return failure(VisionError("INVALID_ARGUMENT", "percentiles must be between 0 and 100"))
    if max_labels < 1:
        return failure(VisionError("INVALID_ARGUMENT", "max_labels must be positive"))

    def operation() -> OperationOutput:
        array, space = convert_space(source, color_space)
        pixels = array if array.ndim == 3 else array[:, :, None]
        names = channel_names(space, pixels.shape[2])
        height, width = pixels.shape[:2]
        selection = np.ones((height, width), dtype=bool)
        if mask_source is not None:
            same_size(source, mask_source)
            selection &= binary_mask(mask_source.array) > 0
        if box is not None:
            selected_box = _model(box, Box)
            region = np.zeros_like(selection)
            region[selected_box.y : selected_box.y + selected_box.height, selected_box.x : selected_box.x + selected_box.width] = True
            selection &= region
        data: dict[str, Any] = {"color_space": space, "channels": names, "image_pixels": height * width}
        if label_source is None:
            values = pixels[selection]
            data["pixel_count"] = int(values.shape[0])
            data["area_fraction"] = values.shape[0] / (height * width)
            data["statistics"] = _channel_stats(values, names, space, levels) if values.shape[0] else None
        else:
            same_size(source, label_source)
            label_values = np.where(selection, label_array(label_source.array), 0)
            records = []
            for value, ys, xs in label_groups(label_values, max_labels):
                records.append(
                    {
                        "label": value,
                        "pixel_count": int(ys.size),
                        "area_fraction": ys.size / (height * width),
                        "box": box_dict(xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1),
                        "centroid": {"x": float(xs.mean()), "y": float(ys.mean())},
                        "statistics": _channel_stats(pixels[ys, xs], names, space, levels),
                    }
                )
            data["label_count"] = len(records)
            data["labels"] = records
        return OperationOutput(data=data, parameters={"color_space": color_space, "percentiles": levels, "masked": mask_source is not None, "box": box is not None, "labels": label_source is not None})

    inputs = [item for item in (source, mask_source, label_source) if item is not None]
    return execute("vision_region_stats", input_ids(*inputs), operation)


def vision_compare_masks(
    mask_a: ImageInput,
    mask_b: ImageInput,
    return_visualization: bool = False,
) -> dict[str, Any]:
    """Score a candidate mask against a reference mask with IoU, Dice, precision, and recall."""

    first, error = _resolve(mask_a)
    if error:
        return error
    second, error = _resolve(mask_b)
    if error:
        return error

    def operation() -> OperationOutput:
        same_size(first, second)
        candidate = binary_mask(first.array) > 0
        reference = binary_mask(second.array) > 0
        true_positive = int(np.count_nonzero(candidate & reference))
        false_positive = int(np.count_nonzero(candidate & ~reference))
        false_negative = int(np.count_nonzero(~candidate & reference))
        union = true_positive + false_positive + false_negative
        data: dict[str, Any] = {
            "iou": true_positive / union if union else 1.0,
            "dice": 2 * true_positive / (2 * true_positive + false_positive + false_negative) if union else 1.0,
            "precision": true_positive / (true_positive + false_positive) if true_positive + false_positive else 1.0,
            "recall": true_positive / (true_positive + false_negative) if true_positive + false_negative else 1.0,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "mask_a_pixels": int(np.count_nonzero(candidate)),
            "mask_b_pixels": int(np.count_nonzero(reference)),
        }
        images: tuple[Any, ...] = ()
        if return_visualization:
            view = np.zeros((*candidate.shape, 3), dtype=np.uint8)
            view[candidate & reference] = (0, 200, 0)
            view[candidate & ~reference] = (230, 40, 40)
            view[~candidate & reference] = (40, 90, 230)
            images = (put_image(view, color_space="srgb"),)
            data["visualization_colors"] = {"true_positive": "green", "false_positive": "red", "false_negative": "blue"}
        return OperationOutput(images=images, data=data, parameters={"return_visualization": return_visualization})

    return execute("vision_compare_masks", input_ids(first, second), operation)


def vision_line_profile(
    image: ImageInput,
    start: Point,
    end: Point,
    samples: int | None = None,
    interpolation: Literal["nearest", "linear"] = "linear",
    color_space: ColorSpace = "native",
) -> dict[str, Any]:
    """Sample pixel values at evenly spaced positions along a line segment."""

    source, error = _resolve(image)
    if error:
        return error
    first, last = _model(start, Point), _model(end, Point)
    length = float(np.hypot(last.x - first.x, last.y - first.y))
    count = samples if samples is not None else int(np.ceil(length)) + 1
    if count < 2 or count > 10_000:
        return failure(VisionError("INVALID_ARGUMENT", "samples must be between 2 and 10000"))

    def operation() -> OperationOutput:
        array, space = convert_space(source, color_space)
        height, width = array.shape[:2]
        for point in (first, last):
            if not (0 <= point.x <= width - 1 and 0 <= point.y <= height - 1):
                raise VisionError("INVALID_ARGUMENT", f"point ({point.x}, {point.y}) is outside the image")
        xs = np.linspace(first.x, last.x, count, dtype=np.float32)
        ys = np.linspace(first.y, last.y, count, dtype=np.float32)
        if interpolation == "nearest":
            values = array[np.rint(ys).astype(int), np.rint(xs).astype(int)]
        else:
            values = cv2.remap(np.ascontiguousarray(array, dtype=np.float32), xs[None, :], ys[None, :], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
        values = values.reshape(count, -1)
        names = channel_names(space, values.shape[1])
        distances = np.linspace(0.0, length, count)
        records = [{"x": float(x), "y": float(y), "distance": float(distance), "value": [float(item) for item in value]} for x, y, distance, value in zip(xs, ys, distances, values)]
        summary = {name: {"minimum": float(values[:, index].min()), "maximum": float(values[:, index].max()), "mean": float(values[:, index].mean())} for index, name in enumerate(names)}
        return OperationOutput(data={"color_space": space, "channels": names, "length": length, "count": count, "samples": records, "summary": summary}, parameters={"samples": count, "interpolation": interpolation, "color_space": color_space})

    return execute("vision_line_profile", input_ids(source), operation)


def _transform_matrix(matrix: list[list[float]] | None, scale_x: float, scale_y: float, offset_x: float, offset_y: float) -> np.ndarray:
    if matrix is None:
        return np.array([[scale_x, 0.0, offset_x], [0.0, scale_y, offset_y], [0.0, 0.0, 1.0]])
    values = np.asarray(matrix, dtype=np.float64)
    if values.shape == (2, 3):
        return np.vstack([values, [0.0, 0.0, 1.0]])
    if values.shape == (3, 3):
        return values
    raise VisionError("INVALID_ARGUMENT", "matrix must be 2x3 affine or 3x3 homography")


def _apply(transform: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    homogeneous = np.hstack([coordinates, np.ones((len(coordinates), 1))]) @ transform.T
    if np.any(np.isclose(homogeneous[:, 2], 0.0)):
        raise VisionError("INVALID_ARGUMENT", "transform maps a point to infinity")
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def vision_transform_points(
    points: list[Point] | None = None,
    boxes: list[Box] | None = None,
    matrix: list[list[float]] | None = None,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    invert: bool = False,
) -> dict[str, Any]:
    """Map points and boxes through an affine/homography matrix or a scale-then-offset transform."""

    try:
        normalized_points = [_model(point, Point) for point in (points or [])]
        normalized_boxes = [_model(box, Box) for box in (boxes or [])]
    except ValueError as exc:
        return failure(VisionError("INVALID_ARGUMENT", str(exc)))
    if not normalized_points and not normalized_boxes:
        return failure(VisionError("INVALID_ARGUMENT", "points or boxes are required"))

    def operation() -> OperationOutput:
        transform = _transform_matrix(matrix, scale_x, scale_y, offset_x, offset_y)
        if invert:
            try:
                transform = np.linalg.inv(transform)
            except np.linalg.LinAlgError as exc:
                raise VisionError("INVALID_ARGUMENT", "transform is not invertible") from exc
        data: dict[str, Any] = {"matrix": transform.tolist()}
        if normalized_points:
            mapped = _apply(transform, np.asarray([[point.x, point.y] for point in normalized_points], dtype=np.float64))
            data["points"] = [{"x": float(x), "y": float(y)} for x, y in mapped]
        if normalized_boxes:
            records = []
            for box in normalized_boxes:
                corners = np.asarray([[box.x, box.y], [box.x + box.width, box.y], [box.x + box.width, box.y + box.height], [box.x, box.y + box.height]], dtype=np.float64)
                mapped = _apply(transform, corners)
                low, high = mapped.min(axis=0), mapped.max(axis=0)
                records.append({"corners": [{"x": float(x), "y": float(y)} for x, y in mapped], "bounds": {"x": float(low[0]), "y": float(low[1]), "width": float(high[0] - low[0]), "height": float(high[1] - low[1])}})
            data["boxes"] = records
        return OperationOutput(data=data, parameters={"invert": invert, "explicit_matrix": matrix is not None})

    return execute("vision_transform_points", [], operation)


TOOLS = [
    vision_region_stats,
    vision_compare_masks,
    vision_line_profile,
    vision_transform_points,
]
