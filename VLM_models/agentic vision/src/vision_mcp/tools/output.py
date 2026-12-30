"""Annotation, mask visualization, redaction, montage, and image output tools."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from ..errors import VisionError, failure
from ..image_io import encode_image
from ..runtime import CONFIG, STORE
from ..schemas import Box, ImageInput, OutputOptions, Point
from .common import (
    OperationOutput,
    artifact_gray,
    execute,
    input_ids,
    put_image,
    resolve,
    to_rgb,
)


def _resolve(image: ImageInput) -> tuple[Any, dict[str, Any] | None]:
    try:
        return resolve(image), None
    except VisionError as error:
        return None, failure(error)


def _box(value: Box | dict[str, Any]) -> Box:
    return value if isinstance(value, Box) else Box.model_validate(value)


def _point(value: Point | dict[str, Any]) -> Point:
    return value if isinstance(value, Point) else Point.model_validate(value)


def _color(value: list[int] | None, channels: int = 3) -> tuple[int, ...]:
    values = value or [255, 0, 0]
    return tuple(int(item) for item in (values * channels)[:channels])


def _annotation_points(values: list[Point] | list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([[round(point.x), round(point.y)] for point in [_point(value) for value in values]], dtype=np.int32)


def _draw_color(color: tuple[int, ...], array: np.ndarray) -> Any:
    return color[0] if array.ndim == 2 else color


def _put_label(
    result: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, ...],
    scale: float,
    background: tuple[int, ...] | None,
) -> None:
    """Draw text with its baseline at origin, optionally on a filled background box."""

    thickness = max(1, round(scale * 2))
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = min(max(0, origin[0]), max(0, result.shape[1] - width))
    y = min(max(height + 2, origin[1]), result.shape[0] - baseline)
    if background is not None:
        cv2.rectangle(result, (x - 2, y - height - 2), (x + width + 2, y + baseline), _draw_color(background, result), -1)
    cv2.putText(result, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, _draw_color(color, result), thickness, cv2.LINE_AA)


def _contrast(color: tuple[int, ...]) -> tuple[int, ...]:
    luminance = 0.299 * color[0] + 0.587 * color[min(1, len(color) - 1)] + 0.114 * color[min(2, len(color) - 1)]
    value = 0 if luminance > 140 else 255
    return tuple([value] * min(3, len(color)) + list(color[3:]))


def vision_draw_annotations(
    image: ImageInput,
    annotations: list[dict[str, Any]] | None = None,
    thickness: int = 2,
    color: list[int] | None = None,
    regions: list[dict[str, Any]] | None = None,
    label_template: str | None = None,
) -> dict[str, Any]:
    """Draw annotations or measured region boxes and labels on a copy."""

    source, error = _resolve(image)
    if error:
        return error
    if thickness < 1:
        return failure(VisionError("INVALID_ARGUMENT", "thickness must be positive"))

    def operation() -> OperationOutput:
        result = source.array.copy()
        channels = 1 if result.ndim == 2 else result.shape[2]
        combined_annotations = list(annotations or [])
        for index, region in enumerate(regions or [], start=1):
            box = region.get("box")
            if not isinstance(box, dict):
                raise VisionError("INVALID_ARGUMENT", "each region must contain a box")
            annotation: dict[str, Any] = {"type": "box", "box": box}
            if label_template is not None:
                value = region.get("label", region.get("id", index))
                identifier = region.get("id", index)
                annotation["label"] = (
                    label_template.replace("{label}", str(value))
                    .replace("{id}", str(identifier))
                    .replace("{index}", str(index))
                )
            combined_annotations.append(annotation)
        for annotation in combined_annotations:
            kind = annotation.get("type")
            draw_color = _color(annotation.get("color", color), channels)
            ink = _draw_color(draw_color, result)
            line = int(annotation.get("thickness", thickness))
            if line < 1:
                raise VisionError("INVALID_ARGUMENT", "annotation thickness must be positive")
            stroke = -1 if annotation.get("filled", False) else line
            anchor: tuple[int, int] | None = None
            if kind == "box":
                box = _box(annotation.get("box", annotation))
                cv2.rectangle(result, (box.x, box.y), (box.x + box.width, box.y + box.height), ink, stroke)
                anchor = (box.x, box.y - 4)
            elif kind in {"polygon", "contour"}:
                points = _annotation_points(annotation["points"])
                if stroke == -1:
                    cv2.fillPoly(result, [points], ink)
                else:
                    cv2.polylines(result, [points], True, ink, stroke)
                anchor = (int(points[:, 0].min()), int(points[:, 1].min()) - 4)
            elif kind == "point":
                point = _point(annotation.get("point", annotation))
                cv2.circle(result, (round(point.x), round(point.y)), int(annotation.get("radius", 4)), ink, -1)
                anchor = (round(point.x) + 6, round(point.y) - 6)
            elif kind == "line":
                start = _point(annotation["start"])
                end = _point(annotation["end"])
                cv2.line(result, (round(start.x), round(start.y)), (round(end.x), round(end.y)), ink, line)
                anchor = (round(start.x), round(start.y) - 4)
            elif kind == "circle":
                center = _point(annotation["center"])
                radius = int(annotation["radius"])
                cv2.circle(result, (round(center.x), round(center.y)), radius, ink, stroke)
                anchor = (round(center.x) - radius, round(center.y) - radius - 4)
            elif kind == "text":
                point = _point(annotation["origin"])
                background = annotation.get("background")
                _put_label(result, str(annotation.get("text", "")), (round(point.x), round(point.y)), draw_color, float(annotation.get("scale", 0.5)), _color(background, channels) if background is not None else None)
            else:
                raise VisionError("INVALID_ARGUMENT", f"unsupported annotation type: {kind!r}")
            if anchor is not None and annotation.get("label"):
                _put_label(result, str(annotation["label"]), anchor, _contrast(draw_color), float(annotation.get("scale", 0.5)), draw_color)
        artifact = put_image(result, mime_type=source.mime_type, color_space=source.color_space)
        return OperationOutput(images=(artifact,), data={"annotation_count": len(combined_annotations), "region_count": len(regions or [])}, parameters={"thickness": thickness, "region_count": len(regions or [])})

    return execute("vision_draw_annotations", input_ids(source), operation)


def vision_overlay_mask(
    image: ImageInput,
    mask: ImageInput,
    color: list[int] | None = None,
    opacity: float = 0.5,
) -> dict[str, Any]:
    """Blend a binary mask over an image with explicit color and opacity."""

    source, error = _resolve(image)
    if error:
        return error
    mask_source, error = _resolve(mask)
    if error:
        return error
    if not 0 <= opacity <= 1:
        return failure(VisionError("INVALID_ARGUMENT", "opacity must be between 0 and 1"))

    def operation() -> OperationOutput:
        if source.array.shape[:2] != mask_source.array.shape[:2]:
            raise VisionError("INVALID_ARGUMENT", "image and mask dimensions must match")
        result = to_rgb(source.array).astype(np.float32)
        mask_values = np.where(np.asarray(mask_source.array).squeeze() > 0, 1.0, 0.0)[:, :, None]
        overlay = np.zeros_like(result) + np.asarray(_color(color), dtype=np.float32)
        result = (result * (1 - mask_values * opacity) + overlay * mask_values * opacity).clip(0, 255).astype(np.uint8)
        artifact = put_image(result, mime_type=source.mime_type, color_space="srgb")
        return OperationOutput(images=(artifact,), parameters={"opacity": opacity, "color": list(_color(color))})

    return execute("vision_overlay_mask", input_ids(source, mask_source), operation)


def vision_colorize_mask(
    image: ImageInput,
    color_map: Literal["viridis", "jet", "turbo", "hot", "gray"] = "viridis",
) -> dict[str, Any]:
    """Convert a scalar or label image into an RGB visualization."""

    source, error = _resolve(image)
    if error:
        return error

    def operation() -> OperationOutput:
        color_map_code = {
            "viridis": cv2.COLORMAP_VIRIDIS,
            "jet": cv2.COLORMAP_JET,
            "turbo": cv2.COLORMAP_TURBO,
            "hot": cv2.COLORMAP_HOT,
            "gray": cv2.COLORMAP_BONE,
        }[color_map]
        array = np.asarray(source.array)
        if array.ndim == 3:
            array = artifact_gray(source)
        if array.dtype != np.uint8:
            minimum = float(np.min(array))
            maximum = float(np.max(array))
            if maximum > minimum:
                array = ((array - minimum) * 255 / (maximum - minimum)).astype(np.uint8)
            else:
                array = np.zeros_like(array, dtype=np.uint8)
        if color_map == "gray":
            colored = cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
        else:
            colored = cv2.cvtColor(cv2.applyColorMap(array, color_map_code), cv2.COLOR_BGR2RGB)
        artifact = put_image(colored, mime_type="image/png", color_space="srgb")
        return OperationOutput(images=(artifact,), parameters={"color_map": color_map})

    return execute("vision_colorize_mask", input_ids(source), operation, gray_inputs=True)


def vision_redact_regions(
    image: ImageInput,
    boxes: list[Box] | None = None,
    polygons: list[list[Point]] | None = None,
    method: Literal["blur", "pixelate", "fill"] = "blur",
    strength: int = 15,
    fill_color: list[int] | None = None,
) -> dict[str, Any]:
    """Blur, pixelate, or fill explicitly supplied regions."""

    source, error = _resolve(image)
    if error:
        return error
    normalized_boxes = [_box(box) for box in (boxes or [])]
    normalized_polygons = [[_point(point) for point in polygon] for polygon in (polygons or [])]
    if not normalized_boxes and not normalized_polygons:
        return failure(VisionError("INVALID_ARGUMENT", "boxes or polygons are required"))

    def operation() -> OperationOutput:
        result = source.array.copy()
        mask = np.zeros(result.shape[:2], dtype=np.uint8)
        for box in normalized_boxes:
            cv2.rectangle(mask, (box.x, box.y), (box.x + box.width, box.y + box.height), 255, -1)
        for polygon in normalized_polygons:
            if len(polygon) < 3:
                raise VisionError("INVALID_ARGUMENT", "polygons require at least three points")
            cv2.fillPoly(mask, [_annotation_points(polygon)], 255)
        if method == "fill":
            result[mask > 0] = _color(fill_color, 1 if result.ndim == 2 else result.shape[2])[0] if result.ndim == 2 else _color(fill_color, result.shape[2])
        elif method == "blur":
            kernel = strength if strength % 2 else strength + 1
            blurred = cv2.GaussianBlur(result, (kernel, kernel), 0)
            result[mask > 0] = blurred[mask > 0]
        else:
            block = max(2, strength)
            small = cv2.resize(result, (max(1, result.shape[1] // block), max(1, result.shape[0] // block)), interpolation=cv2.INTER_LINEAR)
            pixelated = cv2.resize(small, (result.shape[1], result.shape[0]), interpolation=cv2.INTER_NEAREST)
            result[mask > 0] = pixelated[mask > 0]
        artifact = put_image(result, mime_type=source.mime_type, color_space=source.color_space)
        return OperationOutput(
            images=(artifact,),
            data={
                "redacted_regions": len(normalized_boxes) + len(normalized_polygons),
                "redacted_pixels": int(np.count_nonzero(mask)),
            },
            parameters={"method": method, "strength": strength},
        )

    return execute("vision_redact_regions", input_ids(source), operation)


def vision_make_montage(
    images: list[ImageInput],
    labels: list[str] | None = None,
    columns: int = 2,
    cell_width: int = 256,
    cell_height: int = 256,
    gap: int = 8,
) -> dict[str, Any]:
    """Build a labeled grid for inspecting several image artifacts."""

    try:
        sources = [resolve(image) for image in images]
    except VisionError as error:
        return failure(error)
    if not sources or columns < 1 or cell_width < 1 or cell_height < 1:
        return failure(VisionError("INVALID_ARGUMENT", "montage dimensions and images are invalid"))
    if labels is not None and len(labels) != len(sources):
        return failure(VisionError("INVALID_ARGUMENT", "labels must match image count"))

    def operation() -> OperationOutput:
        rows = int(np.ceil(len(sources) / columns))
        output_width = columns * cell_width + max(0, columns - 1) * gap
        output_height = rows * cell_height + max(0, rows - 1) * gap
        if output_width * output_height > CONFIG.max_pixels:
            raise VisionError(
                "LIMIT_EXCEEDED",
                "montage output exceeds the configured pixel limit",
                details={"width": output_width, "height": output_height, "max_pixels": CONFIG.max_pixels},
            )
        result = np.full(
            (
                output_height,
                output_width,
                3,
            ),
            245,
            dtype=np.uint8,
        )
        placements = []
        for index, source in enumerate(sources):
            row, column = divmod(index, columns)
            x, y = column * (cell_width + gap), row * (cell_height + gap)
            source_array = to_rgb(source.array)
            source_height, source_width = source_array.shape[:2]
            scale = min(cell_width / source_width, cell_height / source_height)
            resized_width = max(1, round(source_width * scale))
            resized_height = max(1, round(source_height * scale))
            resized = cv2.resize(source_array, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
            offset_x = (cell_width - resized_width) // 2
            offset_y = (cell_height - resized_height) // 2
            result[y + offset_y : y + offset_y + resized_height, x + offset_x : x + offset_x + resized_width] = resized
            if labels:
                cv2.putText(result, labels[index], (x + 5, y + min(cell_height - 5, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                cv2.putText(result, labels[index], (x + 5, y + min(cell_height - 5, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            placements.append(
                {
                    "image_id": source.image_id,
                    "x": x + offset_x,
                    "y": y + offset_y,
                    "width": resized_width,
                    "height": resized_height,
                    "scale": scale,
                    "cell": {"x": x, "y": y, "width": cell_width, "height": cell_height},
                }
            )
        artifact = put_image(result, mime_type="image/png", color_space="srgb")
        return OperationOutput(images=(artifact,), data={"placements": placements}, parameters={"columns": columns, "cell_width": cell_width, "cell_height": cell_height, "gap": gap})

    return execute("vision_make_montage", input_ids(*sources), operation)


def vision_save_image(
    image: ImageInput,
    output_path: str | None = None,
    output: OutputOptions | None = None,
) -> dict[str, Any]:
    """Encode an image and optionally write it beneath an allowed output root."""

    source, error = _resolve(image)
    if error:
        return error
    options = output if isinstance(output, OutputOptions) else OutputOptions.model_validate(output or {})

    def operation() -> OperationOutput:
        encoded = encode_image(source.array, format_name=options.format, quality=options.quality)
        if len(encoded) > CONFIG.max_output_bytes:
            raise VisionError("LIMIT_EXCEEDED", "encoded image exceeds the configured output limit")
        path_data: dict[str, Any] = {"mime_type": f"image/{options.format}", "bytes": len(encoded)}
        if output_path is not None:
            target = Path(output_path).expanduser().resolve()
            if not any(target.is_relative_to(root) for root in CONFIG.allowed_output_roots):
                raise VisionError("PERMISSION_DENIED", "output path is outside the configured output roots")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(encoded)
            path_data["path"] = str(target)
        else:
            if len(encoded) <= CONFIG.max_inline_bytes:
                path_data["base64"] = base64.b64encode(encoded).decode("ascii")
            else:
                resource = STORE.put(
                    source.array,
                    mime_type=f"image/{options.format}",
                    color_space=source.color_space,
                )
                path_data["image_id"] = resource.image_id
                path_data["resource_uri"] = f"vision://image/{resource.image_id}"
                return OperationOutput(
                    images=(resource,),
                    data=path_data,
                    warnings=[
                        {
                            "code": "INLINE_PAYLOAD_OMITTED",
                            "message": "Encoded data exceeded the inline response limit; use the returned resource URI.",
                            "details": {"bytes": len(encoded), "max_inline_bytes": CONFIG.max_inline_bytes},
                        }
                    ],
                    parameters={"format": options.format, "quality": options.quality, "output_path": output_path},
                )
        return OperationOutput(data=path_data, parameters={"format": options.format, "quality": options.quality, "output_path": output_path})

    return execute("vision_save_image", input_ids(source), operation)


TOOLS = [
    vision_draw_annotations,
    vision_overlay_mask,
    vision_colorize_mask,
    vision_redact_regions,
    vision_make_montage,
    vision_save_image,
]