"""Geometric image transformations and color-space conversion tools."""

from __future__ import annotations

from typing import Any, Literal

import cv2
import numpy as np

from ..errors import VisionError, failure
from ..runtime import STORE
from ..schemas import Box, ImageInput, OutputOptions, Point
from .common import OperationOutput, execute, input_ids, put_image, resolve, to_rgb

INTERPOLATIONS = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "area": cv2.INTER_AREA,
    "cubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}


def _image_error(error: VisionError) -> dict[str, Any]:
    return failure(error)


def _box(value: Box | dict[str, Any]) -> Box:
    return value if isinstance(value, Box) else Box.model_validate(value)


def _point(value: Point | dict[str, Any]) -> Point:
    return value if isinstance(value, Point) else Point.model_validate(value)


def _points(values: list[Point] | list[dict[str, Any]]) -> list[Point]:
    return [_point(value) for value in values]


def _border_value(array: np.ndarray, color: list[int] | None) -> int | tuple[int, ...]:
    if color is None:
        return 0 if array.ndim == 2 else tuple(0 for _ in range(array.shape[2]))
    if array.ndim == 2:
        return int(color[0])
    return tuple(int(value) for value in color[: array.shape[2]])


def _resolve(image: ImageInput) -> tuple[Any, dict[str, Any] | None]:
    try:
        return resolve(image), None
    except VisionError as error:
        return None, _image_error(error)


def vision_resize(
    image: ImageInput,
    width: int,
    height: int,
    fit: Literal["stretch", "contain", "cover"] = "stretch",
    interpolation: Literal["nearest", "linear", "area", "cubic", "lanczos"] = "area",
    output: OutputOptions | None = None,
) -> dict[str, Any]:
    """Resize an image with explicit fit and interpolation behavior."""

    source, error = _resolve(image)
    if error:
        return error
    if width < 1 or height < 1:
        return _image_error(VisionError("INVALID_ARGUMENT", "width and height must be positive"))

    def operation() -> OperationOutput:
        array = source.array
        source_height, source_width = array.shape[:2]
        if fit == "stretch":
            result = cv2.resize(array, (width, height), interpolation=INTERPOLATIONS[interpolation])
            transform = {"scale_x": width / source_width, "scale_y": height / source_height, "offset_x": 0, "offset_y": 0}
        else:
            scale = max(width / source_width, height / source_height) if fit == "cover" else min(width / source_width, height / source_height)
            resized_width = max(1, round(source_width * scale))
            resized_height = max(1, round(source_height * scale))
            resized = cv2.resize(array, (resized_width, resized_height), interpolation=INTERPOLATIONS[interpolation])
            if fit == "contain":
                result = np.full((height, width, *array.shape[2:]), 0, dtype=array.dtype) if array.ndim == 3 else np.zeros((height, width), dtype=array.dtype)
                offset_x = (width - resized_width) // 2
                offset_y = (height - resized_height) // 2
                result[offset_y : offset_y + resized_height, offset_x : offset_x + resized_width] = resized
            else:
                offset_x = (resized_width - width) // 2
                offset_y = (resized_height - height) // 2
                result = resized[offset_y : offset_y + height, offset_x : offset_x + width]
            transform = {"scale_x": scale, "scale_y": scale, "offset_x": offset_x, "offset_y": offset_y, "fit": fit}
        artifact = put_image(result, mime_type=f"image/{(output or OutputOptions()).format}", color_space=source.color_space)
        return OperationOutput(images=(artifact,), data={"transform": transform, "width": width, "height": height}, parameters={"width": width, "height": height, "fit": fit, "interpolation": interpolation})

    return execute("vision_resize", input_ids(source), operation)


def vision_crop(
    image: ImageInput,
    box: Box | None = None,
    polygon: list[Point] | None = None,
    background: list[int] | None = None,
    output: OutputOptions | None = None,
) -> dict[str, Any]:
    """Extract a rectangular or polygonal image region."""

    source, error = _resolve(image)
    if error:
        return error
    if (box is None) == (polygon is None):
        return _image_error(VisionError("INVALID_ARGUMENT", "provide exactly one of box or polygon"))

    def operation() -> OperationOutput:
        source_array = source.array
        height, width = source_array.shape[:2]
        if box is not None:
            selected = _box(box)
            x_end = min(width, selected.x + selected.width)
            y_end = min(height, selected.y + selected.height)
            if selected.x >= x_end or selected.y >= y_end:
                raise VisionError("INVALID_ARGUMENT", "crop box does not intersect the image")
            result = source_array[selected.y:y_end, selected.x:x_end].copy()
            crop_box = {"x": selected.x, "y": selected.y, "width": x_end - selected.x, "height": y_end - selected.y}
        else:
            points = _points(polygon or [])
            if len(points) < 3:
                raise VisionError("INVALID_ARGUMENT", "polygon requires at least three points")
            coordinates = np.array([[round(point.x), round(point.y)] for point in points], dtype=np.int32)
            x, y, crop_width, crop_height = cv2.boundingRect(coordinates)
            x_end = min(width, x + crop_width)
            y_end = min(height, y + crop_height)
            if x >= x_end or y >= y_end:
                raise VisionError("INVALID_ARGUMENT", "crop polygon does not intersect the image")
            result = source_array[y:y_end, x:x_end].copy()
            mask = np.zeros(result.shape[:2], dtype=np.uint8)
            shifted = coordinates - np.array([x, y])
            cv2.fillPoly(mask, [shifted], 255)
            fill = _border_value(result, background)
            result[mask == 0] = fill
            crop_box = {"x": x, "y": y, "width": x_end - x, "height": y_end - y}
        artifact = put_image(result, mime_type=f"image/{(output or OutputOptions()).format}", color_space=source.color_space)
        return OperationOutput(images=(artifact,), data={"box": crop_box}, parameters={"box": crop_box})

    return execute("vision_crop", input_ids(source), operation)


def vision_pad(
    image: ImageInput,
    top: int = 0,
    bottom: int = 0,
    left: int = 0,
    right: int = 0,
    mode: Literal["constant", "reflect", "replicate", "wrap"] = "constant",
    color: list[int] | None = None,
) -> dict[str, Any]:
    """Add a constant or reflected border around an image."""

    source, error = _resolve(image)
    if error:
        return error
    if min(top, bottom, left, right) < 0:
        return _image_error(VisionError("INVALID_ARGUMENT", "padding values cannot be negative"))

    def operation() -> OperationOutput:
        border_mode = {"constant": cv2.BORDER_CONSTANT, "reflect": cv2.BORDER_REFLECT, "replicate": cv2.BORDER_REPLICATE, "wrap": cv2.BORDER_WRAP}[mode]
        kwargs: dict[str, Any] = {}
        if mode == "constant":
            kwargs["value"] = _border_value(source.array, color)
        result = cv2.copyMakeBorder(source.array, top, bottom, left, right, border_mode, **kwargs)
        artifact = put_image(result, mime_type=source.mime_type, color_space=source.color_space)
        return OperationOutput(images=(artifact,), data={"width": int(result.shape[1]), "height": int(result.shape[0]), "offset": {"x": left, "y": top}}, parameters={"top": top, "bottom": bottom, "left": left, "right": right, "mode": mode})

    return execute("vision_pad", input_ids(source), operation)


def vision_rotate(
    image: ImageInput,
    angle: float,
    expand: bool = True,
    interpolation: Literal["nearest", "linear", "area", "cubic", "lanczos"] = "linear",
    background: list[int] | None = None,
) -> dict[str, Any]:
    """Rotate an image by degrees counter-clockwise."""

    source, error = _resolve(image)
    if error:
        return error

    def operation() -> OperationOutput:
        height, width = source.array.shape[:2]
        center = (width / 2.0, height / 2.0)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        if expand:
            cosine = abs(matrix[0, 0])
            sine = abs(matrix[0, 1])
            new_width = int((height * sine) + (width * cosine))
            new_height = int((height * cosine) + (width * sine))
            matrix[0, 2] += (new_width / 2) - center[0]
            matrix[1, 2] += (new_height / 2) - center[1]
        else:
            new_width, new_height = width, height
        result = cv2.warpAffine(source.array, matrix, (new_width, new_height), flags=INTERPOLATIONS[interpolation], borderMode=cv2.BORDER_CONSTANT, borderValue=_border_value(source.array, background))
        artifact = put_image(result, mime_type=source.mime_type, color_space=source.color_space)
        return OperationOutput(images=(artifact,), data={"width": new_width, "height": new_height, "transform": matrix.tolist()}, parameters={"angle": angle, "expand": expand, "interpolation": interpolation})

    return execute("vision_rotate", input_ids(source), operation)


def vision_flip(image: ImageInput, direction: Literal["horizontal", "vertical", "both"] = "horizontal") -> dict[str, Any]:
    """Flip an image horizontally, vertically, or in both axes."""

    source, error = _resolve(image)
    if error:
        return error
    code = {"horizontal": 1, "vertical": 0, "both": -1}[direction]
    return execute(
        "vision_flip",
        input_ids(source),
        lambda: OperationOutput(images=(put_image(cv2.flip(source.array, code), mime_type=source.mime_type, color_space=source.color_space),), parameters={"direction": direction}),
    )


def vision_translate(
    image: ImageInput,
    x: float,
    y: float,
    background: list[int] | None = None,
) -> dict[str, Any]:
    """Translate an image by pixel offsets without changing its dimensions."""

    source, error = _resolve(image)
    if error:
        return error

    def operation() -> OperationOutput:
        matrix = np.array([[1.0, 0.0, x], [0.0, 1.0, y]], dtype=np.float32)
        height, width = source.array.shape[:2]
        result = cv2.warpAffine(source.array, matrix, (width, height), borderMode=cv2.BORDER_CONSTANT, borderValue=_border_value(source.array, background))
        artifact = put_image(result, mime_type=source.mime_type, color_space=source.color_space)
        return OperationOutput(images=(artifact,), data={"transform": matrix.tolist()}, parameters={"x": x, "y": y})

    return execute("vision_translate", input_ids(source), operation)


def vision_affine_transform(
    image: ImageInput,
    matrix: list[list[float]],
    width: int | None = None,
    height: int | None = None,
    background: list[int] | None = None,
) -> dict[str, Any]:
    """Apply a two-by-three affine transform."""

    source, error = _resolve(image)
    if error:
        return error
    if len(matrix) != 2 or any(len(row) != 3 for row in matrix):
        return _image_error(VisionError("INVALID_ARGUMENT", "affine matrix must be 2 by 3"))

    def operation() -> OperationOutput:
        output_width = width or source.array.shape[1]
        output_height = height or source.array.shape[0]
        transform = np.asarray(matrix, dtype=np.float32)
        result = cv2.warpAffine(source.array, transform, (output_width, output_height), borderMode=cv2.BORDER_CONSTANT, borderValue=_border_value(source.array, background))
        artifact = put_image(result, mime_type=source.mime_type, color_space=source.color_space)
        return OperationOutput(images=(artifact,), data={"width": output_width, "height": output_height, "transform": transform.tolist()}, parameters={"matrix": matrix, "width": output_width, "height": output_height})

    return execute("vision_affine_transform", input_ids(source), operation)


def vision_perspective_warp(
    image: ImageInput,
    matrix: list[list[float]] | None = None,
    source_points: list[Point] | None = None,
    destination_points: list[Point] | None = None,
    width: int | None = None,
    height: int | None = None,
    background: list[int] | None = None,
) -> dict[str, Any]:
    """Apply a homography matrix or a four-point perspective mapping."""

    source, error = _resolve(image)
    if error:
        return error
    if matrix is None and (source_points is None or destination_points is None):
        return _image_error(VisionError("INVALID_ARGUMENT", "matrix or source and destination points are required"))
    if matrix is not None and (len(matrix) != 3 or any(len(row) != 3 for row in matrix)):
        return _image_error(VisionError("INVALID_ARGUMENT", "perspective matrix must be 3 by 3"))

    def operation() -> OperationOutput:
        transform: Any
        if matrix is not None:
            transform = np.asarray(matrix, dtype=np.float32)
        else:
            source_values = np.asarray([[point.x, point.y] for point in _points(source_points or [])], dtype=np.float32)
            destination_values = np.asarray([[point.x, point.y] for point in _points(destination_points or [])], dtype=np.float32)
            if source_values.shape != (4, 2) or destination_values.shape != (4, 2):
                raise VisionError("INVALID_ARGUMENT", "perspective point lists must contain four points")
            transform = cv2.getPerspectiveTransform(source_values, destination_values)
        output_width = width or source.array.shape[1]
        output_height = height or source.array.shape[0]
        result = cv2.warpPerspective(source.array, transform, (output_width, output_height), borderMode=cv2.BORDER_CONSTANT, borderValue=_border_value(source.array, background))
        artifact = put_image(result, mime_type=source.mime_type, color_space=source.color_space)
        return OperationOutput(images=(artifact,), data={"width": output_width, "height": output_height, "transform": transform.tolist()}, parameters={"width": output_width, "height": output_height})

    return execute("vision_perspective_warp", input_ids(source), operation)


def vision_stack_images(
    images: list[ImageInput],
    direction: Literal["horizontal", "vertical", "grid"] = "horizontal",
    columns: int | None = None,
    gap: int = 0,
    background: list[int] | None = None,
) -> dict[str, Any]:
    """Concatenate images in a row, column, or grid without mutating inputs."""

    try:
        sources = [resolve(image) for image in images]
    except VisionError as error:
        return _image_error(error)
    if not sources:
        return _image_error(VisionError("INVALID_ARGUMENT", "at least one image is required"))
    if gap < 0:
        return _image_error(VisionError("INVALID_ARGUMENT", "gap cannot be negative"))

    def operation() -> OperationOutput:
        rgb_images = [to_rgb(source.array) for source in sources]
        background_value = np.asarray(background[:3] if background is not None else [0, 0, 0], dtype=rgb_images[0].dtype)
        if direction == "horizontal":
            target_height = max(array.shape[0] for array in rgb_images)
            total_width = sum(array.shape[1] for array in rgb_images) + gap * (len(rgb_images) - 1)
            if target_height * total_width > STORE.config.max_pixels:
                raise VisionError("LIMIT_EXCEEDED", "stacked output exceeds the configured pixel limit")
            result = np.empty((target_height, total_width, 3), dtype=rgb_images[0].dtype)
            result[...] = background_value
            placements: list[dict[str, int]] = []
            cursor = 0
            for array in rgb_images:
                result[: array.shape[0], cursor : cursor + array.shape[1]] = array
                placements.append({"x": cursor, "y": 0, "width": array.shape[1], "height": array.shape[0]})
                cursor += array.shape[1] + gap
        elif direction == "vertical":
            target_width = max(array.shape[1] for array in rgb_images)
            total_height = sum(array.shape[0] for array in rgb_images) + gap * (len(rgb_images) - 1)
            if total_height * target_width > STORE.config.max_pixels:
                raise VisionError("LIMIT_EXCEEDED", "stacked output exceeds the configured pixel limit")
            result = np.empty((total_height, target_width, 3), dtype=rgb_images[0].dtype)
            result[...] = background_value
            placements = []
            cursor = 0
            for array in rgb_images:
                result[cursor : cursor + array.shape[0], : array.shape[1]] = array
                placements.append({"x": 0, "y": cursor, "width": array.shape[1], "height": array.shape[0]})
                cursor += array.shape[0] + gap
        else:
            grid_columns = columns or int(np.ceil(np.sqrt(len(rgb_images))))
            if grid_columns < 1:
                raise VisionError("INVALID_ARGUMENT", "columns must be positive")
            grid_rows = int(np.ceil(len(rgb_images) / grid_columns))
            cell_width = max(array.shape[1] for array in rgb_images)
            cell_height = max(array.shape[0] for array in rgb_images)
            output_width = grid_columns * cell_width + gap * (grid_columns - 1)
            output_height = grid_rows * cell_height + gap * (grid_rows - 1)
            if output_width * output_height > STORE.config.max_pixels:
                raise VisionError("LIMIT_EXCEEDED", "stacked output exceeds the configured pixel limit")
            result = np.empty((output_height, output_width, 3), dtype=rgb_images[0].dtype)
            result[...] = background_value
            placements = []
            for index, array in enumerate(rgb_images):
                row, column = divmod(index, grid_columns)
                x, y = column * (cell_width + gap), row * (cell_height + gap)
                result[y : y + array.shape[0], x : x + array.shape[1]] = array
                placements.append({"x": x, "y": y, "width": array.shape[1], "height": array.shape[0]})
        artifact = put_image(result, mime_type="image/png", color_space="srgb")
        return OperationOutput(images=(artifact,), data={"placements": placements}, parameters={"direction": direction, "columns": columns, "gap": gap})

    return execute("vision_stack_images", input_ids(*sources), operation)


def vision_tile_image(
    image: ImageInput,
    tile_width: int,
    tile_height: int,
    overlap: int = 0,
    include_partial: bool = True,
) -> dict[str, Any]:
    """Split an image into overlapping tiles and return each tile as an artifact."""

    source, error = _resolve(image)
    if error:
        return error
    if tile_width < 1 or tile_height < 1 or overlap < 0 or overlap >= min(tile_width, tile_height):
        return _image_error(VisionError("INVALID_ARGUMENT", "invalid tile dimensions or overlap"))

    def operation() -> OperationOutput:
        height, width = source.array.shape[:2]
        step_x, step_y = tile_width - overlap, tile_height - overlap
        x_starts = list(range(0, max(width - tile_width + 1, 1), step_x))
        y_starts = list(range(0, max(height - tile_height + 1, 1), step_y))
        if include_partial:
            if x_starts[-1] + tile_width < width:
                x_starts.append(width - tile_width if width >= tile_width else 0)
            if y_starts[-1] + tile_height < height:
                y_starts.append(height - tile_height if height >= tile_height else 0)
        positions = [
            (x, y)
            for y in sorted(set(y_starts))
            for x in sorted(set(x_starts))
            if include_partial or (x + tile_width <= width and y + tile_height <= height)
        ]
        STORE.ensure_capacity(len(positions))
        artifacts = []
        tiles = []
        for x, y in positions:
                x_end, y_end = min(width, x + tile_width), min(height, y + tile_height)
                if not include_partial and (x_end - x < tile_width or y_end - y < tile_height):
                    continue
                artifact = put_image(source.array[y:y_end, x:x_end], mime_type=source.mime_type, color_space=source.color_space)
                artifacts.append(artifact)
                tiles.append({"image_id": artifact.image_id, "box": {"x": x, "y": y, "width": x_end - x, "height": y_end - y}})
        return OperationOutput(images=tuple(artifacts), data={"tiles": tiles}, parameters={"tile_width": tile_width, "tile_height": tile_height, "overlap": overlap, "include_partial": include_partial})

    return execute("vision_tile_image", input_ids(source), operation)


def vision_extract_patches(
    image: ImageInput,
    boxes: list[Box] | None = None,
    patch_width: int | None = None,
    patch_height: int | None = None,
    stride: int | None = None,
) -> dict[str, Any]:
    """Extract explicit boxes or a deterministic sliding-window patch set."""

    source, error = _resolve(image)
    if error:
        return error
    normalized_boxes = [_box(value) for value in (boxes or [])]
    if not normalized_boxes and (patch_width is None or patch_height is None):
        return _image_error(VisionError("INVALID_ARGUMENT", "boxes or patch dimensions are required"))

    def operation() -> OperationOutput:
        height, width = source.array.shape[:2]
        selected = normalized_boxes
        if not selected:
            assert patch_width is not None and patch_height is not None
            step = stride or min(patch_width, patch_height)
            if step < 1:
                raise VisionError("INVALID_ARGUMENT", "stride must be positive")
            selected = [
                Box(x=x, y=y, width=min(patch_width, width - x), height=min(patch_height, height - y))
                for y in range(0, height, step)
                for x in range(0, width, step)
                if x < width and y < height
            ]
        STORE.ensure_capacity(len(selected))
        artifacts = []
        patches = []
        for selected_box in selected:
            x_end, y_end = min(width, selected_box.x + selected_box.width), min(height, selected_box.y + selected_box.height)
            if selected_box.x >= x_end or selected_box.y >= y_end:
                raise VisionError("INVALID_ARGUMENT", "patch box does not intersect the image")
            artifact = put_image(source.array[selected_box.y:y_end, selected_box.x:x_end], mime_type=source.mime_type, color_space=source.color_space)
            artifacts.append(artifact)
            patches.append({"image_id": artifact.image_id, "box": {"x": selected_box.x, "y": selected_box.y, "width": x_end - selected_box.x, "height": y_end - selected_box.y}})
        return OperationOutput(images=tuple(artifacts), data={"patches": patches}, parameters={"count": len(patches)})

    return execute("vision_extract_patches", input_ids(source), operation)


def vision_convert_color(
    image: ImageInput,
    mode: Literal["rgb", "rgba", "gray", "hsv", "hsl", "lab", "ycrcb"],
) -> dict[str, Any]:
    """Convert between common RGB, grayscale, and OpenCV color spaces."""

    source, error = _resolve(image)
    if error:
        return error

    def operation() -> OperationOutput:
        array = source.array
        if mode == "gray":
            result = cv2.cvtColor(to_rgb(array), cv2.COLOR_RGB2GRAY)
            color_space = "gray"
        elif mode == "rgb":
            result = to_rgb(array)
            color_space = "srgb"
        elif mode == "rgba":
            rgb = to_rgb(array)
            result = cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA)
            color_space = "srgb"
        else:
            rgb = to_rgb(array)
            conversions = {"hsv": cv2.COLOR_RGB2HSV, "hsl": cv2.COLOR_RGB2HLS, "lab": cv2.COLOR_RGB2LAB, "ycrcb": cv2.COLOR_RGB2YCrCb}
            result = cv2.cvtColor(rgb, conversions[mode])
            color_space = mode
        artifact = put_image(result, mime_type="image/png", color_space=color_space)
        return OperationOutput(images=(artifact,), data={"color_space": color_space, "channels": 1 if result.ndim == 2 else result.shape[2]}, parameters={"mode": mode})

    return execute("vision_convert_color", input_ids(source), operation)


TOOLS = [
    vision_resize,
    vision_crop,
    vision_pad,
    vision_rotate,
    vision_flip,
    vision_translate,
    vision_affine_transform,
    vision_perspective_warp,
    vision_stack_images,
    vision_tile_image,
    vision_extract_patches,
    vision_convert_color,
]