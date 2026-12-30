"""Classical masks, shapes, connected regions, and measurements."""

from __future__ import annotations

from typing import Any, Literal

import cv2
import numpy as np

from ..errors import VisionError, failure
from ..schemas import ImageInput, RegionFilters
from .common import (
    OperationOutput,
    binary_mask,
    execute,
    input_ids,
    label_array,
    label_groups,
    put_image,
    resolve,
    to_gray,
)


def _resolve(image: ImageInput) -> tuple[Any, dict[str, Any] | None]:
    try:
        return resolve(image), None
    except VisionError as error:
        return None, failure(error)


def _mask(array: np.ndarray) -> np.ndarray:
    gray = to_gray(array)
    return np.where(gray > 0, 255, 0).astype(np.uint8)


def _box(x: int, y: int, width: int, height: int) -> dict[str, int]:
    return {"x": int(x), "y": int(y), "width": int(width), "height": int(height)}


def _components(mask: np.ndarray, connectivity: int) -> list[dict[str, Any]]:
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=connectivity)
    components = []
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        components.append({"label": label, "area": int(area), "box": _box(x, y, width, height), "centroid": {"x": float(centroids[label][0]), "y": float(centroids[label][1])}})
    return components


def vision_connected_components(
    image: ImageInput,
    connectivity: Literal[4, 8] = 8,
    min_area: int = 1,
    max_area: int | None = None,
    return_label_image: bool = False,
) -> dict[str, Any]:
    """Label connected regions in a binary or nonzero mask."""

    source, error = _resolve(image)
    if error:
        return error
    if min_area < 0 or (max_area is not None and max_area < min_area):
        return failure(VisionError("INVALID_ARGUMENT", "component area limits are invalid"))

    def operation() -> OperationOutput:
        binary = _mask(source.array)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=connectivity)
        selected = []
        filtered_labels = np.zeros_like(labels, dtype=np.uint16)
        next_label = 1
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < min_area or (max_area is not None and area > max_area):
                continue
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            width = int(stats[label, cv2.CC_STAT_WIDTH])
            height = int(stats[label, cv2.CC_STAT_HEIGHT])
            filtered_labels[labels == label] = next_label
            selected.append({"label": next_label, "area": area, "box": _box(x, y, width, height), "centroid": {"x": float(centroids[label][0]), "y": float(centroids[label][1])}})
            next_label += 1
        images = (put_image(filtered_labels, mime_type="image/png", color_space="gray"),) if return_label_image else ()
        return OperationOutput(images=images, data={"count": len(selected), "components": selected}, parameters={"connectivity": connectivity, "min_area": min_area, "max_area": max_area, "return_label_image": return_label_image})

    return execute("vision_connected_components", input_ids(source), operation)


def vision_find_contours(
    image: ImageInput,
    retrieval: Literal["external", "list", "ccomp", "tree"] = "external",
    approximation: Literal["simple", "none"] = "simple",
    min_area: float = 0.0,
    max_contours: int = 1000,
    max_points_per_contour: int = 10_000,
) -> dict[str, Any]:
    """Trace boundaries and report contour geometry."""

    source, error = _resolve(image)
    if error:
        return error
    if min_area < 0 or max_contours < 1 or max_points_per_contour < 1:
        return failure(VisionError("INVALID_ARGUMENT", "contour limits must be non-negative and positive"))

    def operation() -> OperationOutput:
        retrieval_mode = {"external": cv2.RETR_EXTERNAL, "list": cv2.RETR_LIST, "ccomp": cv2.RETR_CCOMP, "tree": cv2.RETR_TREE}[retrieval]
        approximation_mode = cv2.CHAIN_APPROX_SIMPLE if approximation == "simple" else cv2.CHAIN_APPROX_NONE
        contours, hierarchy = cv2.findContours(_mask(source.array), retrieval_mode, approximation_mode)
        records = []
        warnings: list[dict[str, Any]] = []
        selected_contours = [
            (index, contour)
            for index, contour in enumerate(contours)
            if cv2.contourArea(contour) >= min_area
        ]
        if len(selected_contours) > max_contours:
            warnings.append(
                {
                    "code": "CONTOUR_LIMIT_APPLIED",
                    "message": "Only the first max_contours contours were returned.",
                    "details": {"available": len(selected_contours), "returned": max_contours},
                }
            )
            selected_contours = selected_contours[:max_contours]
        for index, contour in selected_contours:
            area = float(cv2.contourArea(contour))
            perimeter = float(cv2.arcLength(contour, True))
            x, y, width, height = cv2.boundingRect(contour)
            point_count = len(contour)
            limited_contour = contour
            if point_count > max_points_per_contour:
                epsilon = max(0.5, perimeter / max_points_per_contour)
                limited_contour = cv2.approxPolyDP(contour, epsilon, True)
                if len(limited_contour) > max_points_per_contour:
                    indices = np.linspace(0, len(limited_contour) - 1, max_points_per_contour, dtype=int)
                    limited_contour = limited_contour[indices]
                warnings.append(
                    {
                        "code": "CONTOUR_POINT_LIMIT_APPLIED",
                        "message": "A contour was simplified to the configured point limit.",
                        "details": {"index": index, "original_points": point_count, "returned_points": len(limited_contour)},
                    }
                )
            points = [{"x": int(point[0][0]), "y": int(point[0][1])} for point in limited_contour]
            parent = int(hierarchy[0][index][3]) if hierarchy is not None else -1
            records.append({"index": index, "area": area, "perimeter": perimeter, "box": _box(x, y, width, height), "point_count": point_count, "points": points, "parent": parent})
        return OperationOutput(data={"count": len(records), "contours": records}, warnings=warnings, parameters={"retrieval": retrieval, "approximation": approximation, "min_area": min_area, "max_contours": max_contours, "max_points_per_contour": max_points_per_contour})

    return execute("vision_find_contours", input_ids(source), operation)


def vision_detect_lines(
    image: ImageInput,
    method: Literal["probabilistic", "standard"] = "probabilistic",
    threshold: int = 50,
    min_line_length: float = 30.0,
    max_line_gap: float = 10.0,
    max_lines: int = 100,
) -> dict[str, Any]:
    """Detect straight lines with probabilistic or standard Hough voting."""

    source, error = _resolve(image)
    if error:
        return error
    if threshold < 1 or max_lines < 1:
        return failure(VisionError("INVALID_ARGUMENT", "threshold and max_lines must be positive"))

    def operation() -> OperationOutput:
        edge_image = _mask(source.array)
        records: list[dict[str, Any]] = []
        if method == "probabilistic":
            detected = cv2.HoughLinesP(edge_image, 1, np.pi / 180, threshold=threshold, minLineLength=min_line_length, maxLineGap=max_line_gap)
            for line in (detected[:max_lines] if detected is not None else []):
                x1, y1, x2, y2 = [int(value) for value in np.asarray(line).reshape(-1)[:4]]
                length = float(np.hypot(x2 - x1, y2 - y1))
                records.append({"start": {"x": x1, "y": y1}, "end": {"x": x2, "y": y2}, "length": length, "angle_degrees": float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))})
        else:
            detected = cv2.HoughLines(edge_image, 1, np.pi / 180, threshold)
            _height, width = edge_image.shape[:2]
            for line in (detected[:max_lines] if detected is not None else []):
                rho, theta = [float(value) for value in line[0]]
                cosine, sine = np.cos(theta), np.sin(theta)
                x0, y0 = cosine * rho, sine * rho
                start = {"x": round(x0 + width * (-sine)), "y": round(y0 + width * cosine)}
                end = {"x": round(x0 - width * (-sine)), "y": round(y0 - width * cosine)}
                records.append({"rho": rho, "theta_degrees": float(np.degrees(theta)), "start": start, "end": end})
        return OperationOutput(data={"count": len(records), "lines": records}, parameters={"method": method, "threshold": threshold, "min_line_length": min_line_length, "max_line_gap": max_line_gap, "max_lines": max_lines})

    return execute("vision_detect_lines", input_ids(source), operation)


def vision_detect_circles(
    image: ImageInput,
    dp: float = 1.2,
    min_distance: float = 20.0,
    param1: float = 100.0,
    param2: float = 30.0,
    min_radius: int = 0,
    max_radius: int = 0,
    max_circles: int = 100,
) -> dict[str, Any]:
    """Detect circular shapes with the Hough circle transform."""

    source, error = _resolve(image)
    if error:
        return error

    def operation() -> OperationOutput:
        gray = cv2.medianBlur(_mask(source.array), 5)
        detected = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp, min_distance, param1=param1, param2=param2, minRadius=min_radius, maxRadius=max_radius)
        circles = []
        if detected is not None:
            for x, y, radius in np.round(detected[0][:max_circles]).astype(int):
                circles.append({"center": {"x": int(x), "y": int(y)}, "radius": int(radius)})
        return OperationOutput(data={"count": len(circles), "circles": circles}, parameters={"dp": dp, "min_distance": min_distance, "param1": param1, "param2": param2, "min_radius": min_radius, "max_radius": max_radius, "max_circles": max_circles})

    return execute("vision_detect_circles", input_ids(source), operation)


def _passes(record: dict[str, Any], filters: RegionFilters | None) -> bool:
    if filters is None:
        return True
    checks = [
        ("aspect_ratio", filters.min_aspect_ratio, filters.max_aspect_ratio),
        ("circularity", filters.min_circularity, filters.max_circularity),
        ("solidity", filters.min_solidity, filters.max_solidity),
        ("extent", filters.min_extent, filters.max_extent),
        ("area", None, filters.max_area),
    ]
    for key, low, high in checks:
        value = record.get(key)
        if low is None and high is None:
            continue
        if value is None:
            return False
        if low is not None and value < low:
            return False
        if high is not None and value > high:
            return False
    return True


def _measure_mask(
    mask: np.ndarray,
    offset: tuple[int, int],
    color: np.ndarray | None,
    min_area: float,
    filters: RegionFilters | None,
) -> list[dict[str, Any]]:
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    links = hierarchy[0]
    shift = np.array([[offset]], dtype=np.int32)
    regions = []
    for index, local in enumerate(contours):
        if links[index][3] != -1:
            continue
        area = float(cv2.contourArea(local))
        if area < min_area:
            continue
        contour = local + shift
        holes = []
        child = links[index][2]
        while child != -1:
            holes.append(contours[child] + shift)
            child = links[child][0]
        moments = cv2.moments(contour)
        centroid_x = moments["m10"] / moments["m00"] if moments["m00"] else 0.0
        centroid_y = moments["m01"] / moments["m00"] if moments["m00"] else 0.0
        x, y, width, height = cv2.boundingRect(contour)
        perimeter = float(cv2.arcLength(contour, True))
        hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
        (center_x, center_y), (rect_width, rect_height), rect_angle = cv2.minAreaRect(contour)
        long_side, short_side = max(rect_width, rect_height), min(rect_width, rect_height)
        orientation = (rect_angle if rect_width >= rect_height else rect_angle + 90.0) % 180.0
        corners = cv2.boxPoints(((center_x, center_y), (rect_width, rect_height), rect_angle))
        region: dict[str, Any] = {
            "area": area,
            "perimeter": perimeter,
            "box": _box(x, y, width, height),
            "centroid": {"x": float(centroid_x), "y": float(centroid_y)},
            "moments": {"m00": float(moments["m00"]), "m10": float(moments["m10"]), "m01": float(moments["m01"])},
            "convex_hull_area": hull_area,
            "solidity": area / hull_area if hull_area else None,
            "circularity": 4.0 * np.pi * area / perimeter**2 if perimeter else None,
            "extent": area / (width * height),
            "aspect_ratio": long_side / short_side if short_side else None,
            "orientation_degrees": float(orientation),
            "rotated_box": {"center": {"x": float(center_x), "y": float(center_y)}, "long_side": float(long_side), "short_side": float(short_side), "corners": [{"x": float(px), "y": float(py)} for px, py in corners]},
            "hole_count": len(holes),
            "hole_area": float(sum(cv2.contourArea(hole) for hole in holes)),
        }
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            region["ellipse"] = {"center": {"x": float(ellipse[0][0]), "y": float(ellipse[0][1])}, "axes": {"major": float(max(ellipse[1])), "minor": float(min(ellipse[1]))}, "angle_degrees": float(ellipse[2])}
        if not _passes(region, filters):
            continue
        if color is not None:
            local_mask = np.zeros((height, width), dtype=np.uint8)
            origin = np.array([[[x, y]]], dtype=np.int32)
            cv2.drawContours(local_mask, [contour - origin], -1, 255, -1)
            if holes:
                cv2.drawContours(local_mask, [hole - origin for hole in holes], -1, 0, -1)
                cv2.drawContours(local_mask, [hole - origin for hole in holes], -1, 255, 1)
            crop = color[y : y + height, x : x + width]
            values = (crop if crop.ndim == 3 else crop[:, :, None])[local_mask > 0].astype(np.float64)
            if values.size:
                region["mean_color"] = [float(value) for value in values.mean(axis=0)]
                region["color_std"] = [float(value) for value in values.std(axis=0)]
                region["median_color"] = [float(value) for value in np.median(values, axis=0)]
        regions.append(region)
    return regions


def vision_measure_regions(
    image: ImageInput,
    source_image: ImageInput | None = None,
    min_area: float = 1.0,
    filters: RegionFilters | None = None,
    labels: bool = False,
    max_regions: int = 1000,
) -> dict[str, Any]:
    """Measure region geometry, shape descriptors, holes, and optional source-image color statistics."""

    mask_source, error = _resolve(image)
    if error:
        return error
    color_source = None
    if source_image is not None:
        color_source, source_error = _resolve(source_image)
        if source_error:
            return source_error
        if color_source.array.shape[:2] != mask_source.array.shape[:2]:
            return failure(VisionError("INVALID_ARGUMENT", "source image and mask dimensions must match"))
    if max_regions < 1:
        return failure(VisionError("INVALID_ARGUMENT", "max_regions must be positive"))
    try:
        normalized_filters = None if filters is None else filters if isinstance(filters, RegionFilters) else RegionFilters.model_validate(filters)
    except ValueError as exc:
        return failure(VisionError("INVALID_ARGUMENT", str(exc)))

    def operation() -> OperationOutput:
        color = color_source.array if color_source is not None else None
        regions: list[dict[str, Any]] = []
        if labels:
            for value, ys, xs in label_groups(label_array(mask_source.array), max_regions):
                x0, y0 = int(xs.min()), int(ys.min())
                local = np.zeros((int(ys.max()) - y0 + 1, int(xs.max()) - x0 + 1), dtype=np.uint8)
                local[ys - y0, xs - x0] = 255
                for region in _measure_mask(local, (x0, y0), color, min_area, normalized_filters):
                    regions.append({"label": value, **region})
        else:
            regions = _measure_mask(binary_mask(mask_source.array), (0, 0), color, min_area, normalized_filters)
        warnings = []
        if len(regions) > max_regions:
            warnings.append({"code": "REGION_LIMIT_APPLIED", "message": "Only the first max_regions regions were returned.", "details": {"available": len(regions), "returned": max_regions}})
            regions = regions[:max_regions]
        for index, region in enumerate(regions, start=1):
            region["id"] = index
        return OperationOutput(data={"count": len(regions), "regions": regions}, warnings=warnings, parameters={"min_area": min_area, "source_image": color_source is not None, "labels": labels, "filters": normalized_filters.model_dump(exclude_none=True) if normalized_filters else None})

    inputs = [mask_source] + ([color_source] if color_source is not None else [])
    return execute("vision_measure_regions", input_ids(*inputs), operation)


def vision_count_objects(
    image: ImageInput,
    min_area: int = 1,
    max_area: int | None = None,
    connectivity: Literal[4, 8] = 8,
) -> dict[str, Any]:
    """Count nonzero regions in a binary mask."""

    source, error = _resolve(image)
    if error:
        return error

    def operation() -> OperationOutput:
        components = _components(_mask(source.array), connectivity)
        selected = [component for component in components if component["area"] >= min_area and (max_area is None or component["area"] <= max_area)]
        return OperationOutput(data={"count": len(selected), "objects": selected}, parameters={"min_area": min_area, "max_area": max_area, "connectivity": connectivity})

    return execute("vision_count_objects", input_ids(source), operation)


TOOLS = [
    vision_connected_components,
    vision_find_contours,
    vision_detect_lines,
    vision_detect_circles,
    vision_measure_regions,
    vision_count_objects,
]