"""Classical segmentation: distance transform, watershed, region growing, clustering, blobs, and contour operations."""

from __future__ import annotations

from typing import Any, Literal

import cv2
import numpy as np

from ..errors import VisionError, failure
from ..schemas import Box, ImageInput, PaletteColor, Point
from .common import (
    OperationOutput,
    artifact_gray,
    artifact_to_rgb,
    binary_mask,
    box_dict,
    convert_space,
    execute,
    input_ids,
    label_array,
    label_groups,
    put_image,
    resolve,
    rgb_to_space,
    same_size,
    space_to_rgb,
)

_DISTANCE = {"l1": cv2.DIST_L1, "l2": cv2.DIST_L2, "chessboard": cv2.DIST_C}
# The bundled OpenCV stubs miss or over-constrain several classical APIs.
_cv2: Any = cv2


def _resolve(image: ImageInput | None) -> tuple[Any, dict[str, Any] | None]:
    if image is None:
        return None, None
    try:
        return resolve(image), None
    except VisionError as error:
        return None, failure(error)


def _model(value: Any, model: Any) -> Any:
    return value if isinstance(value, model) else model.model_validate(value)


def _distance(mask: np.ndarray, metric: str = "l2") -> np.ndarray:
    return cv2.distanceTransform(mask, _DISTANCE[metric], 3 if metric != "l2" else 5)


def _peak_markers(distance: np.ndarray, peak_ratio: float) -> tuple[int, np.ndarray]:
    maximum = float(distance.max())
    if maximum <= 0:
        return 0, np.zeros(distance.shape, dtype=np.int32)
    seeds = np.where(distance >= peak_ratio * maximum, 255, 0).astype(np.uint8)
    count, labels = cv2.connectedComponents(seeds, connectivity=8)
    return count - 1, labels


def _label_records(labels: np.ndarray, max_labels: int) -> list[dict[str, Any]]:
    return [
        {
            "label": value,
            "area": int(ys.size),
            "box": box_dict(xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1),
            "centroid": {"x": float(xs.mean()), "y": float(ys.mean())},
        }
        for value, ys, xs in label_groups(labels, max_labels)
    ]


def vision_distance_transform(
    image: ImageInput,
    metric: Literal["l2", "l1", "chessboard"] = "l2",
    peak_ratio: float = 0.5,
    return_markers: bool = False,
) -> dict[str, Any]:
    """Compute each mask pixel's distance to the background and find object-core peaks."""

    source, error = _resolve(image)
    if error:
        return error
    if not 0 < peak_ratio <= 1:
        return failure(VisionError("INVALID_ARGUMENT", "peak_ratio must be in (0, 1]"))

    def operation() -> OperationOutput:
        distance = _distance(binary_mask(source.array), metric)
        maximum = float(distance.max())
        view = np.zeros(distance.shape, dtype=np.uint8) if maximum <= 0 else np.rint(distance * (255.0 / maximum)).astype(np.uint8)
        count, markers = _peak_markers(distance, peak_ratio)
        peaks = [
            {
                "label": value,
                "area": int(ys.size),
                "centroid": {"x": float(xs.mean()), "y": float(ys.mean())},
                "max_distance": float(distance[ys, xs].max()),
            }
            for value, ys, xs in label_groups(markers, 100_000)
        ]
        images = [put_image(view, color_space="gray")]
        if return_markers:
            images.append(put_image(markers.astype(np.uint16), color_space="gray"))
        return OperationOutput(images=tuple(images), data={"max_distance": maximum, "peak_count": count, "peaks": peaks, "image_roles": ["distance_normalized", "markers"][: len(images)]}, parameters={"metric": metric, "peak_ratio": peak_ratio, "return_markers": return_markers})

    return execute("vision_distance_transform", input_ids(source), operation)


def _grow_labels(seeds: np.ndarray, distance: np.ndarray, foreground: np.ndarray) -> np.ndarray:
    """Flood seeds over the mask from deep to shallow distance levels (watershed on -distance)."""

    labels = seeds.astype(np.uint16)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    maximum = float(distance.max())
    step = max(1.0, maximum / 64.0)
    for level in np.arange(np.floor(maximum), -step, -step):
        allowed = foreground & (distance >= max(level, 0.0))
        while True:
            grown = cv2.dilate(labels, kernel)
            candidates = allowed & (labels == 0) & (grown > 0)
            if not candidates.any():
                break
            labels[candidates] = grown[candidates]
    return labels.astype(np.int64)


def vision_watershed(
    image: ImageInput,
    source_image: ImageInput | None = None,
    markers: ImageInput | None = None,
    peak_ratio: float = 0.5,
    min_area: int = 1,
    max_regions: int = 1000,
) -> dict[str, Any]:
    """Split touching objects in a mask into separately labeled regions."""

    mask_source, error = _resolve(image)
    if error:
        return error
    color_source, error = _resolve(source_image)
    if error:
        return error
    marker_source, error = _resolve(markers)
    if error:
        return error
    if not 0 < peak_ratio <= 1 or min_area < 0 or max_regions < 1:
        return failure(VisionError("INVALID_ARGUMENT", "peak_ratio, min_area, or max_regions is invalid"))

    def operation() -> OperationOutput:
        binary = binary_mask(mask_source.array)
        foreground = binary > 0
        distance = _distance(binary)
        if marker_source is not None:
            same_size(mask_source, marker_source)
            seeds = np.where(foreground, label_array(marker_source.array), 0).astype(np.int32)
        else:
            _, seeds = _peak_markers(distance, peak_ratio)
        if int(seeds.max()) > 65535:
            raise VisionError("LIMIT_EXCEEDED", "watershed supports at most 65535 markers")
        if color_source is not None:
            same_size(mask_source, color_source)
            grid = seeds.astype(np.int32)
            cv2.watershed(np.ascontiguousarray(artifact_to_rgb(color_source), dtype=np.uint8), grid)
            labels = np.where(foreground & (grid > 0), grid, 0)
        else:
            labels = _grow_labels(seeds, distance, foreground)
        kept = [record for record in _label_records(labels, max(max_regions, int(labels.max()) + 1)) if record["area"] >= min_area]
        warnings = []
        if len(kept) > max_regions:
            warnings.append({"code": "REGION_LIMIT_APPLIED", "message": "Only the largest max_regions regions were kept.", "details": {"available": len(kept), "returned": max_regions}})
            kept = sorted(kept, key=lambda record: record["area"], reverse=True)[:max_regions]
            kept.sort(key=lambda record: record["label"])
        lookup = np.zeros(int(labels.max()) + 1, dtype=np.uint16)
        for new_label, record in enumerate(kept, start=1):
            lookup[record["label"]] = new_label
            record["label"] = new_label
        relabeled = lookup[labels]
        artifact = put_image(relabeled, color_space="gray")
        return OperationOutput(images=(artifact,), data={"count": len(kept), "regions": kept, "marker_source": "explicit" if marker_source is not None else "distance_peaks"}, warnings=warnings, parameters={"peak_ratio": peak_ratio, "min_area": min_area, "max_regions": max_regions, "source_image": color_source is not None})

    inputs = [item for item in (mask_source, color_source, marker_source) if item is not None]
    return execute("vision_watershed", input_ids(*inputs), operation)


def vision_flood_fill(
    image: ImageInput,
    seeds: list[Point],
    tolerance: float | list[float] = 10.0,
    connectivity: Literal[4, 8] = 4,
    mode: Literal["floating", "fixed"] = "floating",
    color_space: Literal["native", "rgb", "gray", "hsv", "hsl", "lab", "ycrcb"] = "native",
) -> dict[str, Any]:
    """Grow regions from seed points over pixels within a color tolerance."""

    source, error = _resolve(image)
    if error:
        return error
    try:
        normalized = [_model(seed, Point) for seed in seeds]
    except ValueError as exc:
        return failure(VisionError("INVALID_ARGUMENT", str(exc)))
    if not normalized:
        return failure(VisionError("INVALID_ARGUMENT", "at least one seed is required"))

    def operation() -> OperationOutput:
        array, space = convert_space(source, color_space)
        if array.ndim == 3 and array.shape[2] == 4:
            array = array[:, :, :3]
        working = np.ascontiguousarray(np.clip(array, 0, 255), dtype=np.uint8)
        channels = 1 if working.ndim == 2 else working.shape[2]
        values = [float(tolerance)] * channels if isinstance(tolerance, (int, float)) else [float(value) for value in tolerance]
        if len(values) != channels or any(value < 0 for value in values):
            raise VisionError("INVALID_ARGUMENT", "tolerance must be non-negative with one value or one per channel", details={"channels": channels})
        difference = values[0] if channels == 1 else tuple(values)
        height, width = working.shape[:2]
        flags = connectivity | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
        if mode == "fixed":
            flags |= cv2.FLOODFILL_FIXED_RANGE
        combined = np.zeros((height, width), dtype=np.uint8)
        records = []
        for seed in normalized:
            x, y = round(seed.x), round(seed.y)
            if not (0 <= x < width and 0 <= y < height):
                raise VisionError("INVALID_ARGUMENT", f"seed ({x}, {y}) is outside the image")
            fill = np.zeros((height + 2, width + 2), dtype=np.uint8)
            cv2.floodFill(working, fill, (x, y), 0, difference, difference, flags)
            region = fill[1:-1, 1:-1]
            ys, xs = np.nonzero(region)
            records.append({"seed": {"x": x, "y": y}, "area": int(ys.size), "box": box_dict(xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)})
            combined |= region
        artifact = put_image(combined, color_space="gray")
        return OperationOutput(images=(artifact,), data={"color_space": space, "regions": records, "pixel_count": int(np.count_nonzero(combined))}, parameters={"tolerance": values, "connectivity": connectivity, "mode": mode, "color_space": color_space})

    return execute("vision_flood_fill", input_ids(source), operation)


def vision_grabcut(
    image: ImageInput,
    box: Box | None = None,
    foreground_mask: ImageInput | None = None,
    background_mask: ImageInput | None = None,
    iterations: int = 5,
) -> dict[str, Any]:
    """Separate foreground from background with GrabCut from a box and/or seed masks."""

    source, error = _resolve(image)
    if error:
        return error
    foreground_source, error = _resolve(foreground_mask)
    if error:
        return error
    background_source, error = _resolve(background_mask)
    if error:
        return error
    if box is None and foreground_source is None:
        return failure(VisionError("INVALID_ARGUMENT", "box or foreground_mask is required"))
    if not 1 <= iterations <= 50:
        return failure(VisionError("INVALID_ARGUMENT", "iterations must be between 1 and 50"))

    def operation() -> OperationOutput:
        rgb = np.ascontiguousarray(artifact_to_rgb(source), dtype=np.uint8)
        height, width = rgb.shape[:2]
        if box is not None:
            selected = _model(box, Box)
            state = np.full((height, width), cv2.GC_BGD, dtype=np.uint8)
            state[selected.y : selected.y + selected.height, selected.x : selected.x + selected.width] = cv2.GC_PR_FGD
        else:
            state = np.full((height, width), cv2.GC_PR_BGD, dtype=np.uint8)
        for seed_source, value in ((foreground_source, cv2.GC_FGD), (background_source, cv2.GC_BGD)):
            if seed_source is not None:
                same_size(source, seed_source)
                state[binary_mask(seed_source.array) > 0] = value
        background_like = np.isin(state, (cv2.GC_BGD, cv2.GC_PR_BGD))
        if background_like.all() or not background_like.any():
            raise VisionError("INVALID_ARGUMENT", "GrabCut needs both foreground and background pixels; shrink the box or add seeds")
        cv2.setRNGSeed(0)
        background_model = np.zeros((1, 65), dtype=np.float64)
        foreground_model = np.zeros((1, 65), dtype=np.float64)
        _cv2.grabCut(rgb, state, None, background_model, foreground_model, iterations, cv2.GC_INIT_WITH_MASK)
        mask = np.where(np.isin(state, (cv2.GC_FGD, cv2.GC_PR_FGD)), 255, 0).astype(np.uint8)
        artifact = put_image(mask, color_space="gray")
        count = int(np.count_nonzero(mask))
        return OperationOutput(images=(artifact,), data={"pixel_count": count, "area_fraction": count / mask.size}, parameters={"box": box is not None, "foreground_mask": foreground_source is not None, "background_mask": background_source is not None, "iterations": iterations, "seed": 0})

    inputs = [item for item in (source, foreground_source, background_source) if item is not None]
    return execute("vision_grabcut", input_ids(*inputs), operation)


def _selection(source: Any, mask_source: Any) -> np.ndarray:
    if mask_source is None:
        return np.ones(source.array.shape[:2], dtype=bool)
    same_size(source, mask_source)
    return binary_mask(mask_source.array) > 0


def _nearest(values: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    best = np.full(values.shape[0], np.inf, dtype=np.float32)
    index = np.zeros(values.shape[0], dtype=np.int64)
    for position, center in enumerate(centers):
        distance = np.sum((values - center) ** 2, axis=1)
        closer = distance < best
        best[closer] = distance[closer]
        index[closer] = position
    return index, np.sqrt(best)


def vision_kmeans_colors(
    image: ImageInput,
    k: int = 4,
    color_space: Literal["lab", "rgb", "hsv"] = "lab",
    mask: ImageInput | None = None,
    attempts: int = 3,
    max_fit_pixels: int = 50_000,
) -> dict[str, Any]:
    """Cluster pixel colors with seeded k-means to find dominant colors and a label map."""

    source, error = _resolve(image)
    if error:
        return error
    mask_source, error = _resolve(mask)
    if error:
        return error
    if not 1 <= k <= 64 or attempts < 1 or max_fit_pixels < k:
        return failure(VisionError("INVALID_ARGUMENT", "k must be 1-64, attempts positive, and max_fit_pixels >= k"))

    def operation() -> OperationOutput:
        rgb = np.ascontiguousarray(artifact_to_rgb(source), dtype=np.uint8)
        selected = _selection(source, mask_source)
        features = rgb_to_space(rgb, color_space).reshape(-1, 3).astype(np.float32)
        flat_selected = selected.ravel()
        values = features[flat_selected]
        if values.shape[0] < k:
            raise VisionError("INVALID_ARGUMENT", "fewer selected pixels than clusters")
        step = int(np.ceil(values.shape[0] / max_fit_pixels))
        cv2.setRNGSeed(0)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
        _, _, centers = _cv2.kmeans(np.ascontiguousarray(values[::step]), k, None, criteria, attempts, cv2.KMEANS_PP_CENTERS)
        assignment, _ = _nearest(values, centers)
        counts = np.bincount(assignment, minlength=k)
        order = np.argsort(-counts, kind="stable")
        rank = np.empty(k, dtype=np.int64)
        rank[order] = np.arange(k)
        center_pixels = np.clip(np.rint(centers[order]), 0, 255).astype(np.uint8)[None, :, :]
        palette = space_to_rgb(center_pixels, "srgb" if color_space == "rgb" else color_space)[0]
        labels = np.zeros(flat_selected.size, dtype=np.uint16)
        labels[flat_selected] = rank[assignment] + 1
        labels_image = labels.reshape(selected.shape)
        quantized = rgb.copy()
        quantized[selected] = palette[labels_image[selected] - 1]
        total = int(values.shape[0])
        clusters = [
            {"label": index + 1, "rgb": [int(value) for value in palette[index]], "center": [float(value) for value in centers[order[index]]], "pixel_count": int(counts[order[index]]), "fraction": float(counts[order[index]] / total)}
            for index in range(k)
        ]
        images = (put_image(quantized, color_space="srgb"), put_image(labels_image, color_space="gray"))
        return OperationOutput(images=images, data={"clusters": clusters, "color_space": color_space, "image_roles": ["quantized", "labels"], "fit_pixels": int(values[::step].shape[0])}, parameters={"k": k, "color_space": color_space, "attempts": attempts, "masked": mask_source is not None, "seed": 0})

    inputs = [item for item in (source, mask_source) if item is not None]
    return execute("vision_kmeans_colors", input_ids(*inputs), operation)


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)


def vision_classify_colors(
    image: ImageInput,
    palette: list[PaletteColor],
    color_space: Literal["lab", "rgb"] = "lab",
    max_distance: float | None = None,
    mask: ImageInput | None = None,
) -> dict[str, Any]:
    """Assign each pixel to the nearest named palette color, producing a label map."""

    source, error = _resolve(image)
    if error:
        return error
    mask_source, error = _resolve(mask)
    if error:
        return error
    try:
        entries = [_model(entry, PaletteColor) for entry in palette]
    except ValueError as exc:
        return failure(VisionError("INVALID_ARGUMENT", str(exc)))
    if not entries or len(entries) > 255:
        return failure(VisionError("INVALID_ARGUMENT", "palette must contain 1-255 colors"))
    if max_distance is not None and max_distance < 0:
        return failure(VisionError("INVALID_ARGUMENT", "max_distance cannot be negative"))

    def operation() -> OperationOutput:
        rgb = np.ascontiguousarray(artifact_to_rgb(source), dtype=np.uint8)
        selected = _selection(source, mask_source)
        reference = np.clip(np.asarray([entry.color for entry in entries], dtype=np.uint8), 0, 255)[None, :, :]
        if color_space == "lab":
            values, centers = _lab(rgb).reshape(-1, 3), _lab(reference)[0]
        else:
            values, centers = rgb.reshape(-1, 3).astype(np.float32), reference[0].astype(np.float32)
        assignment, distance = _nearest(values, centers)
        labels = (assignment + 1).astype(np.uint8)
        if max_distance is not None:
            labels[distance > max_distance] = 0
        labels[~selected.ravel()] = 0
        labels_image = labels.reshape(selected.shape)
        colors = np.vstack([np.zeros((1, 3), dtype=np.uint8), reference[0]])
        view = colors[labels_image]
        total = int(np.count_nonzero(selected))
        classes = []
        for index, entry in enumerate(entries, start=1):
            chosen = labels == index
            count = int(np.count_nonzero(chosen))
            classes.append({"label": index, "name": entry.name, "color": entry.color, "pixel_count": count, "fraction": count / total if total else 0.0, "mean_distance": float(distance[chosen].mean()) if count else None})
        unassigned = int(np.count_nonzero(selected.ravel() & (labels == 0)))
        images = (put_image(labels_image, color_space="gray"), put_image(view, color_space="srgb"))
        return OperationOutput(images=images, data={"classes": classes, "unassigned_pixels": unassigned, "distance_units": "CIE76 delta E" if color_space == "lab" else "RGB euclidean", "image_roles": ["labels", "visualization"]}, parameters={"color_space": color_space, "max_distance": max_distance, "masked": mask_source is not None})

    inputs = [item for item in (source, mask_source) if item is not None]
    return execute("vision_classify_colors", input_ids(*inputs), operation)


def vision_detect_blobs(
    image: ImageInput,
    method: Literal["blob", "peaks"] = "blob",
    polarity: Literal["light", "dark", "any"] = "light",
    min_area: float = 10.0,
    max_area: float | None = None,
    min_circularity: float | None = None,
    min_convexity: float | None = None,
    min_inertia_ratio: float | None = None,
    min_distance: int = 5,
    threshold: float | None = None,
    max_results: int = 500,
) -> dict[str, Any]:
    """Detect blob-like spots or local intensity maxima."""

    source, error = _resolve(image)
    if error:
        return error
    if max_results < 1 or min_distance < 1 or min_area < 0:
        return failure(VisionError("INVALID_ARGUMENT", "max_results, min_distance, and min_area must be valid"))

    def operation() -> OperationOutput:
        gray = np.ascontiguousarray(artifact_gray(source), dtype=np.uint8)
        if method == "blob":
            params = _cv2.SimpleBlobDetector_Params()
            params.filterByArea = True
            params.minArea = float(min_area)
            params.maxArea = float(max_area if max_area is not None else gray.size)
            params.filterByColor = polarity != "any"
            params.blobColor = 0 if polarity == "dark" else 255
            params.filterByCircularity = min_circularity is not None
            params.filterByConvexity = min_convexity is not None
            params.filterByInertia = min_inertia_ratio is not None
            # OpenCV 5 validates these bounds even when their filter is disabled, so keep defaults unless set.
            if min_circularity is not None:
                params.minCircularity = float(min_circularity)
            if min_convexity is not None:
                params.minConvexity = float(min_convexity)
            if min_inertia_ratio is not None:
                params.minInertiaRatio = float(min_inertia_ratio)
            keypoints = _cv2.SimpleBlobDetector_create(params).detect(gray)
            records = sorted(({"x": float(point.pt[0]), "y": float(point.pt[1]), "diameter": float(point.size)} for point in keypoints), key=lambda record: -record["diameter"])
        else:
            values = gray.astype(np.float32) if polarity != "dark" else 255.0 - gray.astype(np.float32)
            kernel = np.ones((2 * min_distance + 1, 2 * min_distance + 1), dtype=np.uint8)
            floor = 0.0 if threshold is None else threshold
            peaks = np.where((values == cv2.dilate(values, kernel)) & (values > floor), 255, 0).astype(np.uint8)
            _, labels = cv2.connectedComponents(peaks, connectivity=8)
            records = sorted(({"x": float(xs.mean()), "y": float(ys.mean()), "value": float(values[ys, xs].max()), "plateau_area": int(ys.size)} for _, ys, xs in label_groups(labels, 1_000_000)), key=lambda record: -record["value"])
        warnings = []
        if len(records) > max_results:
            warnings.append({"code": "RESULT_LIMIT_APPLIED", "message": "Only the strongest max_results detections were returned.", "details": {"available": len(records), "returned": max_results}})
            records = records[:max_results]
        return OperationOutput(data={"count": len(records), "blobs": records}, warnings=warnings, parameters={"method": method, "polarity": polarity, "min_area": min_area, "max_area": max_area, "min_distance": min_distance, "threshold": threshold, "max_results": max_results})

    return execute("vision_detect_blobs", input_ids(source), operation, gray_inputs=True)


def _skeletonize(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning on a binary mask."""

    image = np.pad((mask > 0).astype(np.uint8), 1)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p2, p3, p4 = image[:-2, 1:-1], image[:-2, 2:], image[1:-1, 2:]
            p5, p6, p7 = image[2:, 2:], image[2:, 1:-1], image[2:, :-2]
            p8, p9 = image[1:-1, :-2], image[:-2, :-2]
            ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            neighbors = sum(item.astype(np.int16) for item in ring[:8])
            transitions = sum(((ring[index] == 0) & (ring[index + 1] == 1)).astype(np.int16) for index in range(8))
            if step == 0:
                first, second = p2 * p4 * p6, p4 * p6 * p8
            else:
                first, second = p2 * p4 * p8, p2 * p6 * p8
            remove = (image[1:-1, 1:-1] == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1) & (first == 0) & (second == 0)
            if remove.any():
                image[1:-1, 1:-1][remove] = 0
                changed = True
    return (image[1:-1, 1:-1] * 255).astype(np.uint8)


def _points(values: np.ndarray) -> list[dict[str, float]]:
    return [{"x": float(x), "y": float(y)} for x, y in values.reshape(-1, 2)]


def vision_contour_ops(
    image: ImageInput,
    operation: Literal["simplify", "convex_hull", "min_area_rect", "min_enclosing_circle", "fill_holes", "skeleton"],
    epsilon: float = 2.0,
    min_area: float = 0.0,
    max_contours: int = 1000,
) -> dict[str, Any]:
    """Derive simplified polygons, hulls, rotated boxes, enclosing circles, filled masks, or skeletons."""

    source, error = _resolve(image)
    if error:
        return error
    if epsilon < 0 or min_area < 0 or max_contours < 1:
        return failure(VisionError("INVALID_ARGUMENT", "epsilon, min_area, and max_contours must be valid"))

    def run() -> OperationOutput:
        binary = binary_mask(source.array)
        data: dict[str, Any] = {}
        warnings = []
        if operation == "skeleton":
            result = _skeletonize(binary)
        else:
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = [contour for contour in contours if cv2.contourArea(contour) >= min_area]
            if len(contours) > max_contours:
                warnings.append({"code": "CONTOUR_LIMIT_APPLIED", "message": "Only the first max_contours contours were processed.", "details": {"available": len(contours), "returned": max_contours}})
                contours = contours[:max_contours]
            result = np.zeros_like(binary)
            shapes = []
            for contour in contours:
                if operation == "fill_holes":
                    cv2.drawContours(result, [contour], -1, 255, -1)
                    continue
                if operation == "simplify":
                    polygon = cv2.approxPolyDP(contour, epsilon, True)
                    cv2.drawContours(result, [polygon], -1, 255, -1)
                    shapes.append({"vertex_count": len(polygon), "points": _points(polygon), "area": float(cv2.contourArea(polygon))})
                elif operation == "convex_hull":
                    hull = cv2.convexHull(contour)
                    cv2.drawContours(result, [hull], -1, 255, -1)
                    shapes.append({"vertex_count": len(hull), "points": _points(hull), "area": float(cv2.contourArea(hull))})
                elif operation == "min_area_rect":
                    rect = cv2.minAreaRect(contour)
                    corners = cv2.boxPoints(rect)
                    cv2.fillPoly(result, [np.rint(corners).astype(np.int32)], 255)
                    shapes.append({"center": {"x": float(rect[0][0]), "y": float(rect[0][1])}, "width": float(rect[1][0]), "height": float(rect[1][1]), "angle_degrees": float(rect[2]), "corners": _points(corners)})
                else:
                    (center_x, center_y), radius = cv2.minEnclosingCircle(contour)
                    cv2.circle(result, (round(center_x), round(center_y)), round(radius), 255, -1)
                    shapes.append({"center": {"x": float(center_x), "y": float(center_y)}, "radius": float(radius)})
            if operation == "fill_holes":
                result = np.maximum(result, binary)
                data["filled_pixels"] = int(np.count_nonzero(result) - np.count_nonzero(binary))
            else:
                data["shapes"] = shapes
            data["count"] = len(contours)
        data["pixel_count"] = int(np.count_nonzero(result))
        artifact = put_image(result, color_space="gray")
        return OperationOutput(images=(artifact,), data=data, warnings=warnings, parameters={"operation": operation, "epsilon": epsilon, "min_area": min_area, "max_contours": max_contours})

    return execute("vision_contour_ops", input_ids(source), run)


TOOLS = [
    vision_distance_transform,
    vision_watershed,
    vision_flood_fill,
    vision_grabcut,
    vision_kmeans_colors,
    vision_classify_colors,
    vision_detect_blobs,
    vision_contour_ops,
]
