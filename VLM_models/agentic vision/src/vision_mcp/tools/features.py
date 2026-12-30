"""Classical feature extraction, matching, alignment, and comparison tools."""

from __future__ import annotations

import base64
from typing import Any, Literal

import cv2
import numpy as np

from ..artifacts import ImageArtifact
from ..errors import VisionError, failure
from ..schemas import ImageInput, Point
from .common import (
    OperationOutput,
    artifact_gray,
    execute,
    input_ids,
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


def _detector(method: Literal["orb", "sift", "akaze"], max_keypoints: int) -> Any:
    if max_keypoints < 1:
        raise VisionError("INVALID_ARGUMENT", "max_keypoints must be positive")
    if method == "sift":
        if not hasattr(cv2, "SIFT_create"):
            raise VisionError("DEPENDENCY_UNAVAILABLE", "SIFT is not available in this OpenCV build")
        return cv2.SIFT_create(nfeatures=max_keypoints)
    if method == "akaze":
        factory_name = "AKAZE_create"
        return getattr(cv2, factory_name)()
    factory_name = "ORB_create"
    return getattr(cv2, factory_name)(nfeatures=max_keypoints)


def _extract(array: np.ndarray, method: Literal["orb", "sift", "akaze"], max_keypoints: int) -> tuple[list[Any], np.ndarray | None]:
    detector = _detector(method, max_keypoints)
    return detector.detectAndCompute(to_gray(array), None)


def _keypoint_data(keypoints: list[Any]) -> list[dict[str, float | int]]:
    return [{"x": float(point.pt[0]), "y": float(point.pt[1]), "size": float(point.size), "angle": float(point.angle), "response": float(point.response), "octave": int(point.octave), "class_id": int(point.class_id)} for point in keypoints]


def _descriptors(array: np.ndarray, method: Literal["orb", "sift", "akaze"], points: list[Point] | None, max_keypoints: int) -> tuple[list[Any], np.ndarray | None]:
    detector = _detector(method, max_keypoints)
    if points is None:
        return detector.detectAndCompute(to_gray(array), None)
    keypoints = [cv2.KeyPoint(float(point.x), float(point.y), 3.0) for point in points]
    return keypoints, detector.compute(to_gray(array), keypoints)[1]


def _matcher(method: Literal["orb", "sift", "akaze"]) -> cv2.BFMatcher:
    norm = cv2.NORM_L2 if method == "sift" else cv2.NORM_HAMMING
    return cv2.BFMatcher(norm)


def _match_descriptors(first: np.ndarray | None, second: np.ndarray | None, method: Literal["orb", "sift", "akaze"], ratio_test: float) -> list[Any]:
    if first is None or second is None or len(first) == 0 or len(second) == 0:
        return []
    if not 0 < ratio_test < 1:
        raise VisionError("INVALID_ARGUMENT", "ratio_test must be between 0 and 1")
    pairs = _matcher(method).knnMatch(first, second, k=2)
    return [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < ratio_test * pair[1].distance]


def vision_detect_keypoints(
    image: ImageInput,
    method: Literal["orb", "sift", "akaze"] = "orb",
    max_keypoints: int = 500,
) -> dict[str, Any]:
    """Detect classical salient keypoints and return their geometry."""

    source, error = _resolve(image)
    if error:
        return error

    def operation() -> OperationOutput:
        keypoints, _ = _extract(artifact_gray(source), method, max_keypoints)
        return OperationOutput(data={"method": method, "count": len(keypoints), "keypoints": _keypoint_data(keypoints)}, parameters={"method": method, "max_keypoints": max_keypoints})

    return execute("vision_detect_keypoints", input_ids(source), operation, gray_inputs=True)


def vision_compute_descriptors(
    image: ImageInput,
    method: Literal["orb", "sift", "akaze"] = "orb",
    keypoints: list[Point] | None = None,
    max_keypoints: int = 500,
    max_descriptor_bytes: int = 2_000_000,
) -> dict[str, Any]:
    """Compute descriptors at supplied points or newly detected points."""

    source, error = _resolve(image)
    if error:
        return error
    if max_descriptor_bytes < 1:
        return failure(VisionError("INVALID_ARGUMENT", "max_descriptor_bytes must be positive"))
    normalized_points = [point if isinstance(point, Point) else Point.model_validate(point) for point in (keypoints or [])] if keypoints is not None else None

    def operation() -> OperationOutput:
        detected, descriptors = _descriptors(artifact_gray(source), method, normalized_points, max_keypoints)
        descriptor_bytes = b""
        descriptor_shape = [0, 0]
        descriptor_dtype = None
        if descriptors is not None:
            descriptor_bytes = np.ascontiguousarray(descriptors).tobytes()
            if len(descriptor_bytes) > max_descriptor_bytes:
                raise VisionError(
                    "LIMIT_EXCEEDED",
                    "descriptor payload exceeds the configured per-call limit",
                    details={"bytes": len(descriptor_bytes), "max_descriptor_bytes": max_descriptor_bytes},
                )
            descriptor_shape = list(descriptors.shape)
            descriptor_dtype = str(descriptors.dtype)
        data: dict[str, Any] = {
            "method": method,
            "count": len(detected),
            "keypoints": _keypoint_data(detected),
            "descriptors": {
                "encoding": "base64",
                "data": base64.b64encode(descriptor_bytes).decode("ascii"),
                "dtype": descriptor_dtype,
                "shape": descriptor_shape,
            },
            "descriptor_shape": descriptor_shape,
        }
        return OperationOutput(data=data, parameters={"method": method, "max_keypoints": max_keypoints, "explicit_keypoints": normalized_points is not None})

    return execute("vision_compute_descriptors", input_ids(source), operation, gray_inputs=True)


def vision_match_features(
    image_a: ImageInput,
    image_b: ImageInput,
    method: Literal["orb", "sift", "akaze"] = "orb",
    ratio_test: float = 0.75,
    max_matches: int = 100,
) -> dict[str, Any]:
    """Match classical descriptors between two images."""

    first, error = _resolve(image_a)
    if error:
        return error
    second, error = _resolve(image_b)
    if error:
        return error

    def operation() -> OperationOutput:
        first_points, first_descriptors = _extract(artifact_gray(first), method, max_matches * 10)
        second_points, second_descriptors = _extract(artifact_gray(second), method, max_matches * 10)
        matches = sorted(_match_descriptors(first_descriptors, second_descriptors, method, ratio_test), key=lambda item: item.distance)[:max_matches]
        records = [{"query_index": int(match.queryIdx), "train_index": int(match.trainIdx), "distance": float(match.distance), "source": {"x": float(first_points[match.queryIdx].pt[0]), "y": float(first_points[match.queryIdx].pt[1])}, "target": {"x": float(second_points[match.trainIdx].pt[0]), "y": float(second_points[match.trainIdx].pt[1])}} for match in matches]
        return OperationOutput(data={"count": len(records), "matches": records, "source_keypoints": len(first_points), "target_keypoints": len(second_points)}, parameters={"method": method, "ratio_test": ratio_test, "max_matches": max_matches})

    return execute("vision_match_features", input_ids(first, second), operation, gray_inputs=True)


def vision_align_images(
    reference: ImageInput,
    moving: ImageInput,
    method: Literal["orb", "sift", "akaze"] = "orb",
    transform: Literal["homography", "affine"] = "homography",
    ratio_test: float = 0.75,
    min_matches: int = 4,
    ransac_threshold: float = 5.0,
    return_overlay: bool = False,
) -> dict[str, Any]:
    """Estimate a transform that aligns a moving image to a reference image."""

    first, error = _resolve(reference)
    if error:
        return error
    second, error = _resolve(moving)
    if error:
        return error

    def operation() -> OperationOutput:
        first_points, first_descriptors = _extract(artifact_gray(first), method, 2000)
        second_points, second_descriptors = _extract(artifact_gray(second), method, 2000)
        matches = _match_descriptors(first_descriptors, second_descriptors, method, ratio_test)
        if len(matches) < min_matches:
            raise VisionError("INVALID_ARGUMENT", "not enough feature matches for alignment", details={"matches": len(matches), "required": min_matches})
        source_points = np.asarray([second_points[match.trainIdx].pt for match in matches], dtype=np.float32).reshape(-1, 1, 2)
        destination_points = np.asarray([first_points[match.queryIdx].pt for match in matches], dtype=np.float32).reshape(-1, 1, 2)
        if transform == "homography":
            matrix, mask = cv2.findHomography(source_points, destination_points, cv2.RANSAC, ransac_threshold)
        else:
            matrix, mask = cv2.estimateAffinePartial2D(source_points, destination_points, method=cv2.RANSAC, ransacReprojThreshold=ransac_threshold)
        if matrix is None or mask is None:
            raise VisionError("INVALID_ARGUMENT", "feature matches did not produce a stable transform")
        inliers = int(np.count_nonzero(mask))
        images: tuple[ImageArtifact, ...] = ()
        if return_overlay:
            size = (first.array.shape[1], first.array.shape[0])
            warped = cv2.warpPerspective(second.array, matrix, size) if transform == "homography" else cv2.warpAffine(second.array, matrix, size)
            images = (put_image(warped, mime_type=second.mime_type, color_space=second.color_space),)
        return OperationOutput(images=images, data={"transform": matrix.tolist(), "matches": len(matches), "inliers": inliers, "inlier_ratio": inliers / len(matches)}, parameters={"method": method, "transform": transform, "ratio_test": ratio_test, "min_matches": min_matches, "ransac_threshold": ransac_threshold, "return_overlay": return_overlay})

    return execute("vision_align_images", input_ids(first, second), operation, gray_inputs=True)


def vision_find_template(
    template: ImageInput,
    image: ImageInput,
    threshold: float = 0.8,
    max_results: int = 20,
    method: Literal["normalized_correlation", "normalized_squared_difference"] = "normalized_correlation",
) -> dict[str, Any]:
    """Find template instances with normalized correlation and NMS."""

    template_source, error = _resolve(template)
    if error:
        return error
    image_source, error = _resolve(image)
    if error:
        return error
    if not 0 <= threshold <= 1 or max_results < 1:
        return failure(VisionError("INVALID_ARGUMENT", "template threshold or max_results is invalid"))

    def operation() -> OperationOutput:
        template_gray = artifact_gray(template_source)
        image_gray = artifact_gray(image_source)
        if template_gray.shape[0] > image_gray.shape[0] or template_gray.shape[1] > image_gray.shape[1]:
            raise VisionError("INVALID_ARGUMENT", "template must not be larger than the image")
        cv_method = cv2.TM_CCOEFF_NORMED if method == "normalized_correlation" else cv2.TM_SQDIFF_NORMED
        scores = cv2.matchTemplate(image_gray, template_gray, cv_method)
        candidates: list[dict[str, Any]] = []
        flat_indices = np.argsort(scores, axis=None)
        if method == "normalized_correlation":
            flat_indices = flat_indices[::-1]
        template_height, template_width = template_gray.shape[:2]
        for flat_index in flat_indices:
            y, x = np.unravel_index(flat_index, scores.shape)
            score = float(scores[y, x])
            accepted = score >= threshold if method == "normalized_correlation" else score <= 1 - threshold
            if not accepted:
                continue
            box = {"x": int(x), "y": int(y), "width": int(template_width), "height": int(template_height)}
            if any(_iou(box, item["box"]) > 0.3 for item in candidates):
                continue
            candidates.append({"box": box, "score": score})
            if len(candidates) >= max_results:
                break
        return OperationOutput(data={"count": len(candidates), "matches": candidates}, parameters={"threshold": threshold, "max_results": max_results, "method": method})

    return execute("vision_find_template", input_ids(template_source, image_source), operation, gray_inputs=True)


def _iou(first: dict[str, int], second: dict[str, int]) -> float:
    x1 = max(first["x"], second["x"])
    y1 = max(first["y"], second["y"])
    x2 = min(first["x"] + first["width"], second["x"] + second["width"])
    y2 = min(first["y"] + first["height"], second["y"] + second["height"])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = first["width"] * first["height"] + second["width"] * second["height"] - intersection
    return intersection / union if union else 0.0


def vision_diff_images(
    image_a: ImageInput,
    image_b: ImageInput,
    mode: Literal["absolute", "thresholded"] = "absolute",
    threshold: float = 0.0,
) -> dict[str, Any]:
    """Create an absolute or thresholded pixel difference image."""

    first, error = _resolve(image_a)
    if error:
        return error
    second, error = _resolve(image_b)
    if error:
        return error

    def operation() -> OperationOutput:
        if first.array.shape != second.array.shape:
            raise VisionError("INVALID_ARGUMENT", "images must have equal dimensions and channels")
        difference = np.abs(first.array.astype(np.float32) - second.array.astype(np.float32))
        gray_difference = to_gray(difference.astype(np.uint8))
        if mode == "thresholded":
            result = np.where(gray_difference > threshold, 255, 0).astype(np.uint8)
        else:
            result = gray_difference
        artifact = put_image(result, mime_type="image/png", color_space="gray")
        return OperationOutput(images=(artifact,), data={"mean_difference": float(np.mean(gray_difference)), "max_difference": float(np.max(gray_difference)), "changed_pixels": int(np.count_nonzero(gray_difference > threshold))}, parameters={"mode": mode, "threshold": threshold})

    return execute("vision_diff_images", input_ids(first, second), operation)


def vision_stitch_images(
    images: list[ImageInput],
    offsets: list[Point] | None = None,
) -> dict[str, Any]:
    """Blend overlapping images using explicit offsets or OpenCV feature stitching."""

    try:
        sources = [resolve(image) for image in images]
    except VisionError as error:
        return failure(error)
    if len(sources) < 2:
        return failure(VisionError("INVALID_ARGUMENT", "at least two images are required"))
    normalized_offsets = [point if isinstance(point, Point) else Point.model_validate(point) for point in (offsets or [])]
    if offsets is not None and len(normalized_offsets) != len(sources):
        return failure(VisionError("INVALID_ARGUMENT", "offset count must match image count"))

    def operation() -> OperationOutput:
        if normalized_offsets:
            rgb_images = [to_rgb(source.array) for source in sources]
            positions = [(round(point.x), round(point.y)) for point in normalized_offsets]
            min_x = min(x for x, _ in positions)
            min_y = min(y for _, y in positions)
            max_x = max(x + array.shape[1] for (x, _), array in zip(positions, rgb_images))
            max_y = max(y + array.shape[0] for (_, y), array in zip(positions, rgb_images))
            accumulator = np.zeros((max_y - min_y, max_x - min_x, 3), dtype=np.float32)
            weights = np.zeros(accumulator.shape[:2], dtype=np.float32)
            for (x, y), array in zip(positions, rgb_images):
                y0, x0 = y - min_y, x - min_x
                accumulator[y0 : y0 + array.shape[0], x0 : x0 + array.shape[1]] += array
                weights[y0 : y0 + array.shape[0], x0 : x0 + array.shape[1]] += 1
            result = np.divide(accumulator, np.maximum(weights[:, :, None], 1), out=np.zeros_like(accumulator), where=weights[:, :, None] > 0).astype(np.uint8)
            transform_data = [{"x": x, "y": y} for x, y in positions]
        else:
            factory_name = "Stitcher_create"
            stitcher = getattr(cv2, factory_name)()
            status, result = stitcher.stitch([to_rgb(source.array) for source in sources])
            if status != cv2.Stitcher_OK or result is None:
                raise VisionError("INVALID_ARGUMENT", "images could not be stitched", details={"status": int(status)})
            transform_data = []
        artifact = put_image(result, mime_type="image/png", color_space="srgb")
        return OperationOutput(images=(artifact,), data={"transforms": transform_data}, parameters={"explicit_offsets": bool(normalized_offsets)})

    return execute("vision_stitch_images", input_ids(*sources), operation)


TOOLS = [
    vision_detect_keypoints,
    vision_compute_descriptors,
    vision_match_features,
    vision_align_images,
    vision_find_template,
    vision_diff_images,
    vision_stitch_images,
]