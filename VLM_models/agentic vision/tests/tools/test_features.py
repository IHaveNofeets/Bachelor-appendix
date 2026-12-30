from __future__ import annotations

import numpy as np

from vision_mcp.tools.features import (
    vision_align_images,
    vision_compute_descriptors,
    vision_detect_keypoints,
    vision_diff_images,
    vision_find_template,
    vision_match_features,
    vision_stitch_images,
)
from vision_mcp.tools.inspection import vision_load_image


def _png(array: np.ndarray) -> str:
    import base64
    import io

    from PIL import Image

    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def image_id(array: np.ndarray) -> str:
    return vision_load_image({"base64": _png(array), "mime_type": "image/png"})["images"][0]["image_id"]


def feature_image() -> np.ndarray:
    rng = np.random.default_rng(4)
    image = (rng.random((160, 160)) * 255).astype(np.uint8)
    image[40:120, 70:90] = 255
    image[70:90, 40:120] = 255
    return image


def test_keypoints_descriptors_and_matches() -> None:
    array = feature_image()
    first = image_id(array)
    second = image_id(array.copy())
    keypoints = vision_detect_keypoints({"image_id": first}, max_keypoints=100)
    descriptors = vision_compute_descriptors({"image_id": first}, max_keypoints=100)
    matches = vision_match_features({"image_id": first}, {"image_id": second}, max_matches=20)

    assert keypoints["ok"]
    assert descriptors["ok"]
    assert descriptors["data"]["descriptor_shape"][0] == descriptors["data"]["count"]
    assert matches["data"]["count"] > 0


def test_alignment_template_diff_and_explicit_stitching() -> None:
    array = feature_image()
    shifted = np.roll(array, 3, axis=1)
    first = image_id(array)
    second = image_id(shifted)
    alignment = vision_align_images({"image_id": first}, {"image_id": second}, min_matches=4, return_overlay=True)
    template = vision_find_template({"image_id": first}, {"image_id": first}, threshold=0.99)
    difference = vision_diff_images({"image_id": first}, {"image_id": second}, mode="thresholded", threshold=20)
    stitched = vision_stitch_images([{"image_id": first}, {"image_id": second}], offsets=[{"x": 0, "y": 0}, {"x": 20, "y": 0}])

    assert alignment["ok"]
    assert alignment["data"]["inliers"] >= 4
    assert alignment["images"]
    assert template["data"]["count"] >= 1
    assert difference["images"][0]["color_space"] == "gray"
    assert stitched["images"][0]["width"] == 180