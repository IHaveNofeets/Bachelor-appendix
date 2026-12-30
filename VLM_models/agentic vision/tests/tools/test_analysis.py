from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from PIL import Image

from vision_mcp.runtime import STORE
from vision_mcp.tools.analysis import (
    vision_compare_masks,
    vision_line_profile,
    vision_region_stats,
    vision_transform_points,
)
from vision_mcp.tools.geometry import vision_resize
from vision_mcp.tools.inspection import vision_load_image


def image_id(array: np.ndarray) -> str:
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    payload = {"base64": base64.b64encode(output.getvalue()).decode("ascii"), "mime_type": "image/png"}
    return vision_load_image(payload)["images"][0]["image_id"]


def test_region_stats_over_image_mask_and_box() -> None:
    array = np.zeros((10, 10, 3), dtype=np.uint8)
    array[:5] = (100, 0, 0)
    array[5:] = (200, 50, 0)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[5:] = 255
    source = {"image_id": image_id(array)}

    whole = vision_region_stats(source)
    masked = vision_region_stats(source, mask={"image_id": image_id(mask)}, percentiles=[10, 90])
    boxed = vision_region_stats(source, box={"x": 0, "y": 0, "width": 10, "height": 2})

    assert whole["data"]["statistics"]["red"]["mean"] == 150
    assert whole["data"]["statistics"]["red"]["std"] == 50
    assert masked["data"]["pixel_count"] == 50
    assert masked["data"]["area_fraction"] == 0.5
    assert masked["data"]["statistics"]["green"]["median"] == 50
    assert set(masked["data"]["statistics"]["red"]["percentiles"]) == {"p10", "p90"}
    assert boxed["data"]["statistics"]["red"]["maximum"] == 100


def test_region_stats_hue_circular_mean_and_labels() -> None:
    array = np.zeros((2, 2, 3), dtype=np.uint8)
    array[0] = (255, 0, 12)
    array[1] = (255, 12, 0)
    labels = np.array([[1, 1], [2, 0]], dtype=np.uint8)
    source = {"image_id": image_id(array)}

    hue = vision_region_stats(source, color_space="hsv")["data"]["statistics"]["h"]
    per_label = vision_region_stats(source, labels={"image_id": image_id(labels)})

    assert hue["mean"] > 80
    assert min(hue["circular_mean"], 180 - hue["circular_mean"]) < 3
    assert per_label["data"]["label_count"] == 2
    assert [record["pixel_count"] for record in per_label["data"]["labels"]] == [2, 1]
    assert per_label["data"]["labels"][1]["box"] == {"x": 0, "y": 1, "width": 1, "height": 1}


def test_compare_masks_scores_and_visualization() -> None:
    first = np.zeros((10, 10), dtype=np.uint8)
    first[:, :6] = 255
    second = np.zeros((10, 10), dtype=np.uint8)
    second[:, 3:] = 255
    result = vision_compare_masks({"image_id": image_id(first)}, {"image_id": image_id(second)}, return_visualization=True)
    data = result["data"]

    assert data["true_positive"] == 30 and data["false_positive"] == 30 and data["false_negative"] == 40
    assert data["iou"] == pytest.approx(0.3)
    assert data["dice"] == pytest.approx(60 / 130)
    assert data["precision"] == 0.5
    assert data["recall"] == pytest.approx(30 / 70)
    assert tuple(STORE.get(result["images"][0]["image_id"]).array[0, 0]) == (230, 40, 40)


def test_line_profile_samples_gradient() -> None:
    ramp = np.tile(np.arange(0, 250, 10, dtype=np.uint8), (5, 1))
    source = {"image_id": image_id(ramp)}
    linear = vision_line_profile(source, {"x": 0, "y": 2}, {"x": 24, "y": 2})
    midpoint = vision_line_profile(source, {"x": 0, "y": 2}, {"x": 1, "y": 2}, samples=3)
    outside = vision_line_profile(source, {"x": 0, "y": 0}, {"x": 30, "y": 0})

    assert linear["data"]["count"] == 25
    assert linear["data"]["samples"][-1]["value"] == [240.0]
    assert linear["data"]["summary"]["gray"]["maximum"] == 240
    assert midpoint["data"]["samples"][1]["value"] == [5.0]
    assert outside["ok"] is False


def test_transform_points_scale_matrix_invert_and_boxes() -> None:
    scaled = vision_transform_points(points=[{"x": 10, "y": 20}], scale_x=0.5, scale_y=2, offset_x=3, offset_y=-1)
    inverse = vision_transform_points(points=[{"x": 8, "y": 39}], scale_x=0.5, scale_y=2, offset_x=3, offset_y=-1, invert=True)
    rotated = vision_transform_points(boxes=[{"x": 0, "y": 0, "width": 2, "height": 4}], matrix=[[0, -1, 0], [1, 0, 0]])
    homography = vision_transform_points(points=[{"x": 1, "y": 1}], matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 2]])

    assert scaled["data"]["points"] == [{"x": 8.0, "y": 39.0}]
    assert inverse["data"]["points"][0] == pytest.approx({"x": 10.0, "y": 20.0})
    assert rotated["data"]["boxes"][0]["bounds"] == {"x": -4.0, "y": 0.0, "width": 4.0, "height": 2.0}
    assert homography["data"]["points"] == [{"x": 1.0, "y": 1.0}]
    assert vision_transform_points(points=[{"x": 0, "y": 0}], matrix=[[1, 0]])["ok"] is False
    assert vision_transform_points()["ok"] is False


def test_transform_points_maps_resize_coordinates_back() -> None:
    source = {"image_id": image_id(np.zeros((100, 200), dtype=np.uint8))}
    transform = vision_resize(source, width=50, height=50)["data"]["transform"]
    mapped = vision_transform_points(points=[{"x": 25, "y": 25}], scale_x=transform["scale_x"], scale_y=transform["scale_y"], invert=True)

    assert mapped["data"]["points"][0] == pytest.approx({"x": 100.0, "y": 50.0})
