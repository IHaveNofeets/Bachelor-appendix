from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

from vision_mcp.runtime import STORE
from vision_mcp.tools.enhancement import vision_edges, vision_threshold
from vision_mcp.tools.geometry import vision_convert_color
from vision_mcp.tools.inspection import (
    vision_histogram,
    vision_load_image,
    vision_measure_quality,
)
from vision_mcp.tools.output import vision_draw_annotations


def image_id(array: np.ndarray) -> dict[str, str]:
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    payload = {"base64": base64.b64encode(output.getvalue()).decode("ascii"), "mime_type": "image/png"}
    return {"image_id": vision_load_image(payload)["images"][0]["image_id"]}


def pixels(result: dict, index: int = 0) -> np.ndarray:
    assert result["ok"], result
    return STORE.get(result["images"][index]["image_id"]).array


def hsv_scene() -> tuple[dict[str, str], dict[str, str]]:
    scene = np.zeros((10, 10, 3), dtype=np.uint8)
    scene[:] = (40, 160, 60)
    scene[:5, :5] = (230, 20, 10)
    scene[:5, 5:] = (220, 10, 60)
    source = image_id(scene)
    hsv = {"image_id": vision_convert_color(source, mode="hsv")["images"][0]["image_id"]}
    return source, hsv


def test_threshold_channel_range_with_hue_wrap() -> None:
    source, hsv = hsv_scene()
    by_name = vision_threshold(source, method="range", lower=170, upper=10, channel="h", color_space="hsv")
    native = vision_threshold(hsv, method="range", lower=170, upper=10, channel=0)
    saturation = vision_threshold(hsv, method="otsu", channel="s")

    assert by_name["data"]["channel"] == "h"
    assert np.count_nonzero(pixels(by_name)) == 50
    assert np.array_equal(pixels(by_name), pixels(native))
    assert saturation["ok"] and saturation["data"]["threshold"] is not None
    assert vision_threshold(source, method="range", lower=200, upper=10)["ok"] is False
    assert vision_threshold(source, channel="q")["ok"] is False
    assert vision_threshold(source, method="range")["ok"] is False


def test_threshold_multi_level_and_triangle() -> None:
    ramp = image_id(np.tile(np.arange(0, 250, 10, dtype=np.uint8), (4, 1)))
    multi = vision_threshold(ramp, method="multi_level", levels=[160, 80])
    triangle = vision_threshold(ramp, method="triangle")

    assert multi["data"]["levels"] == [80.0, 160.0]
    assert multi["data"]["unique_values"] == [0, 1, 2]
    assert sum(multi["data"]["class_counts"]) == 100
    assert triangle["ok"]


def test_non_rgb_inputs_use_true_luminance_and_warn() -> None:
    source, hsv = hsv_scene()
    from_rgb = vision_threshold(source, threshold=100)
    from_hsv = vision_threshold(hsv, threshold=100)
    edges = vision_edges(hsv)
    quality = vision_measure_quality(hsv)

    assert np.array_equal(pixels(from_rgb), pixels(from_hsv))
    assert not from_rgb["warnings"]
    assert [warning["code"] for warning in from_hsv["warnings"]] == ["NON_RGB_INPUT"]
    assert edges["warnings"] and quality["warnings"]
    assert vision_threshold(hsv, channel="v")["warnings"] == []


def test_histogram_names_channels_by_color_space_and_masks() -> None:
    source, hsv = hsv_scene()
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[:5] = 255
    rgb = vision_histogram(source, bins=4)
    hue = vision_histogram(hsv, bins=18, mask=image_id(mask))
    boxed = vision_histogram(source, bins=2, region={"x": 0, "y": 0, "width": 5, "height": 5})

    assert set(rgb["data"]["histograms"]) == {"red", "green", "blue"}
    assert set(hue["data"]["histograms"]) == {"h", "s", "v"}
    assert hue["data"]["ranges"]["h"] == [0, 180]
    assert hue["data"]["pixel_count"] == 50
    assert sum(hue["data"]["histograms"]["h"]) == 50
    assert hue["data"]["histograms"]["h"][0] == 25 and hue["data"]["histograms"]["h"][-1] == 25
    assert boxed["data"]["histograms"]["red"] == [0, 25]


def test_annotations_support_per_item_style_fill_and_labels() -> None:
    canvas = image_id(np.zeros((60, 60, 3), dtype=np.uint8))
    result = vision_draw_annotations(
        canvas,
        [
            {"type": "box", "box": {"x": 5, "y": 20, "width": 10, "height": 10}, "color": [0, 255, 0], "filled": True},
            {"type": "contour", "points": [{"x": 30, "y": 30}, {"x": 50, "y": 30}, {"x": 50, "y": 50}], "color": [0, 0, 255], "thickness": 1, "label": "OBJ 1"},
            {"type": "text", "origin": {"x": 2, "y": 58}, "text": "hi", "color": [255, 255, 255], "background": [255, 0, 0]},
        ],
        color=[255, 0, 0],
    )
    image = pixels(result)

    assert tuple(image[25, 10]) == (0, 255, 0)
    assert tuple(image[30, 40]) == (0, 0, 255)
    assert np.any(np.all(image[10:30, 25:60] == (0, 0, 255), axis=2))
    assert np.any(np.all(image[45:60, 0:30] == (255, 0, 0), axis=2))
    assert vision_draw_annotations(canvas, [{"type": "box", "box": {"x": 1, "y": 1, "width": 2, "height": 2}, "thickness": 0}])["ok"] is False
