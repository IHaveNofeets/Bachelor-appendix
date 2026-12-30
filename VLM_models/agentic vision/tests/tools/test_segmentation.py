from __future__ import annotations

import numpy as np

from vision_mcp.tools.inspection import vision_load_image
from vision_mcp.tools.segmentation import (
    vision_connected_components,
    vision_count_objects,
    vision_detect_circles,
    vision_detect_lines,
    vision_find_contours,
    vision_measure_regions,
)


def _png(array: np.ndarray) -> str:
    import base64
    import io

    from PIL import Image

    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def image_id(array: np.ndarray) -> str:
    return vision_load_image({"base64": _png(array), "mime_type": "image/png"})["images"][0]["image_id"]


def test_components_contours_measurements_and_count() -> None:
    mask = np.zeros((20, 24), dtype=np.uint8)
    mask[2:7, 3:8] = 255
    mask[12:18, 15:22] = 255
    source = image_id(mask)
    components = vision_connected_components({"image_id": source}, min_area=4, return_label_image=True)
    contours = vision_find_contours({"image_id": source})
    measurements = vision_measure_regions({"image_id": source})
    count = vision_count_objects({"image_id": source}, min_area=4)

    assert components["data"]["count"] == 2
    assert len(components["images"]) == 1
    assert contours["data"]["count"] == 2
    assert measurements["data"]["count"] == 2
    assert count["data"]["count"] == 2


def test_line_detection_returns_geometry() -> None:
    edge = np.zeros((100, 100), dtype=np.uint8)
    edge[50, 10:90] = 255
    source = image_id(edge)
    lines = vision_detect_lines({"image_id": source}, threshold=20, min_line_length=30, max_line_gap=2)

    assert lines["ok"]
    assert lines["data"]["count"] >= 1
    assert "start" in lines["data"]["lines"][0]


def test_circle_detection_tool_is_available() -> None:
    circle = np.zeros((100, 100), dtype=np.uint8)
    yy, xx = np.ogrid[:100, :100]
    circle[(xx - 50) ** 2 + (yy - 50) ** 2 <= 20**2] = 255
    source = image_id(circle)
    result = vision_detect_circles({"image_id": source}, min_distance=10, param2=10, min_radius=10, max_radius=30)

    assert result["ok"]
    assert "circles" in result["data"]

def test_measure_regions_shape_descriptors_holes_and_color() -> None:
    mask = np.zeros((60, 80), dtype=np.uint8)
    mask[5:25, 5:25] = 255
    mask[10:15, 10:15] = 0
    mask[40:46, 10:70] = 255
    color = np.zeros((60, 80, 3), dtype=np.uint8)
    color[5:25, 5:25] = (200, 10, 10)
    color[5:15, 5:25] = (100, 10, 10)
    result = vision_measure_regions({"image_id": image_id(mask)}, source_image={"image_id": image_id(color)})
    regions = sorted(result["data"]["regions"], key=lambda region: region["box"]["y"])
    square, bar = regions

    assert result["data"]["count"] == 2
    assert square["hole_count"] == 1
    assert square["hole_area"] > 0
    assert square["solidity"] > 0.99
    assert 0.7 < square["circularity"] < 0.85
    assert bar["aspect_ratio"] > 9
    assert min(bar["orientation_degrees"], 180 - bar["orientation_degrees"]) < 1
    assert square["color_std"][0] > 0
    assert square["median_color"][0] in (100.0, 200.0, 150.0)
    assert [region["id"] for region in result["data"]["regions"]] == [1, 2]


def test_measure_regions_filters_and_label_images() -> None:
    mask = np.zeros((60, 80), dtype=np.uint8)
    mask[5:25, 5:25] = 255
    mask[40:46, 10:70] = 255
    filtered = vision_measure_regions({"image_id": image_id(mask)}, filters={"max_aspect_ratio": 2})
    labels = np.zeros((20, 20), dtype=np.uint8)
    labels[:, :10] = 1
    labels[:, 10:] = 2
    labeled = vision_measure_regions({"image_id": image_id(labels)}, labels=True)
    invalid = vision_measure_regions({"image_id": image_id(mask)}, filters={"unknown": 1})

    assert filtered["data"]["count"] == 1
    assert filtered["data"]["regions"][0]["box"]["width"] == 20
    assert [region["label"] for region in labeled["data"]["regions"]] == [1, 2]
    assert labeled["data"]["regions"][1]["box"] == {"x": 10, "y": 0, "width": 10, "height": 20}
    assert invalid["ok"] is False
