from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from PIL import Image

from vision_mcp.runtime import STORE
from vision_mcp.tools.classical import (
    vision_classify_colors,
    vision_contour_ops,
    vision_detect_blobs,
    vision_distance_transform,
    vision_flood_fill,
    vision_grabcut,
    vision_kmeans_colors,
    vision_watershed,
)
from vision_mcp.tools.inspection import vision_load_image
from vision_mcp.tools.segmentation import vision_count_objects, vision_measure_regions


def image_id(array: np.ndarray) -> dict[str, str]:
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    payload = {"base64": base64.b64encode(output.getvalue()).decode("ascii"), "mime_type": "image/png"}
    return {"image_id": vision_load_image(payload)["images"][0]["image_id"]}


def pixels(result: dict, index: int = 0) -> np.ndarray:
    assert result["ok"], result
    return STORE.get(result["images"][index]["image_id"]).array


def touching_circles() -> np.ndarray:
    mask = np.zeros((80, 100), dtype=np.uint8)
    cv2.circle(mask, (30, 40), 20, 255, -1)
    cv2.circle(mask, (62, 40), 20, 255, -1)
    return mask


def test_distance_transform_finds_object_cores() -> None:
    result = vision_distance_transform(image_id(touching_circles()), peak_ratio=0.8, return_markers=True)

    assert result["data"]["peak_count"] == 2
    assert len(result["images"]) == 2
    assert result["data"]["max_distance"] > 18
    centers = sorted(peak["centroid"]["x"] for peak in result["data"]["peaks"])
    assert abs(centers[0] - 30) < 4 and abs(centers[1] - 62) < 4


def test_watershed_splits_touching_objects() -> None:
    mask = image_id(touching_circles())
    split = vision_watershed(mask, peak_ratio=0.8)
    labels = pixels(split)
    measured = vision_measure_regions({"image_id": split["images"][0]["image_id"]}, labels=True)

    assert vision_count_objects(mask)["data"]["count"] == 1
    assert split["data"]["count"] == 2
    assert set(np.unique(labels)) == {0, 1, 2}
    areas = [region["area"] for region in split["data"]["regions"]]
    assert abs(areas[0] - areas[1]) < 0.1 * max(areas)
    assert measured["data"]["count"] == 2


def test_watershed_accepts_explicit_markers() -> None:
    markers = np.zeros((80, 100), dtype=np.uint8)
    markers[40, 30] = 1
    markers[40, 62] = 2
    split = vision_watershed(image_id(touching_circles()), markers=image_id(markers))

    assert split["data"]["count"] == 2
    assert split["data"]["marker_source"] == "explicit"


def test_flood_fill_floating_versus_fixed() -> None:
    ramp = np.tile((np.arange(40) * 3).astype(np.uint8), (10, 1))
    source = image_id(ramp)
    floating = vision_flood_fill(source, seeds=[{"x": 0, "y": 5}], tolerance=5)
    fixed = vision_flood_fill(source, seeds=[{"x": 0, "y": 5}], tolerance=5, mode="fixed")
    outside = vision_flood_fill(source, seeds=[{"x": 100, "y": 5}])

    assert floating["data"]["pixel_count"] == 400
    assert fixed["data"]["pixel_count"] == 20
    assert outside["ok"] is False


def test_flood_fill_color_tolerance_per_channel() -> None:
    scene = np.zeros((20, 20, 3), dtype=np.uint8)
    scene[:, :10] = (200, 30, 30)
    scene[:, 10:] = (30, 200, 30)
    result = vision_flood_fill(image_id(scene), seeds=[{"x": 2, "y": 2}], tolerance=[10, 10, 10], connectivity=8)

    assert result["data"]["regions"][0]["box"] == {"x": 0, "y": 0, "width": 10, "height": 20}


def test_grabcut_extracts_boxed_object() -> None:
    rng = np.random.default_rng(3)
    scene = np.zeros((80, 80, 3), dtype=np.uint8)
    scene[:] = (40, 150, 60)
    scene += rng.integers(0, 20, scene.shape, dtype=np.uint8)
    scene[25:55, 20:60] = (220, 30, 30)
    truth = np.zeros((80, 80), dtype=bool)
    truth[25:55, 20:60] = True
    result = vision_grabcut(image_id(scene), box={"x": 15, "y": 20, "width": 50, "height": 40})
    mask = pixels(result) > 0
    iou = np.count_nonzero(mask & truth) / np.count_nonzero(mask | truth)

    assert iou > 0.9
    assert vision_grabcut(image_id(scene))["ok"] is False


def test_kmeans_colors_orders_clusters_and_is_deterministic() -> None:
    scene = np.zeros((10, 10, 3), dtype=np.uint8)
    scene[:5] = (220, 20, 20)
    scene[5:8] = (20, 20, 220)
    scene[8:] = (240, 240, 240)
    first = vision_kmeans_colors(image_id(scene), k=3)
    second = vision_kmeans_colors(image_id(scene), k=3)
    clusters = first["data"]["clusters"]

    assert [cluster["fraction"] for cluster in clusters] == [0.5, 0.3, 0.2]
    assert np.abs(np.array(clusters[0]["rgb"]) - [220, 20, 20]).max() <= 3
    assert np.array_equal(pixels(first, 1), pixels(second, 1))
    assert set(np.unique(pixels(first, 1))) == {1, 2, 3}


def test_kmeans_colors_respects_mask() -> None:
    scene = np.zeros((10, 10, 3), dtype=np.uint8)
    scene[:, 5:] = (200, 200, 0)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[:, 5:] = 255
    result = vision_kmeans_colors(image_id(scene), k=1, mask=image_id(mask))

    assert result["data"]["clusters"][0]["pixel_count"] == 50
    assert pixels(result, 1)[0, 0] == 0


def test_classify_colors_with_palette_and_distance_limit() -> None:
    scene = np.zeros((3, 3, 3), dtype=np.uint8)
    scene[0] = (230, 20, 20)
    scene[1] = (20, 200, 30)
    scene[2] = (128, 128, 128)
    palette = [{"name": "red", "color": [255, 0, 0]}, {"name": "green", "color": [0, 255, 0]}]
    result = vision_classify_colors(image_id(scene), palette=palette, max_distance=40)
    labels = pixels(result)

    assert labels[0].tolist() == [1, 1, 1]
    assert labels[1].tolist() == [2, 2, 2]
    assert labels[2].tolist() == [0, 0, 0]
    assert result["data"]["unassigned_pixels"] == 3
    assert result["data"]["classes"][0]["name"] == "red"
    assert vision_classify_colors(image_id(scene), palette=[])["ok"] is False


def test_detect_blobs_and_peaks() -> None:
    spots = np.zeros((100, 100), dtype=np.uint8)
    for center in ((20, 20), (70, 30), (50, 75)):
        cv2.circle(spots, center, 8, 255, -1)
    blobs = vision_detect_blobs(image_id(spots), min_area=50)
    distance = vision_distance_transform(image_id(touching_circles()))
    peaks = vision_detect_blobs({"image_id": distance["images"][0]["image_id"]}, method="peaks", min_distance=10, threshold=100)

    assert blobs["data"]["count"] == 3
    assert peaks["data"]["count"] == 2


def test_contour_ops_shapes_fill_and_skeleton() -> None:
    ring = np.zeros((40, 40), dtype=np.uint8)
    cv2.circle(ring, (20, 20), 15, 255, -1)
    cv2.circle(ring, (20, 20), 7, 0, -1)
    filled = vision_contour_ops(image_id(ring), "fill_holes")
    diamond = np.zeros((60, 60), dtype=np.uint8)
    cv2.fillPoly(diamond, [np.array([[30, 5], [55, 30], [30, 55], [5, 30]], dtype=np.int32)], 255)
    simplified = vision_contour_ops(image_id(diamond), "simplify", epsilon=2)
    circle = vision_contour_ops(image_id(diamond), "min_enclosing_circle")
    rect = vision_contour_ops(image_id(diamond), "min_area_rect")
    shape_l = np.zeros((30, 30), dtype=np.uint8)
    shape_l[5:25, 5:10] = 255
    shape_l[20:25, 5:25] = 255
    hull = vision_contour_ops(image_id(shape_l), "convex_hull")
    bar = np.zeros((20, 60), dtype=np.uint8)
    bar[6:14, 5:55] = 255
    skeleton = pixels(vision_contour_ops(image_id(bar), "skeleton"))

    assert filled["data"]["filled_pixels"] > 100
    assert simplified["data"]["shapes"][0]["vertex_count"] == 4
    assert 24 < circle["data"]["shapes"][0]["radius"] < 27
    assert len(rect["data"]["shapes"][0]["corners"]) == 4
    assert hull["data"]["pixel_count"] > np.count_nonzero(shape_l)
    assert (skeleton > 0).sum(axis=0).max() <= 2
    assert 35 < np.count_nonzero(skeleton) < 55
