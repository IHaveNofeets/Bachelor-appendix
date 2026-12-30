from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

from vision_mcp.runtime import STORE
from vision_mcp.tools.geometry import vision_convert_color
from vision_mcp.tools.inspection import vision_load_image
from vision_mcp.tools.masks import (
    vision_apply_mask,
    vision_color_range_mask,
    vision_create_mask,
    vision_image_arithmetic,
    vision_mask_logic,
    vision_merge_channels,
    vision_split_channels,
)


def image_id(array: np.ndarray) -> str:
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    payload = {"base64": base64.b64encode(output.getvalue()).decode("ascii"), "mime_type": "image/png"}
    return vision_load_image(payload)["images"][0]["image_id"]


def pixels(result: dict, index: int = 0) -> np.ndarray:
    assert result["ok"], result
    return STORE.get(result["images"][index]["image_id"]).array


def color_scene() -> np.ndarray:
    scene = np.zeros((40, 60, 3), dtype=np.uint8)
    scene[:] = (40, 160, 60)
    scene[5:15, 5:15] = (230, 20, 10)
    scene[5:15, 30:40] = (220, 10, 60)
    scene[25:35, 5:15] = (20, 20, 220)
    return scene


def test_color_range_mask_wraps_hue_and_counts_pixels() -> None:
    source = image_id(color_scene())
    result = vision_color_range_mask({"image_id": source}, ranges=[{"lower": [170, 80, 40], "upper": [10, 255, 255]}])
    mask = pixels(result)

    assert mask[10, 10] == 255
    assert mask[10, 35] == 255
    assert mask[30, 10] == 0
    assert mask[20, 50] == 0
    assert result["data"]["pixel_count"] == 200
    assert result["data"]["channels"] == ["h", "s", "v"]


def test_color_range_mask_accepts_hsv_artifacts_and_rejects_non_hue_wrap() -> None:
    source = image_id(color_scene())
    hsv = vision_convert_color({"image_id": source}, mode="hsv")["images"][0]["image_id"]
    native = vision_color_range_mask({"image_id": hsv}, ranges=[{"lower": [100, 80, 40], "upper": [130, 255, 255]}], color_space="native")
    invalid = vision_color_range_mask({"image_id": source}, ranges=[{"lower": [0, 200, 0], "upper": [179, 100, 255]}])

    assert native["data"]["pixel_count"] == 100
    assert invalid["ok"] is False
    assert invalid["error"]["code"] == "INVALID_ARGUMENT"


def test_color_range_mask_without_wrap_and_in_lab() -> None:
    source = image_id(color_scene())
    hue_band = vision_color_range_mask({"image_id": source}, ranges=[{"lower": [50, 80, 40], "upper": [80, 255, 255]}])
    lab = vision_color_range_mask({"image_id": source}, ranges=[{"lower": [0, 0, 0], "upper": [255, 255, 110]}], color_space="lab")

    assert hue_band["data"]["pixel_count"] == 2100
    assert lab["data"]["channels"] == ["l", "a", "b"]
    assert lab["data"]["pixel_count"] == 100


def test_split_and_merge_channels_round_trip() -> None:
    scene = color_scene()
    source = image_id(scene)
    split = vision_split_channels({"image_id": source}, color_space="hsv")
    names = [channel["name"] for channel in split["data"]["channels"]]
    merged = vision_merge_channels([{"image_id": image["image_id"]} for image in split["images"]], color_space="hsv", convert_to_rgb=True)
    rgb_split = vision_split_channels({"image_id": source})
    rgb_merged = vision_merge_channels([{"image_id": image["image_id"]} for image in rgb_split["images"]])

    assert names == ["h", "s", "v"]
    assert merged["images"][0]["color_space"] == "srgb"
    assert np.abs(pixels(merged).astype(int) - scene.astype(int)).max() <= 3
    assert np.array_equal(pixels(rgb_merged), scene)


def test_merge_rejects_wrong_channel_count() -> None:
    gray = image_id(np.zeros((4, 4), dtype=np.uint8))
    result = vision_merge_channels([{"image_id": gray}, {"image_id": gray}], color_space="rgb")

    assert result["ok"] is False


def test_mask_logic_operations() -> None:
    first = np.zeros((10, 10), dtype=np.uint8)
    first[:, :6] = 255
    second = np.zeros((10, 10), dtype=np.uint8)
    second[:, 4:] = 255
    a, b = {"image_id": image_id(first)}, {"image_id": image_id(second)}

    assert vision_mask_logic([a, b], "and")["data"]["pixel_count"] == 20
    assert vision_mask_logic([a, b], "or")["data"]["pixel_count"] == 100
    assert vision_mask_logic([a, b], "xor")["data"]["pixel_count"] == 80
    assert vision_mask_logic([a, b], "subtract")["data"]["pixel_count"] == 40
    assert vision_mask_logic([a], "not")["data"]["pixel_count"] == 40
    assert vision_mask_logic([a], "and")["ok"] is False


def test_apply_mask_fill_transparent_and_crop() -> None:
    scene = color_scene()
    source = {"image_id": image_id(scene)}
    mask_array = np.zeros(scene.shape[:2], dtype=np.uint8)
    mask_array[5:15, 5:15] = 255
    mask = {"image_id": image_id(mask_array)}
    filled = pixels(vision_apply_mask(source, mask, background=[255, 255, 255]))
    transparent = pixels(vision_apply_mask(source, mask, transparent=True))
    cropped = vision_apply_mask(source, mask, crop_to_mask=True)

    assert tuple(filled[0, 0]) == (255, 255, 255)
    assert tuple(filled[10, 10]) == (230, 20, 10)
    assert transparent.shape[2] == 4 and transparent[0, 0, 3] == 0 and transparent[10, 10, 3] == 255
    assert pixels(cropped).shape[:2] == (10, 10)
    assert cropped["data"]["box"] == {"x": 5, "y": 5, "width": 10, "height": 10}


def test_create_mask_from_shapes_and_reference() -> None:
    reference = {"image_id": image_id(color_scene())}
    result = vision_create_mask(
        image=reference,
        boxes=[{"x": 0, "y": 0, "width": 5, "height": 4}],
        circles=[{"center": {"x": 30, "y": 20}, "radius": 3}],
        polygons=[[{"x": 50, "y": 30}, {"x": 55, "y": 30}, {"x": 55, "y": 35}]],
    )
    mask = pixels(result)

    assert mask.shape == (40, 60)
    assert mask[1, 1] == 255 and mask[20, 30] == 255 and mask[31, 54] == 255
    assert result["data"]["shape_count"] == 3
    assert vision_create_mask(width=4, height=4, invert=True)["data"]["pixel_count"] == 16
    assert vision_create_mask()["ok"] is False


def test_image_arithmetic_pixelwise_and_masked() -> None:
    a = np.full((4, 4), 200, dtype=np.uint8)
    b = np.full((4, 4), 100, dtype=np.uint8)
    first, second = {"image_id": image_id(a)}, {"image_id": image_id(b)}
    mask_array = np.zeros((4, 4), dtype=np.uint8)
    mask_array[0, 0] = 255

    assert pixels(vision_image_arithmetic(first, second, "add"))[0, 0] == 255
    assert pixels(vision_image_arithmetic(second, first, "subtract"))[0, 0] == 0
    assert pixels(vision_image_arithmetic(first, second, "absdiff"))[0, 0] == 100
    assert pixels(vision_image_arithmetic(first, second, "blend", weight=0.25))[0, 0] == 175
    assert pixels(vision_image_arithmetic(first, second, "multiply"))[0, 0] == 78
    masked = pixels(vision_image_arithmetic(first, second, "min", mask={"image_id": image_id(mask_array)}))
    assert masked[0, 0] == 100 and masked[1, 1] == 200


def test_image_arithmetic_paste_and_alpha_composite() -> None:
    base = {"image_id": image_id(np.zeros((10, 10, 3), dtype=np.uint8))}
    patch = {"image_id": image_id(np.full((4, 4, 3), 255, dtype=np.uint8))}
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[:, :, 0] = 200
    rgba[:, :, 3] = 128
    overlay = {"image_id": image_id(rgba)}

    pasted = vision_image_arithmetic(base, patch, "paste", x=-2, y=8)
    composite = pixels(vision_image_arithmetic(base, overlay, "alpha_composite", x=1, y=1))

    assert pasted["data"]["placement"] == {"x": 0, "y": 8, "width": 2, "height": 2}
    assert pixels(pasted)[9, 1, 0] == 255 and pixels(pasted)[7, 1, 0] == 0
    assert composite[2, 2, 0] == 100 and composite[0, 0, 0] == 0
    assert vision_image_arithmetic(base, patch, "alpha_composite")["ok"] is False
    assert vision_image_arithmetic(base, patch, "paste", x=50)["ok"] is False
