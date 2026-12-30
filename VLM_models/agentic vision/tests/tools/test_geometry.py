from __future__ import annotations

import numpy as np

from vision_mcp.tools.geometry import (
    vision_affine_transform,
    vision_convert_color,
    vision_crop,
    vision_extract_patches,
    vision_flip,
    vision_pad,
    vision_perspective_warp,
    vision_resize,
    vision_rotate,
    vision_stack_images,
    vision_tile_image,
    vision_translate,
)
from vision_mcp.tools.inspection import vision_load_image


def image_id(array: np.ndarray) -> str:
    return vision_load_image({"base64": _png(array), "mime_type": "image/png"})["images"][0]["image_id"]


def _png(array: np.ndarray) -> str:
    import base64
    import io

    from PIL import Image

    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def test_resize_crop_pad_and_rotate() -> None:
    source = image_id(np.arange(16, dtype=np.uint8).reshape(4, 4))
    resized = vision_resize({"image_id": source}, 8, 2)
    cropped = vision_crop({"image_id": source}, box={"x": 1, "y": 1, "width": 2, "height": 2})
    padded = vision_pad({"image_id": source}, top=1, bottom=1, left=2, right=2)
    rotated = vision_rotate({"image_id": source}, 90)

    assert resized["images"][0]["width"] == 8
    assert resized["images"][0]["height"] == 2
    assert cropped["images"][0]["width"] == 2
    assert padded["images"][0]["height"] == 6
    assert rotated["images"][0]["width"] == 4


def test_flip_translate_affine_and_perspective() -> None:
    source = image_id(np.arange(25, dtype=np.uint8).reshape(5, 5))
    flipped = vision_flip({"image_id": source}, "vertical")
    translated = vision_translate({"image_id": source}, 1, 1)
    affine = vision_affine_transform({"image_id": source}, [[1, 0, 1], [0, 1, 0]])
    perspective = vision_perspective_warp(
        {"image_id": source},
        source_points=[{"x": 0, "y": 0}, {"x": 4, "y": 0}, {"x": 4, "y": 4}, {"x": 0, "y": 4}],
        destination_points=[{"x": 0, "y": 0}, {"x": 4, "y": 0}, {"x": 4, "y": 4}, {"x": 0, "y": 4}],
    )

    assert flipped["ok"] and translated["ok"] and affine["ok"] and perspective["ok"]
    assert affine["data"]["transform"] == [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]


def test_stack_tiles_and_patches() -> None:
    first = image_id(np.zeros((4, 4), dtype=np.uint8))
    second = image_id(np.ones((4, 4), dtype=np.uint8) * 255)
    stacked = vision_stack_images([{"image_id": first}, {"image_id": second}], direction="horizontal")
    tiled = vision_tile_image({"image_id": first}, 2, 2, overlap=0, include_partial=False)
    patches = vision_extract_patches({"image_id": first}, boxes=[{"x": 1, "y": 1, "width": 2, "height": 2}])

    assert stacked["images"][0]["width"] == 8
    assert len(tiled["data"]["tiles"]) == 4
    assert patches["data"]["patches"][0]["box"] == {"x": 1, "y": 1, "width": 2, "height": 2}


def test_color_conversion_has_expected_channel_count() -> None:
    source = image_id(np.zeros((3, 4, 3), dtype=np.uint8))
    gray = vision_convert_color({"image_id": source}, "gray")
    rgba = vision_convert_color({"image_id": source}, "rgba")
    hsv = vision_convert_color({"image_id": source}, "hsv")

    assert gray["data"]["channels"] == 1
    assert rgba["data"]["channels"] == 4
    assert hsv["data"]["color_space"] == "hsv"