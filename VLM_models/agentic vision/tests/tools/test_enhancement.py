from __future__ import annotations

import numpy as np

from vision_mcp.tools.enhancement import (
    vision_blur,
    vision_brightness_contrast,
    vision_denoise,
    vision_edges,
    vision_equalize_histogram,
    vision_gamma,
    vision_gradient,
    vision_inpaint,
    vision_morphology,
    vision_normalize,
    vision_sharpen,
    vision_threshold,
)
from vision_mcp.tools.geometry import vision_convert_color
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


def test_intensity_and_filter_tools_return_images() -> None:
    source = image_id(np.tile(np.arange(8, dtype=np.uint8), (8, 1)))
    results = [
        vision_brightness_contrast({"image_id": source}, brightness=10),
        vision_gamma({"image_id": source}, gamma=0.8),
        vision_normalize({"image_id": source}),
        vision_equalize_histogram({"image_id": source}),
        vision_blur({"image_id": source}),
        vision_sharpen({"image_id": source}),
        vision_denoise({"image_id": source}),
    ]

    assert all(result["ok"] and result["images"] for result in results)
    assert all(result["images"][0]["width"] == 8 for result in results)


def test_mask_and_edge_tools_produce_expected_artifacts() -> None:
    source_array = np.zeros((16, 16), dtype=np.uint8)
    source_array[4:12, 4:12] = 255
    source = image_id(source_array)
    threshold = vision_threshold({"image_id": source}, method="fixed", threshold=100)
    morphology = vision_morphology({"image_id": source}, operation="open")
    edges = vision_edges({"image_id": source}, method="canny")
    gradient = vision_gradient({"image_id": source})

    assert threshold["data"]["unique_values"] == [0, 255]
    assert morphology["images"][0]["height"] == 16
    assert edges["images"][0]["color_space"] == "gray"
    assert len(gradient["images"]) == 4


def test_inpaint_uses_explicit_mask_and_color_conversion_is_usable() -> None:
    source_array = np.full((9, 9, 3), 100, dtype=np.uint8)
    source_array[4, 4] = 0
    mask_array = np.zeros((9, 9), dtype=np.uint8)
    mask_array[4, 4] = 255
    source = image_id(source_array)
    mask = image_id(mask_array)

    inpainted = vision_inpaint({"image_id": source}, {"image_id": mask})
    converted = vision_convert_color({"image_id": source}, "gray")

    assert inpainted["ok"]
    assert converted["images"][0]["channels"] == 1