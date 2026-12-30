from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from mcp import Client
from PIL import Image

from vision_mcp.runtime import STORE
from vision_mcp.server import mcp
from vision_mcp.tools.inspection import (
    vision_compare_images,
    vision_get_image_info,
    vision_histogram,
    vision_load_image,
    vision_measure_quality,
    vision_release_image,
    vision_sample_pixels,
    vision_validate_image,
)


def encoded_image(array: np.ndarray) -> str:
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def image_input(array: np.ndarray) -> dict[str, str]:
    return {"base64": encoded_image(array), "mime_type": "image/png"}


def test_load_info_validate_histogram_and_pixels() -> None:
    array = np.zeros((4, 5, 3), dtype=np.uint8)
    array[:, :, 0] = 255
    loaded = vision_load_image(image_input(array))
    image_id = loaded["images"][0]["image_id"]

    info = vision_get_image_info({"image_id": image_id})
    validation = vision_validate_image({"image_id": image_id})
    histogram = vision_histogram({"image_id": image_id}, bins=2)
    samples = vision_sample_pixels({"image_id": image_id}, points=[{"x": 0, "y": 0}])

    assert info["data"]["width"] == 5
    assert info["data"]["channels"] == 3
    assert validation["data"]["valid"] is True
    assert histogram["data"]["histograms"]["red"] == [0, 20]
    assert samples["data"]["samples"][0]["value"] == [255, 0, 0]


def test_quality_and_compare_are_deterministic() -> None:
    first = np.full((8, 8), 128, dtype=np.uint8)
    second = first.copy()
    second[2, 2] = 255
    first_result = vision_load_image(image_input(first))
    second_result = vision_load_image(image_input(second))
    first_id = first_result["images"][0]["image_id"]
    second_id = second_result["images"][0]["image_id"]

    quality = vision_measure_quality({"image_id": first_id})
    comparison = vision_compare_images({"image_id": first_id}, {"image_id": second_id}, return_diff=True)

    assert set(quality["data"]["metrics"]) == {
        "blur",
        "noise",
        "exposure",
        "contrast",
        "saturation",
        "clipping_low",
        "clipping_high",
    }
    assert comparison["data"]["identical"] is False
    assert comparison["images"][0]["width"] == 8


@pytest.mark.anyio
async def test_inspection_tools_work_through_mcp() -> None:
    array = np.full((2, 3), 7, dtype=np.uint8)
    async with Client(mcp) as client:
        result = await client.call_tool("vision_load_image", {"image": image_input(array)})
        image_id = result.structured_content["images"][0]["image_id"]
        info = await client.call_tool("vision_get_image_info", {"image": {"image_id": image_id}})

    assert info.structured_content["data"]["height"] == 2
    assert info.structured_content["data"]["width"] == 3


def test_release_removes_artifact() -> None:
    loaded = vision_load_image(image_input(np.zeros((2, 2), dtype=np.uint8)))
    image_id = loaded["images"][0]["image_id"]
    released = vision_release_image(image_id)

    assert released["data"]["released"] is True
    assert len(STORE) == 0
    missing = vision_get_image_info({"image_id": image_id})
    assert missing["error"]["code"] == "ARTIFACT_NOT_FOUND"