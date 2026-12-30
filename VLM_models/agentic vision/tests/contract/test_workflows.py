from __future__ import annotations

import base64
import io
from typing import Any

import cv2
import numpy as np
import pytest
from mcp import Client
from PIL import Image

from vision_mcp.server import mcp


def payload(array: np.ndarray) -> dict[str, str]:
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    return {"base64": base64.b64encode(output.getvalue()).decode("ascii"), "mime_type": "image/png"}


async def call(client: Client, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    result = await client.call_tool(name, arguments)
    assert result.is_error is False, (name, result.structured_content)
    return result.structured_content


def ref(result: dict[str, Any], index: int = 0) -> dict[str, str]:
    return {"image_id": result["images"][index]["image_id"]}


@pytest.mark.anyio
async def test_color_segmentation_workflow_runs_entirely_through_mcp() -> None:
    scene = np.zeros((120, 160, 3), dtype=np.uint8)
    scene[:] = (128, 128, 128)
    cv2.circle(scene, (40, 60), 20, (230, 200, 20), -1)
    cv2.circle(scene, (70, 60), 20, (220, 180, 30), -1)
    cv2.rectangle(scene, (110, 20), (140, 50), (30, 40, 210), -1)

    async with Client(mcp) as client:
        image = ref(await call(client, "vision_load_image", {"image": payload(scene)}))
        mask = await call(client, "vision_color_range_mask", {"image": image, "ranges": [{"lower": [20, 80, 40], "upper": [40, 255, 255]}]})
        cleaned = await call(client, "vision_morphology", {"image": ref(mask), "operation": "open", "kernel_size": 3})
        merged = await call(client, "vision_count_objects", {"image": ref(cleaned), "min_area": 50})
        split = await call(client, "vision_watershed", {"image": ref(cleaned), "peak_ratio": 0.8, "min_area": 50})
        regions = await call(client, "vision_measure_regions", {"image": ref(split), "labels": True, "source_image": image})
        stats = await call(client, "vision_region_stats", {"image": image, "labels": ref(split), "color_space": "hsv"})
        annotations = [
            {"type": "box", "box": region["box"], "color": [255, 0, 255], "label": f"OBJ {region['label']}"}
            for region in regions["data"]["regions"]
        ]
        drawn = await call(client, "vision_draw_annotations", {"image": image, "annotations": annotations})
        saved = await call(client, "vision_save_image", {"image": ref(drawn)})

    assert mask["data"]["pixel_count"] > 2000
    assert merged["data"]["count"] == 1
    assert split["data"]["count"] == 2
    assert regions["data"]["count"] == 2
    assert all(region["mean_color"][2] < 60 for region in regions["data"]["regions"])
    hues = [record["statistics"]["h"]["circular_mean"] for record in stats["data"]["labels"]]
    assert all(20 <= hue <= 40 for hue in hues)
    assert saved["data"]["bytes"] > 0
