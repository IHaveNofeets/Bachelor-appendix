from __future__ import annotations

import base64
import io
from typing import Any

import numpy as np
import pytest
from mcp import Client
from PIL import Image

from vision_mcp.server import mcp


def payload(array: np.ndarray) -> dict[str, str]:
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    return {"base64": base64.b64encode(output.getvalue()).decode("ascii"), "mime_type": "image/png"}


def ref(result: dict[str, Any]) -> dict[str, str]:
    return {"image_id": result["images"][0]["image_id"]}


@pytest.mark.anyio
async def test_pipeline_can_draw_measurement_regions_without_coordinate_mapping() -> None:
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[3:10, 4:12] = (220, 180, 20)
    image[18:27, 20:29] = (220, 180, 20)

    async with Client(mcp) as client:
        loaded = await client.call_tool("vision_load_image", {"image": payload(image)})
        assert loaded.structured_content["ok"]
        pipeline = await client.call_tool(
            "vision_run_pipeline",
            {
                "steps": [
                    {"id": "mask", "tool": "vision_threshold", "args": {"image": {"$input": "image"}, "threshold": 100}},
                    {"id": "regions", "tool": "vision_measure_regions", "args": {"image": {"$ref": "steps.mask.images.0"}, "min_area": 5}},
                    {"id": "draw", "tool": "vision_draw_annotations", "args": {"image": {"$input": "image"}, "regions": {"$ref": "steps.regions.data.regions"}, "label_template": "OBJ {id}"}},
                ],
                "inputs": {"image": ref(loaded.structured_content)},
                "outputs": {"annotated": {"$ref": "steps.draw.images.0"}, "regions": {"$ref": "steps.regions.data.regions"}},
                "return_mode": "all",
            },
        )

    assert pipeline.is_error is False, pipeline.structured_content
    assert pipeline.structured_content["data"]["steps"]["draw"]["data"]["region_count"] == 2
    assert len(pipeline.structured_content["images"]) == 2
