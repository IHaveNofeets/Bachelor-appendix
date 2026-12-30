from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from mcp import Client
from PIL import Image

from vision_mcp.server import mcp


@pytest.mark.anyio
async def test_capabilities_tool_is_discoverable_and_structured() -> None:
    async with Client(mcp) as client:
        listing = await client.list_tools()
        names = {tool.name for tool in listing.tools}
        assert "vision_get_capabilities" in names

        result = await client.call_tool("vision_get_capabilities", {})

    assert result.is_error is False
    assert result.structured_content["ok"] is True
    assert result.structured_content["data"]["extensions"] == []


@pytest.mark.anyio
async def test_returned_image_resource_is_readable() -> None:
    image = np.full((4, 4, 3), 120, dtype=np.uint8)
    output = io.BytesIO()
    Image.fromarray(image).save(output, format="PNG")
    payload = {
        "base64": base64.b64encode(output.getvalue()).decode("ascii"),
        "mime_type": "image/png",
    }

    async with Client(mcp) as client:
        templates = await client.list_resource_templates()
        loaded = await client.call_tool("vision_load_image", {"image": payload})
        image_ref = loaded.structured_content["images"][0]
        resource = await client.read_resource(image_ref["resource_uri"])

    assert {template.name for template in templates.resource_templates} == {"vision_image", "vision_recipe"}
    content = resource.contents[0]
    decoded = base64.b64decode(content.blob)
    with Image.open(io.BytesIO(decoded)) as restored:
        assert restored.size == (4, 4)
        assert restored.mode == "RGB"


@pytest.mark.anyio
async def test_each_image_is_either_previewed_or_linked() -> None:
    output = io.BytesIO()
    Image.fromarray(np.full((4, 4, 3), 120, dtype=np.uint8)).save(output, format="PNG")
    payload = {
        "base64": base64.b64encode(output.getvalue()).decode("ascii"),
        "mime_type": "image/png",
    }

    async with Client(mcp) as client:
        loaded = await client.call_tool("vision_load_image", {"image": payload})
        image = {"image_id": loaded.structured_content["images"][0]["image_id"]}
        box = {"x": 0, "y": 0, "width": 2, "height": 2}
        previewed = await client.call_tool("vision_crop", {"image": image, "box": box})
        linked = await client.call_tool(
            "vision_crop",
            {"image": image, "box": box, "output": {"include_preview": False}},
        )

    assert [item.type for item in loaded.content] == ["text", "image"]
    assert [item.type for item in previewed.content] == ["text", "image"]
    assert [item.type for item in linked.content] == ["text", "resource_link"]