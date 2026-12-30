from __future__ import annotations

import base64
import io
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from mcp import Client
from PIL import Image

import vision_mcp.pipeline as pipeline_module
from vision_mcp.server import mcp


def payload(array: np.ndarray) -> dict[str, str]:
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    return {"base64": base64.b64encode(output.getvalue()).decode("ascii"), "mime_type": "image/png"}


def ref(result: dict[str, Any], index: int = 0) -> dict[str, str]:
    return {"image_id": result["images"][index]["image_id"]}


async def call(client: Client, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    result = await client.call_tool(name, arguments)
    assert result.is_error is False, (name, result.structured_content)
    return result.structured_content


def definition() -> dict[str, Any]:
    return {
        "inputs": {"image": {"description": "Source image"}},
        "parameters": {"level": {"type": "integer", "default": 100, "description": "Threshold", "minimum": 0, "maximum": 255}},
        "steps": [
            {"id": "mask", "tool": "vision_threshold", "args": {"image": {"$input": "image"}, "threshold": {"$param": "level"}}},
            {"id": "count", "tool": "vision_count_objects", "args": {"image": {"$ref": "steps.mask.images.0"}}},
        ],
        "outputs": {"mask": {"$ref": "steps.mask.images.0"}, "count": {"$ref": "steps.count.data.count"}},
    }


def configure_recipe_dir(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        pipeline_module,
        "CONFIG",
        replace(pipeline_module.CONFIG, recipe_dir=tmp_path, allowed_output_roots=(tmp_path,)),
    )


@pytest.mark.anyio
async def test_recipe_first_path_lists_and_runs_a_matching_recipe(monkeypatch, tmp_path: Path) -> None:
    configure_recipe_dir(monkeypatch, tmp_path)
    image = np.zeros((20, 20), dtype=np.uint8)
    image[2:8, 2:8] = 255
    async with Client(mcp) as client:
        saved = await call(client, "vision_save_recipe", {"name": "object-count", "description": "Count selected regions", "pipeline": definition()})
        listed = await call(client, "vision_list_recipes", {})
        run = await call(client, "vision_run_recipe", {"name": "object-count", "inputs": {"image": {"base64": payload(image)["base64"], "mime_type": "image/png"}}})

    assert saved["data"]["name"] == "object-count"
    assert listed["data"]["recipes"][0]["tools"] == ["vision_threshold", "vision_count_objects"]
    assert run["data"]["outputs"]["count"] == 1
    assert Path(saved["data"]["path"]).exists()


@pytest.mark.anyio
async def test_explore_then_tune_with_from_run_and_save(monkeypatch, tmp_path: Path) -> None:
    configure_recipe_dir(monkeypatch, tmp_path)
    image = np.zeros((20, 20), dtype=np.uint8)
    image[2:8, 2:8] = 255
    second_image = np.full((20, 20), 200, dtype=np.uint8)
    async with Client(mcp) as client:
        loaded = await call(client, "vision_load_image", {"image": payload(image)})
        explored = await call(client, "vision_threshold", {"image": ref(loaded), "threshold": 100})
        assert explored["data"]["unique_values"] == [0, 255]
        first = await call(
            client,
            "vision_run_pipeline",
            {
                "steps": definition()["steps"],
                "inputs": {"image": ref(loaded)},
                "parameters": definition()["parameters"],
                "outputs": definition()["outputs"],
                "return_mode": "all",
            },
        )
        tuned = await call(client, "vision_run_pipeline", {"from_run": first["data"]["run_id"], "params": {"level": 220}})
        checked = await call(client, "vision_run_pipeline", {"from_run": tuned["data"]["run_id"], "inputs": {"image": {"base64": payload(second_image)["base64"], "mime_type": "image/png"}}})
        saved = await call(client, "vision_save_recipe", {"name": "tuned-count", "description": "Tuned selected-region count", "from_run": checked["data"]["run_id"]})

    assert tuned["data"]["parameters"]["level"] == 220
    assert checked["data"]["outputs"]["count"] == 0
    assert saved["data"]["recipe"]["parameters"]["level"]["default"] == 220
    assert saved["data"]["recipe"]["steps"] == definition()["steps"]


@pytest.mark.anyio
async def test_list_tools_reports_pipeline_eligibility_and_schemas() -> None:
    async with Client(mcp) as client:
        listing = await call(client, "vision_list_tools", {"include_schemas": True})

    tools = {tool["name"]: tool for tool in listing["data"]["tools"]}
    assert listing["data"]["count"] == len(tools)
    assert tools["vision_threshold"]["can_be_pipeline_step"] is True
    assert tools["vision_run_pipeline"]["can_be_pipeline_step"] is False
    assert tools["vision_run_pipeline"]["input_schema"]["type"] == "object"
    assert tools["vision_run_pipeline"]["output_schema"]["type"] == "object"
