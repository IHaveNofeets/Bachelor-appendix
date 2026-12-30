from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

from vision_mcp.pipeline import vision_run_pipeline
from vision_mcp.runtime import STORE
from vision_mcp.tools.inspection import vision_load_image


def image_ref(array: np.ndarray) -> dict[str, str]:
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    payload = {"base64": base64.b64encode(output.getvalue()).decode("ascii"), "mime_type": "image/png"}
    return {"image_id": vision_load_image(payload)["images"][0]["image_id"]}


def pipeline_steps() -> list[dict[str, object]]:
    return [
        {
            "id": "mask",
            "tool": "vision_threshold",
            "args": {
                "image": {"$input": "image"},
                "threshold": {"$param": "level"},
            },
        },
        {
            "id": "count",
            "tool": "vision_count_objects",
            "args": {
                "image": {"$ref": "steps.mask.images.0"},
                "min_area": {"$param": "min_area"},
            },
        },
    ]


def pipeline_parameters() -> dict[str, dict[str, object]]:
    return {
        "level": {"type": "integer", "default": 100, "description": "Intensity threshold", "minimum": 0, "maximum": 255},
        "min_area": {"type": "integer", "default": 2, "description": "Minimum region area", "minimum": 1},
    }


def test_pipeline_runs_steps_and_returns_named_outputs() -> None:
    array = np.zeros((20, 20), dtype=np.uint8)
    array[2:8, 3:9] = 255
    source = image_ref(array)
    result = vision_run_pipeline(
        steps=pipeline_steps(),
        inputs={"image": source},
        parameters=pipeline_parameters(),
        outputs={
            "mask": {"$ref": "steps.mask.images.0"},
            "count": {"$ref": "steps.count.data.count"},
        },
        return_mode="all",
    )

    assert result["ok"]
    assert result["data"]["run_id"].startswith("run_")
    assert result["data"]["outputs"]["count"] == 1
    assert result["data"]["steps"]["count"]["data"]["count"] == 1
    assert len(result["images"]) == 1


def test_pipeline_dry_run_validates_without_execution() -> None:
    source = image_ref(np.zeros((8, 8), dtype=np.uint8))
    result = vision_run_pipeline(
        steps=pipeline_steps(),
        inputs={"image": source},
        parameters=pipeline_parameters(),
        dry_run=True,
    )

    assert result["ok"]
    assert result["data"]["dry_run"] is True
    assert "run_id" not in result["data"]
    assert len(STORE) == 1


def test_pipeline_dry_run_checks_literal_tool_arguments() -> None:
    source = image_ref(np.zeros((8, 8), dtype=np.uint8))
    result = vision_run_pipeline(
        steps=[
            {
                "id": "mask",
                "tool": "vision_threshold",
                "args": {"image": {"$input": "image"}, "unknown": 1},
            }
        ],
        inputs={"image": source},
        dry_run=True,
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "INVALID_ARGUMENT"


def test_pipeline_from_run_reuses_definition_with_new_parameters() -> None:
    first = vision_run_pipeline(
        steps=pipeline_steps(),
        inputs={"image": image_ref(np.full((8, 8), 200, dtype=np.uint8))},
        parameters=pipeline_parameters(),
        outputs={"count": {"$ref": "steps.count.data.count"}},
    )
    second = vision_run_pipeline(
        from_run=first["data"]["run_id"],
        params={"level": 220},
        return_mode="outputs",
    )

    assert first["ok"] and second["ok"]
    assert second["data"]["outputs"]["count"] == 0
    assert second["data"]["parameters"]["level"] == 220


def test_pipeline_from_run_accepts_replacement_input() -> None:
    first = vision_run_pipeline(
        steps=pipeline_steps(),
        inputs={"image": image_ref(np.full((8, 8), 200, dtype=np.uint8))},
        parameters=pipeline_parameters(),
        outputs={"count": {"$ref": "steps.count.data.count"}},
    )
    replacement = np.zeros((8, 8), dtype=np.uint8)
    replacement[1:4, 1:4] = 255
    second = vision_run_pipeline(
        from_run=first["data"]["run_id"],
        inputs={"image": image_ref(replacement)},
    )

    assert second["ok"]
    assert second["data"]["outputs"]["count"] == 1


def test_pipeline_rejects_forward_duplicate_and_unknown_references() -> None:
    source = image_ref(np.zeros((8, 8), dtype=np.uint8))
    forward = vision_run_pipeline(
        steps=[
            {"id": "first", "tool": "vision_count_objects", "args": {"image": {"$ref": "steps.second.images.0"}}},
            {"id": "second", "tool": "vision_threshold", "args": {"image": {"$input": "image"}}},
        ],
        inputs={"image": source},
    )
    duplicate = vision_run_pipeline(
        steps=[
            {"id": "same", "tool": "vision_count_objects", "args": {"image": {"$input": "image"}}},
            {"id": "same", "tool": "vision_count_objects", "args": {"image": {"$input": "image"}}},
        ],
        inputs={"image": source},
    )
    unknown = vision_run_pipeline(
        steps=[{"id": "only", "tool": "vision_count_objects", "args": {"image": {"$input": "missing"}}}],
        inputs={"image": source},
    )

    assert forward["ok"] is False and forward["error"]["code"] == "INVALID_ARGUMENT"
    assert duplicate["ok"] is False and duplicate["error"]["code"] == "INVALID_ARGUMENT"
    assert unknown["ok"] is False and unknown["error"]["code"] == "INVALID_ARGUMENT"


def test_pipeline_rejects_invalid_parameters_and_tools() -> None:
    source = image_ref(np.zeros((8, 8), dtype=np.uint8))
    invalid_value = vision_run_pipeline(
        steps=pipeline_steps(),
        inputs={"image": source},
        parameters=pipeline_parameters(),
        params={"level": 300},
    )
    disallowed = vision_run_pipeline(
        steps=[{"id": "nested", "tool": "vision_run_pipeline", "args": {}}],
        inputs={},
    )

    assert invalid_value["ok"] is False
    assert invalid_value["error"]["code"] == "INVALID_ARGUMENT"
    assert disallowed["ok"] is False
    assert disallowed["error"]["code"] == "INVALID_ARGUMENT"


def test_pipeline_releases_unreturned_intermediates() -> None:
    before = len(STORE)
    result = vision_run_pipeline(
        steps=pipeline_steps(),
        inputs={"image": image_ref(np.full((8, 8), 200, dtype=np.uint8))},
        parameters=pipeline_parameters(),
        outputs={"count": {"$ref": "steps.count.data.count"}},
    )

    assert result["ok"]
    assert len(STORE) == before + 1
