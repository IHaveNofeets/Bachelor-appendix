from __future__ import annotations

import base64
import io
from dataclasses import replace

import numpy as np
from PIL import Image

import vision_mcp.pipeline as pipeline_module
from vision_mcp.pipeline import (
    vision_get_recipe,
    vision_list_recipes,
    vision_run_pipeline,
    vision_run_recipe,
    vision_save_recipe,
)
from vision_mcp.tools.inspection import vision_load_image


def image_ref(array: np.ndarray) -> dict[str, str]:
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    payload = {"base64": base64.b64encode(output.getvalue()).decode("ascii"), "mime_type": "image/png"}
    return {"image_id": vision_load_image(payload)["images"][0]["image_id"]}


def pipeline_definition() -> dict[str, object]:
    return {
        "inputs": {"image": {"description": "Source image"}},
        "parameters": {
            "level": {"type": "integer", "default": 100, "description": "Threshold", "minimum": 0, "maximum": 255},
        },
        "steps": [
            {
                "id": "mask",
                "tool": "vision_threshold",
                "args": {"image": {"$input": "image"}, "threshold": {"$param": "level"}},
            },
            {
                "id": "count",
                "tool": "vision_count_objects",
                "args": {"image": {"$ref": "steps.mask.images.0"}},
            },
        ],
        "outputs": {"count": {"$ref": "steps.count.data.count"}},
    }


def configure_recipe_dir(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        pipeline_module,
        "CONFIG",
        replace(pipeline_module.CONFIG, recipe_dir=tmp_path, allowed_output_roots=(tmp_path,)),
    )


def test_save_from_run_list_get_and_run_recipe(monkeypatch, tmp_path) -> None:
    configure_recipe_dir(monkeypatch, tmp_path)
    source = image_ref(np.full((12, 12), 200, dtype=np.uint8))
    run = vision_run_pipeline(
        steps=pipeline_definition()["steps"],
        inputs={"image": source},
        parameters=pipeline_definition()["parameters"],
        input_descriptions={"image": "Source image"},
        outputs=pipeline_definition()["outputs"],
    )
    saved = vision_save_recipe("intensity-count", "Count bright regions", from_run=run["data"]["run_id"])
    listed = vision_list_recipes()
    fetched = vision_get_recipe("intensity-count")
    rerun = vision_run_recipe("intensity-count", inputs={"image": image_ref(np.zeros((12, 12), dtype=np.uint8))})

    assert run["ok"] and saved["ok"]
    assert saved["data"]["path"] == str(tmp_path / "intensity-count.json")
    assert (tmp_path / "intensity-count.json").exists()
    assert listed["data"]["recipes"][0]["name"] == "intensity-count"
    assert fetched["data"]["recipe"]["steps"][0]["tool"] == "vision_threshold"
    assert rerun["ok"] and rerun["data"]["recipe"] == "intensity-count"
    assert rerun["data"]["outputs"]["count"] == 0


def test_recipe_save_requires_explicit_overwrite_and_supports_full_pipeline(monkeypatch, tmp_path) -> None:
    configure_recipe_dir(monkeypatch, tmp_path)
    definition = pipeline_definition()
    first = vision_save_recipe("static", "Static recipe", pipeline=definition)
    duplicate = vision_save_recipe("static", "Duplicate", pipeline=definition)
    overwritten = vision_save_recipe("static", "Updated", pipeline=definition, overwrite=True)

    assert first["ok"]
    assert duplicate["ok"] is False and duplicate["error"]["code"] == "ALREADY_EXISTS"
    assert overwritten["ok"]
    assert vision_get_recipe("static")["data"]["recipe"]["description"] == "Updated"


def test_recipe_names_and_readonly_mode_are_rejected(monkeypatch, tmp_path) -> None:
    configure_recipe_dir(monkeypatch, tmp_path)
    definition = pipeline_definition()
    invalid_name = vision_save_recipe("../escape", "bad", pipeline=definition)
    monkeypatch.setattr(pipeline_module, "CONFIG", replace(pipeline_module.CONFIG, recipe_readonly=True))
    readonly = vision_save_recipe("blocked", "bad", pipeline=definition)

    assert invalid_name["ok"] is False and invalid_name["error"]["code"] == "INVALID_ARGUMENT"
    assert readonly["ok"] is False and readonly["error"]["code"] == "PERMISSION_DENIED"
    assert not (tmp_path.parent / "escape.json").exists()


def test_recipe_listing_reports_invalid_json_without_touching_it(monkeypatch, tmp_path) -> None:
    configure_recipe_dir(monkeypatch, tmp_path)
    malformed = tmp_path / "broken.json"
    malformed.write_text("not json", encoding="utf-8")
    listed = vision_list_recipes()

    assert listed["ok"]
    assert listed["data"]["recipes"] == [{"name": "broken", "valid": False, "error": "recipe 'broken' is invalid"}]
    assert malformed.exists()
    assert vision_get_recipe("missing")["ok"] is False
