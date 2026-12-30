from __future__ import annotations

import asyncio
import base64
import io
from typing import Any

import numpy as np
import pytest
from mcp import Client
from PIL import Image

from vision_mcp.server import mcp

EXPECTED_TOOLS = {
    "vision_get_capabilities",
    "vision_load_image",
    "vision_get_image_info",
    "vision_validate_image",
    "vision_measure_quality",
    "vision_histogram",
    "vision_sample_pixels",
    "vision_compare_images",
    "vision_release_image",
    "vision_resize",
    "vision_crop",
    "vision_pad",
    "vision_rotate",
    "vision_flip",
    "vision_translate",
    "vision_affine_transform",
    "vision_perspective_warp",
    "vision_stack_images",
    "vision_tile_image",
    "vision_extract_patches",
    "vision_convert_color",
    "vision_brightness_contrast",
    "vision_gamma",
    "vision_normalize",
    "vision_equalize_histogram",
    "vision_blur",
    "vision_sharpen",
    "vision_denoise",
    "vision_morphology",
    "vision_threshold",
    "vision_edges",
    "vision_gradient",
    "vision_inpaint",
    "vision_connected_components",
    "vision_find_contours",
    "vision_detect_lines",
    "vision_detect_circles",
    "vision_measure_regions",
    "vision_count_objects",
    "vision_detect_keypoints",
    "vision_compute_descriptors",
    "vision_match_features",
    "vision_align_images",
    "vision_find_template",
    "vision_diff_images",
    "vision_stitch_images",
    "vision_draw_annotations",
    "vision_overlay_mask",
    "vision_colorize_mask",
    "vision_redact_regions",
    "vision_make_montage",
    "vision_save_image",
    "vision_read_codes",
    "vision_color_range_mask",
    "vision_split_channels",
    "vision_merge_channels",
    "vision_mask_logic",
    "vision_apply_mask",
    "vision_create_mask",
    "vision_image_arithmetic",
    "vision_region_stats",
    "vision_compare_masks",
    "vision_line_profile",
    "vision_transform_points",
    "vision_distance_transform",
    "vision_watershed",
    "vision_flood_fill",
    "vision_grabcut",
    "vision_kmeans_colors",
    "vision_classify_colors",
    "vision_detect_blobs",
    "vision_contour_ops",
    "vision_run_pipeline",
    "vision_list_tools",
    "vision_save_recipe",
    "vision_list_recipes",
    "vision_get_recipe",
    "vision_run_recipe",
}


def encoded_image(array: np.ndarray) -> str:
    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def image_payload(array: np.ndarray) -> dict[str, str]:
    return {"base64": encoded_image(array), "mime_type": "image/png"}


def reference(result: Any, index: int = 0) -> dict[str, str]:
    return {"image_id": result.structured_content["images"][index]["image_id"]}


def assert_ok(result: Any) -> Any:
    assert result.is_error is False
    assert result.structured_content["ok"] is True, result.structured_content
    return result.structured_content


def isolated_arguments(inputs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    original = inputs["original"]
    mask = inputs["mask"]
    raw = inputs["raw"]
    return {
        "vision_get_capabilities": {},
        "vision_load_image": {"image": raw},
        "vision_get_image_info": {"image": original},
        "vision_validate_image": {"image": original},
        "vision_measure_quality": {"image": original},
        "vision_histogram": {"image": original, "bins": 16},
        "vision_sample_pixels": {"image": original, "points": [{"x": 2, "y": 2}]},
        "vision_compare_images": {"image_a": original, "image_b": original},
        "vision_release_image": {"image_id": original["image_id"]},
        "vision_resize": {"image": original, "width": 64, "height": 64},
        "vision_crop": {"image": original, "box": {"x": 8, "y": 8, "width": 32, "height": 32}},
        "vision_pad": {"image": original, "top": 2, "bottom": 2, "left": 2, "right": 2},
        "vision_rotate": {"image": original, "angle": 90},
        "vision_flip": {"image": original, "direction": "horizontal"},
        "vision_translate": {"image": original, "x": 2, "y": 2},
        "vision_affine_transform": {"image": original, "matrix": [[1, 0, 0], [0, 1, 0]]},
        "vision_perspective_warp": {"image": original, "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
        "vision_stack_images": {"images": [original, original]},
        "vision_tile_image": {"image": original, "tile_width": 32, "tile_height": 32, "include_partial": False},
        "vision_extract_patches": {"image": original, "boxes": [{"x": 0, "y": 0, "width": 16, "height": 16}]},
        "vision_convert_color": {"image": original, "mode": "gray"},
        "vision_brightness_contrast": {"image": original},
        "vision_gamma": {"image": original, "gamma": 1.0},
        "vision_normalize": {"image": original},
        "vision_equalize_histogram": {"image": original},
        "vision_blur": {"image": original},
        "vision_sharpen": {"image": original},
        "vision_denoise": {"image": original},
        "vision_morphology": {"image": mask, "operation": "open"},
        "vision_threshold": {"image": original, "threshold": 128},
        "vision_edges": {"image": original},
        "vision_gradient": {"image": original},
        "vision_inpaint": {"image": original, "mask": mask},
        "vision_connected_components": {"image": mask, "return_label_image": True},
        "vision_find_contours": {"image": mask},
        "vision_detect_lines": {"image": mask},
        "vision_detect_circles": {"image": mask},
        "vision_measure_regions": {"image": mask},
        "vision_count_objects": {"image": mask},
        "vision_detect_keypoints": {"image": original},
        "vision_compute_descriptors": {"image": original},
        "vision_match_features": {"image_a": original, "image_b": original},
        "vision_align_images": {"reference": original, "moving": original, "method": "sift", "min_matches": 4},
        "vision_find_template": {"template": original, "image": original, "threshold": 0.99},
        "vision_diff_images": {"image_a": original, "image_b": original},
        "vision_stitch_images": {"images": [original, original], "offsets": [{"x": 0, "y": 0}, {"x": 16, "y": 0}]},
        "vision_draw_annotations": {"image": original, "annotations": [{"type": "box", "box": {"x": 1, "y": 1, "width": 10, "height": 10}}]},
        "vision_overlay_mask": {"image": original, "mask": mask},
        "vision_colorize_mask": {"image": mask},
        "vision_redact_regions": {"image": original, "boxes": [{"x": 1, "y": 1, "width": 10, "height": 10}]},
        "vision_make_montage": {"images": [original, mask], "columns": 2},
        "vision_save_image": {"image": original},
        "vision_read_codes": {"image": original},
        "vision_color_range_mask": {"image": original, "ranges": [{"lower": [0, 0, 100], "upper": [179, 255, 255]}]},
        "vision_split_channels": {"image": original, "color_space": "hsv"},
        "vision_merge_channels": {"images": [original, mask, original]},
        "vision_mask_logic": {"masks": [mask, mask], "operation": "and"},
        "vision_apply_mask": {"image": original, "mask": mask},
        "vision_create_mask": {"width": 32, "height": 32, "boxes": [{"x": 1, "y": 1, "width": 10, "height": 10}]},
        "vision_image_arithmetic": {"image_a": original, "image_b": mask, "operation": "blend"},
        "vision_region_stats": {"image": original, "mask": mask},
        "vision_compare_masks": {"mask_a": mask, "mask_b": mask, "return_visualization": True},
        "vision_line_profile": {"image": original, "start": {"x": 0, "y": 0}, "end": {"x": 50, "y": 50}},
        "vision_transform_points": {"points": [{"x": 1, "y": 2}], "scale_x": 2},
        "vision_distance_transform": {"image": mask, "return_markers": True},
        "vision_watershed": {"image": mask},
        "vision_flood_fill": {"image": original, "seeds": [{"x": 80, "y": 80}]},
        "vision_grabcut": {"image": original, "box": {"x": 30, "y": 30, "width": 100, "height": 100}},
        "vision_kmeans_colors": {"image": original, "k": 3},
        "vision_classify_colors": {"image": original, "palette": [{"name": "white", "color": [255, 255, 255]}, {"name": "black", "color": [0, 0, 0]}]},
        "vision_detect_blobs": {"image": mask},
        "vision_contour_ops": {"image": mask, "operation": "convex_hull"},
        "vision_run_pipeline": {
            "steps": [{"id": "threshold", "tool": "vision_threshold", "args": {"image": {"$input": "image"}}}],
            "inputs": {"image": original},
        },
        "vision_list_tools": {},
        "vision_save_recipe": {
            "name": "contract-smoke",
            "description": "Contract smoke recipe",
            "pipeline": {"inputs": {"image": {"description": "Source"}}, "steps": [{"id": "threshold", "tool": "vision_threshold", "args": {"image": {"$input": "image"}}}], "outputs": {"mask": {"$ref": "steps.threshold.images.0"}}},
        },
        "vision_list_recipes": {},
        "vision_get_recipe": {"name": "contract-smoke"},
        "vision_run_recipe": {"name": "contract-smoke", "inputs": {"image": original}},
    }


@pytest.mark.anyio
@pytest.mark.parametrize("tool_name", sorted(EXPECTED_TOOLS))
async def test_each_core_tool_isolated(tool_name: str) -> None:
    rng = np.random.default_rng(21)
    visual = (rng.random((160, 160)) * 255).astype(np.uint8)
    visual[40:120, 70:90] = 255
    visual[70:90, 40:120] = 255
    mask_array = np.zeros((160, 160), dtype=np.uint8)
    mask_array[40:120, 70:90] = 255
    mask_array[70:90, 40:120] = 255

    async with Client(mcp) as client:
        loaded = await client.call_tool("vision_load_image", {"image": image_payload(visual)})
        mask_loaded = await client.call_tool("vision_load_image", {"image": image_payload(mask_array)})
        inputs = {
            "raw": image_payload(visual),
            "original": reference(loaded),
            "mask": reference(mask_loaded),
        }
        arguments = isolated_arguments(inputs)[tool_name]
        if tool_name in {"vision_get_recipe", "vision_run_recipe"}:
            saved = await client.call_tool(
                "vision_save_recipe",
                isolated_arguments(inputs)["vision_save_recipe"],
            )
            assert saved.structured_content["ok"] is True, saved.structured_content
        result = await client.call_tool(tool_name, arguments)

    assert result.is_error is False, (tool_name, result.content)
    assert result.structured_content["ok"] is True, (tool_name, result.structured_content)
    if tool_name in {"vision_save_recipe", "vision_get_recipe", "vision_run_recipe"}:
        from pathlib import Path

        Path(".recipes/contract-smoke.json").unlink(missing_ok=True)


@pytest.mark.anyio
async def test_every_core_tool_is_discoverable() -> None:
    async with Client(mcp) as client:
        listing = await client.list_tools()

    names = {tool.name for tool in listing.tools}
    assert names == EXPECTED_TOOLS
    assert all(tool.input_schema.get("type") == "object" for tool in listing.tools)


def _undocumented_fields(schema: dict[str, Any], path: str = "") -> list[str]:
    missing: list[str] = []
    for name, child in schema.get("properties", {}).items():
        child_path = f"{path}.{name}" if path else name
        if not child.get("description"):
            missing.append(child_path)
        missing.extend(_undocumented_fields(child, child_path))
    for name, child in schema.get("$defs", {}).items():
        missing.extend(_undocumented_fields(child, f"$defs.{name}"))
    return missing


@pytest.mark.anyio
async def test_tools_are_self_describing() -> None:
    async with Client(mcp) as client:
        listing = await client.list_tools()

    assert all(tool.description and len(tool.description) >= 120 for tool in listing.tools)
    assert all(not _undocumented_fields(tool.input_schema) for tool in listing.tools)
    assert all(tool.output_schema is not None for tool in listing.tools)


@pytest.mark.anyio
async def test_every_core_tool_works_through_one_mcp_session() -> None:
    rng = np.random.default_rng(12)
    array = (rng.random((64, 64)) * 255).astype(np.uint8)
    array[20:44, 20:44] = 255
    mask_array = np.zeros((64, 64), dtype=np.uint8)
    mask_array[20:44, 20:44] = 255

    async with Client(mcp) as client:
        loaded = await client.call_tool("vision_load_image", {"image": image_payload(array)})
        original = reference(loaded)
        mask_loaded = await client.call_tool("vision_load_image", {"image": image_payload(mask_array)})
        mask = reference(mask_loaded)

        assert_ok(await client.call_tool("vision_get_capabilities", {}))
        info, quality = await asyncio.gather(
            client.call_tool("vision_get_image_info", {"image": original}),
            client.call_tool("vision_measure_quality", {"image": original}),
        )
        assert_ok(info)
        assert_ok(quality)
        assert_ok(await client.call_tool("vision_validate_image", {"image": original}))
        assert_ok(await client.call_tool("vision_histogram", {"image": original, "bins": 16}))
        assert_ok(await client.call_tool("vision_sample_pixels", {"image": original, "points": [{"x": 2, "y": 2}]}))
        assert_ok(await client.call_tool("vision_compare_images", {"image_a": original, "image_b": original}))

        resized = await client.call_tool("vision_resize", {"image": original, "width": 32, "height": 32})
        cropped = await client.call_tool("vision_crop", {"image": original, "box": {"x": 8, "y": 8, "width": 32, "height": 32}})
        assert_ok(resized)
        assert_ok(cropped)
        crop = reference(cropped)
        assert_ok(await client.call_tool("vision_pad", {"image": original, "top": 2, "bottom": 2, "left": 2, "right": 2}))
        assert_ok(await client.call_tool("vision_rotate", {"image": original, "angle": 90}))
        assert_ok(await client.call_tool("vision_flip", {"image": original, "direction": "horizontal"}))
        assert_ok(await client.call_tool("vision_translate", {"image": original, "x": 2, "y": 2}))
        assert_ok(await client.call_tool("vision_affine_transform", {"image": original, "matrix": [[1, 0, 0], [0, 1, 0]]}))
        assert_ok(await client.call_tool("vision_perspective_warp", {"image": original, "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}))
        assert_ok(await client.call_tool("vision_stack_images", {"images": [original, original]}))
        tiles = await client.call_tool("vision_tile_image", {"image": original, "tile_width": 32, "tile_height": 32, "include_partial": False})
        assert_ok(tiles)
        assert_ok(await client.call_tool("vision_extract_patches", {"image": original, "boxes": [{"x": 0, "y": 0, "width": 16, "height": 16}]}))
        gray = await client.call_tool("vision_convert_color", {"image": original, "mode": "gray"})
        assert_ok(gray)

        for name, arguments in [
            ("vision_brightness_contrast", {"image": original}),
            ("vision_gamma", {"image": original, "gamma": 1.0}),
            ("vision_normalize", {"image": original}),
            ("vision_equalize_histogram", {"image": original}),
            ("vision_blur", {"image": original}),
            ("vision_sharpen", {"image": original}),
            ("vision_denoise", {"image": original}),
            ("vision_morphology", {"image": mask, "operation": "open"}),
            ("vision_edges", {"image": original}),
        ]:
            result = await client.call_tool(name, arguments)
            assert result.structured_content["ok"] is True, (name, result.structured_content)
        threshold = await client.call_tool("vision_threshold", {"image": original, "threshold": 128})
        assert_ok(threshold)
        threshold_mask = reference(threshold)
        gradient = await client.call_tool("vision_gradient", {"image": original})
        assert_ok(gradient)
        assert_ok(await client.call_tool("vision_inpaint", {"image": original, "mask": mask}))

        for name, arguments in [
            ("vision_connected_components", {"image": threshold_mask, "return_label_image": True}),
            ("vision_find_contours", {"image": threshold_mask}),
            ("vision_detect_lines", {"image": threshold_mask}),
            ("vision_detect_circles", {"image": threshold_mask}),
            ("vision_measure_regions", {"image": threshold_mask}),
            ("vision_count_objects", {"image": threshold_mask}),
        ]:
            result = await client.call_tool(name, arguments)
            assert result.structured_content["ok"] is True, (name, result.structured_content)

        for name, arguments in [
            ("vision_detect_keypoints", {"image": original}),
            ("vision_compute_descriptors", {"image": original}),
            ("vision_match_features", {"image_a": original, "image_b": original}),
            ("vision_align_images", {"reference": original, "moving": original, "method": "sift", "min_matches": 4}),
            ("vision_find_template", {"template": crop, "image": original, "threshold": 0.5}),
            ("vision_diff_images", {"image_a": original, "image_b": original}),
            ("vision_stitch_images", {"images": [original, original], "offsets": [{"x": 0, "y": 0}, {"x": 16, "y": 0}]}),
        ]:
            assert_ok(await client.call_tool(name, arguments))

        for name, arguments in [
            ("vision_draw_annotations", {"image": original, "annotations": [{"type": "box", "box": {"x": 1, "y": 1, "width": 10, "height": 10}}]}),
            ("vision_overlay_mask", {"image": original, "mask": mask}),
            ("vision_colorize_mask", {"image": mask}),
            ("vision_redact_regions", {"image": original, "boxes": [{"x": 1, "y": 1, "width": 10, "height": 10}]}),
            ("vision_make_montage", {"images": [original, crop], "columns": 2}),
            ("vision_save_image", {"image": original}),
            ("vision_read_codes", {"image": original}),
        ]:
            assert_ok(await client.call_tool(name, arguments))

        assert_ok(await client.call_tool("vision_release_image", {"image_id": original["image_id"]}))


@pytest.mark.anyio
async def test_mcp_errors_are_structured_and_inputs_remain_immutable() -> None:
    array = np.full((4, 4), 90, dtype=np.uint8)
    async with Client(mcp) as client:
        loaded = await client.call_tool("vision_load_image", {"image": image_payload(array)})
        original = reference(loaded)
        before = assert_ok(await client.call_tool("vision_get_image_info", {"image": original}))
        missing = await client.call_tool("vision_get_image_info", {"image": {"image_id": "img_missing"}})
        invalid = await client.call_tool("vision_crop", {"image": original, "box": {"x": 100, "y": 100, "width": 2, "height": 2}})
        after = assert_ok(await client.call_tool("vision_get_image_info", {"image": original}))

    assert missing.structured_content["ok"] is False
    assert missing.is_error is True
    assert missing.structured_content["error"]["code"] == "ARTIFACT_NOT_FOUND"
    assert invalid.structured_content["ok"] is False
    assert invalid.is_error is True
    assert invalid.structured_content["error"]["code"] == "INVALID_ARGUMENT"
    assert before["data"]["source_hash"] == after["data"]["source_hash"]