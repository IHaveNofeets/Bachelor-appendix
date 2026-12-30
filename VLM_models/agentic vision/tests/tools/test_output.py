from __future__ import annotations

from pathlib import Path

import numpy as np

from vision_mcp.tools.inspection import vision_load_image
from vision_mcp.tools.output import (
    vision_colorize_mask,
    vision_draw_annotations,
    vision_make_montage,
    vision_overlay_mask,
    vision_redact_regions,
    vision_save_image,
)
from vision_mcp.tools.text_codes import vision_read_codes


def _png(array: np.ndarray) -> str:
    import base64
    import io

    from PIL import Image

    output = io.BytesIO()
    Image.fromarray(array).save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def image_id(array: np.ndarray) -> str:
    return vision_load_image({"base64": _png(array), "mime_type": "image/png"})["images"][0]["image_id"]


def test_annotations_masks_redaction_and_colorization() -> None:
    image = image_id(np.zeros((32, 32, 3), dtype=np.uint8))
    mask_array = np.zeros((32, 32), dtype=np.uint8)
    mask_array[8:24, 8:24] = 255
    mask = image_id(mask_array)
    annotated = vision_draw_annotations({"image_id": image}, [{"type": "box", "box": {"x": 2, "y": 2, "width": 10, "height": 10}}, {"type": "point", "point": {"x": 15, "y": 15}}])
    overlay = vision_overlay_mask({"image_id": image}, {"image_id": mask})
    colorized = vision_colorize_mask({"image_id": mask})
    redacted = vision_redact_regions({"image_id": image}, boxes=[{"x": 4, "y": 4, "width": 8, "height": 8}], method="fill")

    assert annotated["data"]["annotation_count"] == 2
    assert overlay["images"][0]["channels"] == 3
    assert colorized["images"][0]["color_space"] == "srgb"
    assert redacted["data"]["redacted_regions"] > 0


def test_annotations_can_be_created_from_regions() -> None:
    image = image_id(np.zeros((32, 32, 3), dtype=np.uint8))
    result = vision_draw_annotations(
        {"image_id": image},
        [],
        regions=[{"id": 4, "box": {"x": 2, "y": 2, "width": 10, "height": 10}}],
        label_template="OBJ {id}",
    )
    invalid = vision_draw_annotations(
        {"image_id": image},
        [],
        regions=[{"id": 4}],
    )

    assert result["ok"]
    assert result["data"]["annotation_count"] == 1
    assert result["data"]["region_count"] == 1
    assert invalid["ok"] is False


def test_montage_and_save_are_usable() -> None:
    first = image_id(np.zeros((8, 8, 3), dtype=np.uint8))
    second = image_id(np.ones((8, 8, 3), dtype=np.uint8) * 255)
    montage = vision_make_montage([{"image_id": first}, {"image_id": second}], labels=["zero", "one"], columns=2, cell_width=16, cell_height=16)
    target = Path("artifacts/test-output.png")
    saved = vision_save_image({"image_id": first}, output_path=str(target))

    assert montage["images"][0]["width"] == 40
    assert saved["data"]["bytes"] > 0
    assert target.exists()
    target.unlink()


def test_code_reader_returns_structured_empty_result_for_plain_image() -> None:
    image = image_id(np.zeros((24, 24), dtype=np.uint8))
    result = vision_read_codes({"image_id": image}, code_types=["qr"])

    assert result["ok"]
    assert result["data"]["count"] == 0
    assert result["data"]["requested_types"] == ["qr"]