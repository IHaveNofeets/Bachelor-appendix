"""Runtime capability reporting."""

from __future__ import annotations

from typing import Any

import cv2

from .. import __version__
from ..runtime import CONFIG


def vision_get_capabilities() -> dict[str, Any]:
    """Report supported formats, runtime limits, optional dependencies, and core capabilities."""

    return {
        "ok": True,
        "images": [],
        "data": {
            "server_version": __version__,
            "formats": ["image/png", "image/jpeg", "image/webp", "image/tiff"],
            "limits": {
                "max_pixels": CONFIG.max_pixels,
                "max_input_bytes": CONFIG.max_input_bytes,
                "max_artifacts": CONFIG.max_artifacts,
                "max_output_bytes": CONFIG.max_output_bytes,
                "max_inline_bytes": CONFIG.max_inline_bytes,
                "max_preview_side": CONFIG.max_preview_side,
                "max_previews": CONFIG.max_previews,
                "max_pipeline_steps": CONFIG.max_pipeline_steps,
                "max_recipe_bytes": CONFIG.max_recipe_bytes,
                "max_runs": CONFIG.max_runs,
            },
            "dependencies": {
                "sift": hasattr(cv2, "SIFT_create"),
                "barcode": hasattr(cv2, "barcode_BarcodeDetector"),
            },
            "recipes": {
                "directory": str(CONFIG.recipe_dir),
                "readonly": CONFIG.recipe_readonly,
            },
            "extensions": [],
        },
        "warnings": [],
        "provenance": {
            "tool": "vision_get_capabilities",
            "tool_version": __version__,
            "inputs": [],
            "deterministic": True,
        },
    }


TOOLS = [vision_get_capabilities]
