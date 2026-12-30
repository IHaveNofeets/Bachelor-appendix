"""Runtime limits and local input policy."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MAX_PIXELS = 25_000_000
DEFAULT_MAX_INPUT_BYTES = 50_000_000
DEFAULT_MAX_ARTIFACTS = 256
DEFAULT_MAX_OUTPUT_BYTES = 50_000_000
DEFAULT_MAX_INLINE_BYTES = 2_000_000
DEFAULT_MAX_PREVIEW_SIDE = 768
DEFAULT_MAX_PREVIEWS = 4
DEFAULT_MAX_PIPELINE_STEPS = 50
DEFAULT_MAX_RECIPE_BYTES = 256_000
DEFAULT_MAX_RUNS = 50
DEFAULT_ALLOWED_INPUT_ROOTS = (Path.cwd().resolve(),)
DEFAULT_ALLOWED_OUTPUT_ROOTS = (Path.cwd().resolve(),)
DEFAULT_RECIPE_DIR = Path.cwd().resolve() / ".recipes"


@dataclass(frozen=True, slots=True)
class VisionConfig:
    """Configuration shared by all tools."""

    max_pixels: int = DEFAULT_MAX_PIXELS
    max_input_bytes: int = DEFAULT_MAX_INPUT_BYTES
    max_artifacts: int = DEFAULT_MAX_ARTIFACTS
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    max_inline_bytes: int = DEFAULT_MAX_INLINE_BYTES
    max_preview_side: int = DEFAULT_MAX_PREVIEW_SIDE
    max_previews: int = DEFAULT_MAX_PREVIEWS
    max_pipeline_steps: int = DEFAULT_MAX_PIPELINE_STEPS
    max_recipe_bytes: int = DEFAULT_MAX_RECIPE_BYTES
    max_runs: int = DEFAULT_MAX_RUNS
    allowed_input_roots: tuple[Path, ...] = DEFAULT_ALLOWED_INPUT_ROOTS
    allowed_output_roots: tuple[Path, ...] = DEFAULT_ALLOWED_OUTPUT_ROOTS
    recipe_dir: Path = DEFAULT_RECIPE_DIR
    recipe_readonly: bool = False

    @classmethod
    def from_environment(cls) -> VisionConfig:
        roots = os.environ.get("VISION_ALLOWED_INPUT_ROOTS", "")
        allowed_roots = tuple(
            Path(item).expanduser().resolve()
            for item in roots.split(os.pathsep)
            if item
        )
        output_roots = os.environ.get("VISION_ALLOWED_OUTPUT_ROOTS", "")
        allowed_output_roots = tuple(
            Path(item).expanduser().resolve()
            for item in output_roots.split(os.pathsep)
            if item
        )
        return cls(
            max_pixels=int(os.environ.get("VISION_MAX_PIXELS", DEFAULT_MAX_PIXELS)),
            max_input_bytes=int(
                os.environ.get("VISION_MAX_INPUT_BYTES", DEFAULT_MAX_INPUT_BYTES)
            ),
            max_artifacts=int(
                os.environ.get("VISION_MAX_ARTIFACTS", DEFAULT_MAX_ARTIFACTS)
            ),
            max_output_bytes=int(
                os.environ.get("VISION_MAX_OUTPUT_BYTES", DEFAULT_MAX_OUTPUT_BYTES)
            ),
            max_inline_bytes=int(
                os.environ.get("VISION_MAX_INLINE_BYTES", DEFAULT_MAX_INLINE_BYTES)
            ),
            max_preview_side=int(
                os.environ.get("VISION_MAX_PREVIEW_SIDE", DEFAULT_MAX_PREVIEW_SIDE)
            ),
            max_previews=int(
                os.environ.get("VISION_MAX_PREVIEWS", DEFAULT_MAX_PREVIEWS)
            ),
            max_pipeline_steps=int(
                os.environ.get("VISION_MAX_PIPELINE_STEPS", DEFAULT_MAX_PIPELINE_STEPS)
            ),
            max_recipe_bytes=int(
                os.environ.get("VISION_MAX_RECIPE_BYTES", DEFAULT_MAX_RECIPE_BYTES)
            ),
            max_runs=int(os.environ.get("VISION_MAX_RUNS", DEFAULT_MAX_RUNS)),
            allowed_input_roots=allowed_roots or DEFAULT_ALLOWED_INPUT_ROOTS,
            allowed_output_roots=allowed_output_roots or DEFAULT_ALLOWED_OUTPUT_ROOTS,
            recipe_dir=Path(
                os.environ.get("VISION_RECIPE_DIR", str(DEFAULT_RECIPE_DIR))
            ).expanduser().resolve(),
            recipe_readonly=os.environ.get("VISION_RECIPE_READONLY", "0") == "1",
        )