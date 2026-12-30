"""Shared raw tool registry used by MCP registration and pipeline execution."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .tools.analysis import TOOLS as ANALYSIS_TOOLS
from .tools.capabilities import TOOLS as CAPABILITY_TOOLS
from .tools.classical import TOOLS as CLASSICAL_TOOLS
from .tools.enhancement import TOOLS as ENHANCEMENT_TOOLS
from .tools.features import TOOLS as FEATURE_TOOLS
from .tools.geometry import TOOLS as GEOMETRY_TOOLS
from .tools.inspection import TOOLS as INSPECTION_TOOLS
from .tools.masks import TOOLS as MASK_TOOLS
from .tools.output import TOOLS as OUTPUT_TOOLS
from .tools.segmentation import TOOLS as SEGMENTATION_TOOLS
from .tools.text_codes import TOOLS as TEXT_CODE_TOOLS


def _callables(*groups: list[Any]) -> list[Callable[..., Any]]:
    return [tool for group in groups for tool in group]


BASE_TOOLS = _callables(
    CAPABILITY_TOOLS,
    INSPECTION_TOOLS,
    GEOMETRY_TOOLS,
    ENHANCEMENT_TOOLS,
    MASK_TOOLS,
    SEGMENTATION_TOOLS,
    CLASSICAL_TOOLS,
    ANALYSIS_TOOLS,
    FEATURE_TOOLS,
    OUTPUT_TOOLS,
    TEXT_CODE_TOOLS,
)

from .pipeline import (
    PIPELINE_TOOLS,
    vision_get_recipe,
    vision_list_recipes,
    vision_list_tools,
    vision_run_pipeline,
    vision_run_recipe,
    vision_save_recipe,
)

TOOLS: list[Callable[..., Any]] = [
    *BASE_TOOLS,
    vision_run_pipeline,
    vision_list_tools,
    vision_save_recipe,
    vision_list_recipes,
    vision_get_recipe,
    vision_run_recipe,
]
TOOL_MAP = {tool.__name__: tool for tool in TOOLS}
PIPELINE_TOOL_NAMES = frozenset(PIPELINE_TOOLS)
PIPELINE_ALLOWED_TOOLS = {
    name for name in TOOL_MAP if name not in PIPELINE_TOOL_NAMES
}
