"""Shared process runtime used by the MCP tool modules."""

from .artifacts import STORE
from .pipeline_runtime import RUNS

CONFIG = STORE.config


def reset_runtime() -> None:
    STORE.clear()
    RUNS.clear()