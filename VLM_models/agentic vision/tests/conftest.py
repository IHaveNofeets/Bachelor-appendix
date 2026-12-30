from __future__ import annotations

import pytest

from vision_mcp.runtime import reset_runtime


@pytest.fixture(autouse=True)
def clean_runtime() -> None:
    reset_runtime()