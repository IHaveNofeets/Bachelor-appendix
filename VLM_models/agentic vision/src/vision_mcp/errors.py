"""Stable errors returned by vision tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class VisionError(Exception):
    """An expected, agent-actionable tool failure."""

    code: str
    message: str
    retryable: bool = False
    details: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        Exception.__init__(self, self.message)

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "details": self.details or {},
        }


def failure(error: VisionError) -> dict[str, Any]:
    """Build the common failure envelope."""

    return {"ok": False, "error": error.as_dict()}


def invalid_argument(message: str, **details: Any) -> VisionError:
    return VisionError("INVALID_ARGUMENT", message, details=details)