"""Bounded in-memory state for pipeline definitions."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from .config import VisionConfig
from .errors import VisionError


@dataclass(frozen=True, slots=True)
class PipelineRun:
    run_id: str
    definition: dict[str, Any]
    inputs: dict[str, dict[str, Any]]
    params: dict[str, Any]
    created_at: str


class PipelineRunStore:
    """Keep recent pipeline definitions without retaining generated images."""

    def __init__(self, config: VisionConfig | None = None) -> None:
        self.config = config or VisionConfig.from_environment()
        self._runs: dict[str, PipelineRun] = {}
        self._lock = threading.RLock()

    def put(
        self,
        definition: dict[str, Any],
        inputs: dict[str, dict[str, Any]],
        params: dict[str, Any],
    ) -> PipelineRun:
        with self._lock:
            run = PipelineRun(
                run_id=f"run_{uuid.uuid4().hex}",
                definition=definition,
                inputs=inputs,
                params=params,
                created_at=datetime.now(UTC).isoformat(),
            )
            self._runs[run.run_id] = run
            while len(self._runs) > self.config.max_runs:
                oldest = next(iter(self._runs))
                del self._runs[oldest]
            return run

    def get(self, run_id: str) -> PipelineRun:
        with self._lock:
            try:
                return self._runs[run_id]
            except KeyError as exc:
                raise VisionError("RUN_NOT_FOUND", f"pipeline run {run_id!r} was not found") from exc

    def clear(self) -> None:
        with self._lock:
            self._runs.clear()


RUNS = PipelineRunStore()
