"""Immutable in-memory image artifacts."""

from __future__ import annotations

import hashlib
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .config import VisionConfig
from .errors import VisionError
from .image_io import channel_count, color_space_for, decode_image, read_image_path
from .schemas import ImageInput, ImageRef


@dataclass(frozen=True, slots=True)
class ImageArtifact:
    image_id: str
    array: np.ndarray
    mime_type: str
    color_space: str
    source_hash: str
    created_at: str
    warnings: tuple[dict[str, str], ...] = ()

    def ref(self) -> ImageRef:
        height, width = self.array.shape[:2]
        channels = channel_count(self.array)
        return ImageRef(
            image_id=self.image_id,
            mime_type=self.mime_type,
            width=width,
            height=height,
            channels=channels,
            color_space=self.color_space,
            has_alpha=channels == 4,
            resource_uri=f"vision://image/{self.image_id}",
        )


class ArtifactStore:
    """Thread-safe store that never exposes writable source arrays."""

    def __init__(self, config: VisionConfig | None = None) -> None:
        self.config = config or VisionConfig.from_environment()
        self._artifacts: dict[str, ImageArtifact] = {}
        self._lock = threading.RLock()

    def put(
        self,
        array: np.ndarray,
        *,
        mime_type: str = "image/png",
        color_space: str | None = None,
        warnings: list[dict[str, str]] | tuple[dict[str, str], ...] = (),
    ) -> ImageArtifact:
        source = np.asarray(array)
        normalized = np.array(source, copy=not source.flags.c_contiguous, order="C")
        if normalized.flags.writeable:
            normalized = normalized.copy()
        if normalized.ndim not in {2, 3} or (normalized.ndim == 3 and normalized.shape[2] not in {1, 3, 4}):
            raise VisionError("INVALID_IMAGE", "image must be grayscale, RGB, or RGBA")
        if normalized.shape[0] * normalized.shape[1] > self.config.max_pixels:
            raise VisionError("LIMIT_EXCEEDED", "image exceeds the configured pixel limit")
        normalized.setflags(write=False)
        with self._lock:
            if len(self._artifacts) >= self.config.max_artifacts:
                raise VisionError("LIMIT_EXCEEDED", "artifact store capacity has been reached")
            image_id = f"img_{uuid.uuid4().hex}"
            artifact = ImageArtifact(
                image_id=image_id,
                array=normalized,
                mime_type=mime_type,
                color_space=color_space or color_space_for(normalized),
                source_hash=hashlib.sha256(normalized.tobytes()).hexdigest(),
                created_at=datetime.now(UTC).isoformat(),
                warnings=tuple(warnings),
            )
            self._artifacts[image_id] = artifact
            return artifact

    def get(self, image_id: str) -> ImageArtifact:
        with self._lock:
            try:
                return self._artifacts[image_id]
            except KeyError as exc:
                raise VisionError("ARTIFACT_NOT_FOUND", f"image artifact {image_id!r} was not found") from exc

    def release(self, image_id: str) -> None:
        with self._lock:
            if image_id not in self._artifacts:
                raise VisionError("ARTIFACT_NOT_FOUND", f"image artifact {image_id!r} was not found")
            del self._artifacts[image_id]

    def clear(self) -> None:
        with self._lock:
            self._artifacts.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._artifacts)

    def ensure_capacity(self, count: int) -> None:
        if count < 0:
            raise VisionError("INVALID_ARGUMENT", "artifact capacity request cannot be negative")
        with self._lock:
            available = self.config.max_artifacts - len(self._artifacts)
            if count > available:
                raise VisionError(
                    "LIMIT_EXCEEDED",
                    "artifact store cannot hold all requested outputs",
                    details={"requested": count, "available": max(0, available)},
                )

    def resolve(self, image: ImageInput) -> ImageArtifact:
        if image.image_id is not None:
            return self.get(image.image_id)
        if image.base64 is not None:
            import base64

            try:
                raw = base64.b64decode(image.base64, validate=True)
            except ValueError as exc:
                raise VisionError("INVALID_IMAGE", "base64 image data is invalid") from exc
            array, detected_mime, warnings = decode_image(raw, config=self.config)
            return self.put(
                array,
                mime_type=image.mime_type or detected_mime,
                warnings=warnings,
            )
        assert image.uri is not None
        uri = image.uri
        if uri.startswith("file://"):
            from urllib.parse import unquote, urlparse

            parsed = urlparse(uri)
            path = Path(unquote(parsed.path))
        else:
            path = Path(uri)
        array, detected_mime, warnings = read_image_path(path, config=self.config)
        return self.put(array, mime_type=detected_mime, warnings=warnings)


STORE = ArtifactStore()


def image_result(artifact: ImageArtifact) -> dict[str, Any]:
    return artifact.ref().model_dump(exclude_none=True)