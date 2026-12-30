from __future__ import annotations

import base64
import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from PIL import Image

from vision_mcp.artifacts import ArtifactStore
from vision_mcp.config import VisionConfig
from vision_mcp.errors import VisionError
from vision_mcp.schemas import ImageInput


def test_artifacts_are_read_only_and_limits_are_enforced() -> None:
    store = ArtifactStore(VisionConfig(max_pixels=4, max_artifacts=1))
    artifact = store.put(np.zeros((2, 2), dtype=np.uint8))

    assert artifact.array.flags.writeable is False
    with pytest.raises(ValueError):
        artifact.array[0, 0] = 1
    with pytest.raises(VisionError, match="capacity"):
        store.put(np.zeros((1, 1), dtype=np.uint8))
    with pytest.raises(VisionError, match="pixel limit"):
        ArtifactStore(VisionConfig(max_pixels=1)).put(np.zeros((2, 2), dtype=np.uint8))


def test_artifact_store_handles_concurrent_puts() -> None:
    store = ArtifactStore(VisionConfig(max_pixels=100, max_artifacts=16))

    with ThreadPoolExecutor(max_workers=4) as executor:
        artifacts = list(executor.map(lambda value: store.put(np.full((2, 2), value, dtype=np.uint8)), range(8)))

    assert len(artifacts) == 8
    assert len({artifact.image_id for artifact in artifacts}) == 8
    assert len(store) == 8


def _image_input(image: Image.Image, **save_kwargs: object) -> ImageInput:
    output = io.BytesIO()
    image.save(output, format="PNG", **save_kwargs)
    return ImageInput(
        base64=base64.b64encode(output.getvalue()).decode("ascii"),
        mime_type="image/png",
    )


def test_decode_applies_exif_orientation() -> None:
    image = Image.fromarray(np.asarray([[[255, 0, 0], [0, 0, 255]]], dtype=np.uint8))
    exif = image.getexif()
    exif[274] = 6
    output = io.BytesIO()
    image.save(output, format="JPEG", exif=exif.tobytes())

    store = ArtifactStore(VisionConfig())
    artifact = store.resolve(
        ImageInput(
            base64=base64.b64encode(output.getvalue()).decode("ascii"),
            mime_type="image/jpeg",
        )
    )

    assert artifact.array.shape[:2] == (2, 1)
    assert {warning["code"] for warning in artifact.warnings} == {"EXIF_ORIENTATION_APPLIED"}


def test_decode_scales_16_bit_png_to_eight_bit() -> None:
    image = Image.fromarray(np.asarray([[0, 65535]], dtype=np.uint16))
    artifact = ArtifactStore(VisionConfig()).resolve(_image_input(image))

    assert artifact.array.dtype == np.uint8
    assert artifact.array.tolist() == [[0, 255]]
    assert {warning["code"] for warning in artifact.warnings} == {"BIT_DEPTH_REDUCED"}


def test_decode_preserves_palette_transparency() -> None:
    image = Image.new("P", (1, 1), color=0)
    image.putpalette([255, 0, 0, 0, 255, 0])
    image.info["transparency"] = 0

    artifact = ArtifactStore(VisionConfig()).resolve(_image_input(image))

    assert artifact.array.shape == (1, 1, 4)
    assert artifact.array[0, 0].tolist() == [255, 0, 0, 0]