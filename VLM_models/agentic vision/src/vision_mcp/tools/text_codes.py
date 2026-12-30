"""Machine-readable code detection available without model extensions."""

from __future__ import annotations

from typing import Any, Literal

import cv2
import numpy as np

from ..errors import VisionError, failure
from ..schemas import ImageInput
from .common import OperationOutput, artifact_to_rgb, execute, input_ids, resolve


def vision_read_codes(
    image: ImageInput,
    code_types: list[Literal["qr", "barcode"]] | None = None,
) -> dict[str, Any]:
    """Read QR codes and supported OpenCV barcodes with coordinates."""

    try:
        source = resolve(image)
    except VisionError as error:
        return failure(error)
    requested = code_types or ["qr", "barcode"]

    def operation() -> OperationOutput:
        records: list[dict[str, Any]] = []
        rgb = artifact_to_rgb(source)
        if "qr" in requested:
            detector = cv2.QRCodeDetector()
            try:
                found, decoded, points, _ = detector.detectAndDecodeMulti(rgb)
            except cv2.error:
                found, decoded, points = False, [], None
            if found and points is not None:
                for value, polygon in zip(decoded, points):
                    if value:
                        coordinates = np.asarray(polygon, dtype=np.int32)
                        x, y, width, height = cv2.boundingRect(coordinates)
                        records.append({"type": "qr", "value": value, "box": {"x": int(x), "y": int(y), "width": int(width), "height": int(height)}, "polygon": [{"x": int(point[0]), "y": int(point[1])} for point in coordinates]})
        if "barcode" in requested and hasattr(cv2, "barcode_BarcodeDetector"):
            detector_factory = "barcode_BarcodeDetector"
            detector = getattr(cv2, detector_factory)()
            try:
                if hasattr(detector, "detectAndDecodeWithType"):
                    found, decoded, types, points = detector.detectAndDecodeWithType(rgb)
                else:
                    decoded, types, points = detector.detectAndDecode(rgb)
                    found = bool(decoded) and points is not None
            except (AttributeError, cv2.error):
                found, decoded, types, points = False, [], [], None
            if found and points is not None:
                for value, code_type, polygon in zip(decoded, types, points):
                    coordinates = np.asarray(polygon, dtype=np.int32)
                    x, y, width, height = cv2.boundingRect(coordinates)
                    records.append({"type": str(code_type), "value": str(value), "box": {"x": int(x), "y": int(y), "width": int(width), "height": int(height)}})
        return OperationOutput(data={"count": len(records), "codes": records, "requested_types": requested}, parameters={"code_types": requested})

    return execute("vision_read_codes", input_ids(source), operation)


TOOLS = [vision_read_codes]