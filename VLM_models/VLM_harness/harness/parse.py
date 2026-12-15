import json
import re
from dataclasses import dataclass

COORD_FORMATS = ("norm1000", "norm1", "pixel")
BBOX_ORDERS = ("xyxy", "yxyx")


@dataclass
class Detection:
    label: str
    bbox: list[float]  # [x1, y1, x2, y2] in pixels of the original image
    partial: bool | None = None  # None = the model gave no (valid) partial flag
    letter: str | None = None  # None = the model gave no valid letter string


def parse_partial(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return None


def parse_letter(value) -> str | None:
    return value.strip() if isinstance(value, str) else None


def extract_json(text: str):
    # Drop reasoning blocks; some chat templates emit only the closing tag.
    if "</think>" in text:
        text = text.split("</think>")[-1]
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        raise ValueError("no JSON found in response")
    obj, _ = json.JSONDecoder().raw_decode(text[min(starts):])
    return obj


def parse_detections(
    text: str,
    coord_format: str,
    image_size: tuple[int, int],
    sent_size: tuple[int, int] | None = None,
    bbox_order: str = "xyxy",
) -> tuple[list[Detection], list[str]]:
    """Parse a model response into pixel-space detections; returns (detections, per-item problems)."""
    if bbox_order not in BBOX_ORDERS:
        raise ValueError(f"unknown bbox_order {bbox_order!r}, expected one of {BBOX_ORDERS}")

    W, H = image_size
    if coord_format == "norm1000":
        sx, sy = W / 1000, H / 1000
    elif coord_format == "norm1":
        sx, sy = W, H
    elif coord_format == "pixel":
        sw, sh = sent_size or image_size
        sx, sy = W / sw, H / sh
    else:
        raise ValueError(f"unknown coord_format {coord_format!r}, expected one of {COORD_FORMATS}")

    obj = extract_json(text)
    items = obj.get("objects", []) if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        raise ValueError("expected a list of objects")

    detections, problems = [], []
    for i, item in enumerate(items):
        try:
            label = str(item["label"])
            # Qwen's native grounding key is bbox_2d.
            coords = [float(v) for v in item.get("bbox", item.get("bbox_2d"))]
            if bbox_order == "xyxy":
                x1, y1, x2, y2 = coords
            else:
                y1, x1, y2, x2 = coords
        except (KeyError, TypeError, ValueError, AttributeError) as e:
            problems.append(f"item {i}: malformed ({e!r})")
            continue
        x1, x2 = sorted((min(max(x1 * sx, 0), W), min(max(x2 * sx, 0), W)))
        y1, y2 = sorted((min(max(y1 * sy, 0), H), min(max(y2 * sy, 0), H)))
        if x2 - x1 < 1 or y2 - y1 < 1:
            problems.append(f"item {i}: degenerate box")
            continue
        detections.append(Detection(
            label, [round(v, 1) for v in (x1, y1, x2, y2)],
            parse_partial(item.get("partial")), parse_letter(item.get("letter")),
        ))
    return detections, problems
