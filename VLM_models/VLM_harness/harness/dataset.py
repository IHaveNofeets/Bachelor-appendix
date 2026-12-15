"""Dataset layout: <dataset>/crop_offsets.json and <dataset>/<frame>/{org.png, crop.png, truth.json}.

truth.json is in org.png pixels; crop.png is org.png with margins removed (OrgToCrop: x1/y1 = left/top,
x2/y2 = right/bottom), so crop pixels map to org pixels by adding the left/top margin.
"""
import json
from dataclasses import dataclass
from pathlib import Path

from .parse import Detection


@dataclass
class Frame:
    name: str
    dataset: str
    org: Path
    crop: Path
    truth: Path | None
    offset: tuple[int, int, int, int]  # left, top, right, bottom margins removed from org


def load_offsets(dataset_dir: Path) -> tuple[int, int, int, int]:
    f = dataset_dir / "crop_offsets.json"
    if not f.exists():
        return 0, 0, 0, 0
    o = json.loads(f.read_text())["OrgToCrop"]
    return o["x1"], o["y1"], o["x2"], o["y2"]


def find_frames(root: Path) -> dict[str, list[Frame]]:
    """root can be the Images folder, one dataset folder or one frame folder; returns frames grouped by dataset."""
    crops = [root / "crop.png"] if (root / "crop.png").exists() else sorted(root.rglob("crop.png"))
    offsets: dict[Path, tuple[int, int, int, int]] = {}
    grouped: dict[str, list[Frame]] = {}
    for crop in crops:
        frame_dir, dataset_dir = crop.parent, crop.parent.parent
        if dataset_dir not in offsets:
            offsets[dataset_dir] = load_offsets(dataset_dir)
        truth = frame_dir / "truth.json"
        grouped.setdefault(dataset_dir.name, []).append(Frame(
            name=frame_dir.name,
            dataset=dataset_dir.name,
            org=frame_dir / "org.png",
            crop=crop,
            truth=truth if truth.exists() else None,
            offset=offsets[dataset_dir],
        ))
    return grouped


def crop_to_org(dets: list[Detection], offset: tuple[int, int, int, int]) -> list[Detection]:
    dx, dy = offset[0], offset[1]
    return [Detection(d.label, [d.bbox[0] + dx, d.bbox[1] + dy, d.bbox[2] + dx, d.bbox[3] + dy], d.partial, d.letter)
            for d in dets]
