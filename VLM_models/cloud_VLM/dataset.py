"""Enumerate test and reference samples in the dataset."""
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

CROP_FILE = "crop_offsets.json"  # <split>/<dataset>/crop_offsets.json: {"OrgToCrop": {x1, x2, y1, y2}}


@lru_cache(maxsize=None)
def crop_offsets(dataset_dir) -> dict:
    """Pixels removed from org.png to get crop.png: x1 left, x2 right, y1 top, y2 bottom."""
    f = Path(dataset_dir) / CROP_FILE
    try:
        o = json.loads(f.read_text(encoding="utf-8"))["OrgToCrop"]
        return {k: int(o[k]) for k in ("x1", "x2", "y1", "y2")}
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"{f}: cannot read the OrgToCrop offsets ({type(e).__name__}: {e}). "
                         "Needed for crop.png; use --no-crop to work on org.png instead.")


def truth_to_crop(truth: dict, off: dict) -> dict:
    """Truth dict from the org.png frame into the crop.png frame: everything is shifted by (x1, y1),
    boxes and polygon points are clipped to the crop, objects completely outside it are dropped."""
    cw, ch = truth["width"] - off["x1"] - off["x2"], truth["height"] - off["y1"] - off["y2"]
    dx, dy = off["x1"], off["y1"]
    clamp = lambda v, hi: min(max(v, 0), hi)
    objects = []
    for obj in truth.get("objects") or []:
        obj = json.loads(json.dumps(obj))
        b = obj.get("bbox")
        if isinstance(b, dict):
            x0, y0 = clamp(b["x"] - dx, cw), clamp(b["y"] - dy, ch)
            x1, y1 = clamp(b["x"] + b["w"] - dx, cw), clamp(b["y"] + b["h"] - dy, ch)
            if x1 <= x0 or y1 <= y0:
                continue
            obj["bbox"] = {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}
        for poly in obj.get("polygons") or []:
            for pt in poly:
                pt[0], pt[1] = clamp(pt[0] - dx, cw), clamp(pt[1] - dy, ch)
        objects.append(obj)
    return {**truth, "image": "crop.png", "width": cw, "height": ch, "objects": objects}


@dataclass
class Sample:
    index: int          # global index in the sorted list of all test samples
    dataset: str
    sample_id: str
    dir: Path
    crop: bool = False  # work on crop.png (truth shifted into its frame) instead of org.png

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.sample_id}"

    @property
    def image_name(self) -> str:
        return "crop.png" if self.crop else "org.png"

    @property
    def image(self) -> Path:
        return self.dir / self.image_name

    @property
    def offsets(self) -> Optional[dict]:
        """OrgToCrop offsets when working on crop.png, else None."""
        return crop_offsets(self.dir.parent) if self.crop else None

    @property
    def truth(self) -> Path:
        return self.dir / "truth.json"

    def truth_json(self) -> dict:
        """truth.json in the frame of the image that is used (crop.png frame when cropping)."""
        t = json.loads(self.truth.read_text(encoding="utf-8"))
        return truth_to_crop(t, self.offsets) if self.crop else t


def _samples_in(root: Path, datasets: Optional[List[str]], crop: bool) -> List[Sample]:
    out = []
    for ds in sorted(p for p in root.iterdir() if p.is_dir()):
        if datasets and ds.name not in datasets:
            continue
        for s in sorted(p for p in ds.iterdir() if p.is_dir()):
            if (s / ("crop.png" if crop else "org.png")).exists():
                out.append(Sample(len(out), ds.name, s.name, s, crop))
    return out


def list_samples(dataset_root, datasets=None, crop=True, images_root=None) -> List[Sample]:
    """All test samples, sorted by dataset then sample id. Index is global over ALL
    datasets so a start_index stays stable when a dataset filter is applied."""
    allsamples = _samples_in(Path(images_root) if images_root else Path(dataset_root) / "testImages", None, crop)
    return [s for s in allsamples if not datasets or s.dataset in datasets]


def refs_for(dataset_root, dataset: str, exclude_id: str = "", crop=True) -> List[Sample]:
    """Reference samples from refImages/<dataset> only. `exclude_id` drops the test sample
    itself: some ref samples also exist in testImages and must never be their own reference."""
    root = Path(dataset_root) / "refImages"
    if not (root / dataset).is_dir():
        return []
    return [r for r in _samples_in(root, [dataset], crop) if r.sample_id != exclude_id]


def select_range(samples: List[Sample], start_index=0, start_at="") -> List[Sample]:
    if start_at:
        keys = [s.key for s in samples]
        if start_at not in keys:
            raise SystemExit(f"start_at '{start_at}' not found in selected datasets")
        return samples[keys.index(start_at):]
    return [s for s in samples if s.index >= start_index]


def class_names(dataset: str, refs: List[Sample]) -> List[str]:
    """Target class names: found in the ref truth.json files, else derived from the dataset name."""
    names = []
    for r in refs:
        for obj in r.truth_json().get("objects", []):
            if obj.get("class_name") and obj["class_name"] not in names:
                names.append(obj["class_name"])
    if names:
        return names
    # dataset1_lightAqua_2x4Brick -> "2x4 brick"
    last = dataset.split("_")[-1] if "_w" not in dataset else dataset.split("_")[-2]
    return [re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", last).lower()]


def class_hint(dataset: str, refs: List[Sample]) -> str:
    return '" or "'.join(class_names(dataset, refs))


def name_aliases(dataset_root, dataset: str, prompt_names: List[str]) -> dict:
    """{predicted name (lower case): [truth class names (lower case)]}.
    Without refs the prompt takes its class names from the dataset folder ("playground slide", "rock panel"), while the truth
    uses the names found in the refs ("Slide", "Brown rock"). A prompt name that is not one of the truth target names stands
    for them. A prompt name that is one of them (e.g. "2x2 brick" for dataset5) is left alone, so a missing class stays an error."""
    truth = [n.lower() for n in class_names(dataset, refs_for(dataset_root, dataset))]
    own = class_names(dataset, [])  # the name derived from the folder
    return {n.lower(): truth for n in own if truth and n in prompt_names and n.lower() not in truth}
