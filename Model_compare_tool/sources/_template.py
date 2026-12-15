"""Copy this file to sources/<name>.py (no leading underscore), fill in discover() and load(), then add
"<name>": {"roots": ["path/to/results"]} under "sources" in config.json and press Refresh in the page."""
from pathlib import Path

from .base import make_entry

NAME = "my_source"
TITLE = "My source"


def discover(root, ctx):
    runs = []
    for p in sorted(Path(root).glob("*")):
        if p.is_dir():
            runs.append({"run_id": p.name, "label": p.name, "created": "", "path": str(p)})
    return runs


def load(run, ctx):
    images = {}
    # images["dataset1_x/image_123"] = {"dets": [{"b": [x1, y1, x2, y2], "conf": 0.9, "cls": 0, "name": "brick"}],
    #                                    "ms": 12.0, "cost": None, "status": "ok"}
    return [make_entry(NAME, run["run_id"], run["label"], images, has_conf=True)]
