"""YOLOE / SAM 3 test folders: <root>/<date>_<name>/{results.json, test.json}."""
import json
from pathlib import Path

from .base import make_entry, rel_name, walk_dirs

NAME = "yoloe_sam3"
TITLE = "openVocabulary/YOLO"


def _engine(root):
    r = Path(root).name.upper()
    return "YOLOE" if "YOLOE" in r else "SAM3" if "SAM3" in r else r


def discover(root, ctx):
    runs = []
    for d in walk_dirs(root, lambda x: (x / "results.json").is_file()):   # subfolders too
        created = ""
        try:
            created = json.loads((d / "test.json").read_text(encoding="utf-8")).get("created", "")
        except (OSError, ValueError):
            pass
        rn = rel_name(root, d)
        runs.append({"run_id": f"{_engine(root)}/{rn}", "label": f"{_engine(root)} {rn}",
                     "created": created, "path": str(d), "engine": _engine(root)})
    return runs


def signature(run):
    d = Path(run["path"])
    out = []
    for n in ("results.json", "test.json"):
        try:
            st = (d / n).stat()
            out.append((n, st.st_size, st.st_mtime_ns))
        except OSError:
            out.append((n, 0, 0))
    return tuple(out)


def power_watts(run, ctx):
    """Average power while a model runs, for the electricity-cost estimate: the configured GPU power when the run
    was timed on a GPU (test.json timing.device = "cuda ..."), the configured CPU power for a CPU run."""
    try:
        dev = str((json.loads((Path(run["path"]) / "test.json").read_text(encoding="utf-8")).get("timing") or {}).get("device", ""))
    except (OSError, ValueError):
        return None
    return ctx.local_cost["gpu_watts"] if dev.lower().startswith("cuda") else ctx.local_cost["cpu_watts"]


def load(run, ctx):
    d = Path(run["path"])
    res = json.loads((d / "results.json").read_text(encoding="utf-8"))
    try:
        test = json.loads((d / "test.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        test = {}
    models = {m["name"]: m for m in test.get("models", [])}
    per_model = {}
    for im in res.get("images", []):
        parts = im["path"].replace("\\", "/").split("/")  # testImages/<ds>/<sample>/org.png
        key = f"{parts[-3]}/{parts[-2]}"
        for name, dets in im.get("results", {}).items():
            per_model.setdefault(name, {})[key] = {
                "dets": [{"b": [float(v) for v in x["bbox"]], "conf": x.get("conf"), "cls": x.get("cls", 0),
                          "name": x.get("name", "")} for x in dets],
                "ms": (im.get("model_ms") or {}).get(name), "cost": None, "status": "ok",
                "frame": "crop" if parts[-1].startswith("crop") else "org"}  # which file the model saw
    entries = []
    for name, images in per_model.items():
        m = models.get(name, {})
        sc = m.get("scope") or {}
        if sc.get("type") == "single" and sc.get("class_id") is not None:
            # a single-class model numbers its only class 0 in the results; in the ground truth it is class_id
            for im in images.values():
                for d in im["dets"]:
                    d["cls"] = sc["class_id"]
        scope = {}
        if sc.get("type") == "single":
            scope = {"datasets": [sc.get("dataset")], "class_ids": [sc.get("class_id")]}
        elif m.get("class_ids"):
            scope = {"class_ids": m["class_ids"]}
        meta = m.get("meta") or {}
        info = {"type": m.get("type"), "scope": meta.get("scope_label"), "engine": run.get("engine")}
        entries.append(make_entry(NAME, run["run_id"], f"{run['engine']} · {name}", images, model=name,
                                  scope=scope, has_conf=True, agnostic=bool(m.get("class_agnostic")), info=info, short=name))
    return entries
