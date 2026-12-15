"""websiteAPI (Claude) test folders: <root>/<test>/<dataset>/<sample>/{result.json, meta.json}.

Claude returns no confidence, and its class ids/names are local to the prompt. Scoring therefore targets
the classes that appear in the dataset's refImages (what the prompt asked for); every non-"other"
object counts as a detection of the matching target class."""
import json
from pathlib import Path

from .base import make_entry, rel_name, walk_dirs

NAME = "claude_api"
TITLE = "cloud"
FINISHED_EMPTY = {"parse_error", "refusal", "truncated"}  # finished but unusable: scored as no detections


def _j(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def discover(root, ctx):
    runs = []
    for d in walk_dirs(root, lambda x: (x / "progress.jsonl").exists() or (x / "test.json").exists()):   # subfolders too
        t = _j(d / "test.json") or {}
        r = (t.get("runs") or [{}])[-1]
        cfg = r.get("config") or {}
        rn = rel_name(root, d)
        short = rn
        if r.get("model"):
            short += f" · {r['model'].replace('claude-', '')} {cfg.get('effort', '')}{'' if cfg.get('use_refs', True) else ' no-refs'}"
        runs.append({"run_id": rn, "label": "cloud " + short.strip(), "short": short.strip(), "created": r.get("started", ""),
                     "path": str(d), "model": r.get("model"), "effort": cfg.get("effort"),
                     "refs": cfg.get("use_refs"), "combine": bool(cfg.get("combine_classes"))})
    return runs


def signature(run):
    """Changes whenever the run gets new/changed samples (progress.jsonl is appended per finished attempt)."""
    d = Path(run["path"])
    out = []
    for n in ("progress.jsonl", "test.json"):
        try:
            st = (d / n).stat()
            out.append((n, st.st_size, st.st_mtime_ns))
        except OSError:
            out.append((n, 0, 0))
    return tuple(out)


def polygons(run, key, ctx):
    """Polygons of one image, read on demand: {det index "i": [[[x, y], ...], ...]} in the pixels the model saw."""
    d = Path(run["path"]) / key / "result.json"
    out = {}
    for oi, o in enumerate((_j(d) or {}).get("objects", [])):
        if o.get("polygons"):
            out[oi] = o["polygons"]
    return out


def load(run, ctx):
    d = Path(run["path"])
    images, targets = {}, {}
    for meta_p in d.glob("*/*/meta.json"):
        ds, sample = meta_p.parent.parent.name, meta_p.parent.name
        meta = _j(meta_p) or {}
        status = meta.get("status")
        if status != "ok" and status not in FINISHED_EMPTY:
            continue  # error / timeout / limit: not a finished sample
        if ds not in targets:
            # "allClasses" runs (combine_classes) ask for every class of every dataset in one prompt: all of them are targets
            targets[ds] = ctx.all_targets() if run.get("combine") else ctx.targets(ds)
        dets, others = [], []
        for oi, o in enumerate((_j(meta_p.parent / "result.json") or {}).get("objects", [])):
            name = str(o.get("class_name", ""))
            bb = o.get("bbox") or {}
            if not bb:
                continue
            if name.lower() == "other":  # the model boxed it but said "not a target class": not scored, but shown
                x, y, w, h = (float(bb.get(k, 0)) for k in "xywh")
                others.append({"b": [x, y, x + w, y + h], "name": name, "letter": str(o.get("letter") or ""), "i": oi,
                               "partial": bool(o.get("partial"))})
                continue
            tg = targets[ds]
            cid = ctx.class_id(name)
            if cid not in tg:
                cid = tg[0] if tg else int(o.get("class", 0))
            x, y, w, h = (float(bb.get(k, 0)) for k in "xywh")
            det = {"b": [x, y, x + w, y + h], "conf": None, "cls": cid, "name": name, "partial": bool(o.get("partial")), "i": oi}
            if "letter" in o:
                det["letter"] = str(o.get("letter") or "")
            dets.append(det)
        # image the model saw: its size (result.json width/height, else meta image.orig_size) decides org vs crop
        res = _j(meta_p.parent / "result.json") or {}
        size = [res.get("width"), res.get("height")] if res.get("width") else (meta.get("image") or {}).get("orig_size")
        images[f"{ds}/{sample}"] = {"dets": dets, "ms": (meta.get("duration_s") or 0) * 1000 or None,
                                    "cost": meta.get("cost_usd"), "status": status, "size": size, "others": others}
    scope = {"class_ids_by_dataset": targets}
    info = {"model": run.get("model"), "effort": run.get("effort"), "refs": run.get("refs")}
    return [make_entry(NAME, run["run_id"], run["label"], images, scope=scope, has_conf=False, info=info, short=run.get("short"))]
