"""Local VLMs run with E:/vlm_harness/vlm (run.py): <root>/<group>/<model>/<dataset>/[<timestamp>/]image_*.json.

One run = one group folder (a test setup such as "allClassesDefault-16-11-26"), one entry per model in it.
Each image json holds `detections` (label, bbox xyxy in org.png pixels, partial, letter) and `latency_s`; the
model gives no confidence. The classes the model was asked for are read from the system prompt in meta.json
(the quoted names in its first sentence); a box labelled "other" is shown but not scored, like the Claude runs."""
import json
import re
from pathlib import Path

from .base import make_entry, rel_name, walk_dirs

NAME = "local"
TITLE = "Local models (vlm_harness)"


def _j(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def discover(root, ctx):
    names = ctx.dataset_names()

    def is_group(g):   # <group>/<model>/<dataset>: some model folder holds a dataset folder
        return any(m.is_dir() and any(d.is_dir() and (d.name in names or re.match(r"dataset\d", d.name)) for d in m.iterdir())
                   for m in g.iterdir())
    runs = []
    for g in walk_dirs(root, is_group):   # subfolders too
        rn = rel_name(root, g)
        runs.append({"run_id": rn, "label": f"Local {rn}", "short": rn, "created": "", "path": str(g)})
    return runs


def signature(run):
    """Per model folder: number of image jsons, their total size and newest mtime (a folder's own mtime does not
    change when a file deeper inside is rewritten, which used to leave stale cached scores)."""
    out = []
    for m in sorted(Path(run["path"]).glob("*/*")):
        if m.is_dir():
            n = size = newest = 0
            try:
                for f in m.glob("**/*.json"):
                    st = f.stat()
                    n += 1
                    size += st.st_size
                    newest = max(newest, st.st_mtime_ns)
            except OSError:
                pass
            out.append((m.parent.name, m.name, n, size, newest))
    return tuple(out)


def _targets(meta, ctx):
    sp = (meta or {}).get("system_prompt") or ""
    i = sp.find("Detect every")
    first = sp[i:].split(". ")[0] if i >= 0 else ""
    ids = []
    for n in re.findall(r'"([^"]+)"', first):
        cid = ctx.class_id(n)
        if n.strip().lower() != "other" and cid is not None and cid not in ids:
            ids.append(cid)
    return ids


def load(run, ctx):
    entries = []
    for mdir in sorted(p for p in Path(run["path"]).iterdir() if p.is_dir()):
        images, targets = {}, {}
        for ddir in sorted(p for p in mdir.iterdir() if p.is_dir()):
            ds = ddir.name
            meta = next((_j(m) for m in sorted(ddir.glob("**/meta.json"))), None)
            targets[ds] = _targets(meta, ctx) or ctx.targets(ds)
            for f in sorted(ddir.glob("**/image_*.json")):   # later timestamps overwrite earlier ones
                rec = _j(f)
                if not rec or "error" in rec:
                    continue
                dets, others, ok = [], [], "detections" in rec
                for oi, o in enumerate(rec.get("detections") or []):
                    name, b = str(o.get("label", "")), o.get("bbox")
                    if not b or len(b) != 4:
                        continue
                    b = [float(v) for v in b]
                    if name.strip().lower() == "other":
                        others.append({"b": b, "name": name, "letter": str(o.get("letter") or ""), "i": oi, "partial": bool(o.get("partial"))})
                        continue
                    tg = targets[ds]
                    cid = ctx.class_id(name)
                    if cid not in tg:
                        cid = tg[0] if tg else 0
                    dets.append({"b": b, "conf": None, "cls": cid, "name": name, "partial": bool(o.get("partial")),
                                 "letter": str(o.get("letter") or ""), "i": oi})
                lat = rec.get("latency_s")
                images[f"{ds}/{f.stem}"] = {"dets": dets, "others": others, "ms": lat * 1000 if lat else None, "cost": None,
                                            "status": "ok" if ok else "parse_error", "size": rec.get("image_size")}
        if not images:
            continue
        entries.append(make_entry(NAME, run["run_id"], f"Local · {mdir.name}", images, model=mdir.name,
                                  scope={"class_ids_by_dataset": targets}, has_conf=False,
                                  info={"model": mdir.name, "group": run["run_id"]}, short=mdir.name))
    return entries


def power_watts(run, ctx):
    """Local VLMs run on a GPU machine: same electricity estimate as YOLOE/SAM3 on a GPU (time x GPU watts x price)."""
    return ctx.local_cost["gpu_watts"]
