"""Source plugin interface.

Every other file in this folder (not starting with "_") is a plugin, loaded at startup and on Refresh.
A plugin is a module with:

    NAME  = "my_source"                      # key used in config.json -> "sources" -> NAME -> "roots"
    TITLE = "My source"                      # shown in the UI

    def discover(root: str, ctx) -> list[dict]:
        '''Cheap scan of one root folder. One dict per test run:
        {"run_id": "unique within this source", "label": "shown in UI", "created": "ISO date or ''",
         "path": "<anything load() needs>"}'''

    def load(run: dict, ctx) -> list[Entry]:
        '''Read one run (called lazily, result is cached). Returns one Entry per comparable thing
        (a model in a YOLOE/SAM3 run, or the whole run for Claude).'''

Entry = plain dict (see make_entry). The core only ever sees entries, never source-specific files.
ctx (Context, see server.py) offers: ctx.dataset_root, ctx.targets(dataset) -> class ids,
ctx.class_id(name) -> id or None.

Detections use pixel xyxy boxes in the original image frame; conf is None when the source has none.
Optional: polygons(run, key, ctx) -> {det["i"]: [[[x, y], ...], ...]} gives the polygons of one image on demand
(the detections then carry "i", their index); the Images tab can draw them instead of boxes.
A broken plugin never takes the others down: its exception is shown as a warning in the UI.
"""


def walk_dirs(root, is_run, max_depth=6):
    """Every folder under root (root included) for which is_run(folder) is true, searching subfolders too (like find -r).
    A folder that is a run is not searched further. Sorted by path."""
    import os
    from pathlib import Path
    root = Path(root)
    found = []

    def rec(d, depth):
        try:
            hit = is_run(d)
        except OSError:
            hit = False
        if hit:
            found.append(d)
            return
        if depth >= max_depth:
            return
        try:
            subs = sorted(p for p in d.iterdir() if p.is_dir())
        except OSError:
            return
        for p in subs:
            rec(p, depth + 1)
    if root.is_dir():
        rec(root, 0)
    return found


def rel_name(root, d):
    """Folder name below the root as 'a/b' (just the folder name when it is directly in the root)."""
    from pathlib import Path
    try:
        r = Path(d).relative_to(Path(root)).as_posix()
    except ValueError:
        r = Path(d).name
    return r if r not in ("", ".") else Path(d).name


def make_entry(source, run_id, label, images, *, model="", scope=None, has_conf=True, agnostic=False,
               info=None, short=None):
    """images: {"<dataset>/<sample>": {"dets": [{"b": [x1,y1,x2,y2], "conf": float|None, "cls": int, "name": str}],
                                      "ms": float|None, "cost": float|None, "status": "ok"}}
    Each image may also carry "frame": "org"|"crop" (which file the model saw; crop.png boxes are shifted back to
    org.png pixels using testImages/<ds>/crop_offsets.json) or "size": [w, h] when only the image size is known.
    Detections may carry "letter": "G" (the letter read on the object, "" = none); entries with any such key get letter stats.
    short: label used in the sidebar list (the source is already the group heading there).
    scope: None, or {"datasets": [..] | None, "class_ids": [..] | None, "class_ids_by_dataset": {ds: [..]} | None}
           Ground truth is restricted to this scope before scoring.
    agnostic: True when classes are meaningless for this entry (e.g. prompt-free), scored as 'any object'."""
    return {
        "id": f"{source}:{run_id}:{model}" if model else f"{source}:{run_id}",
        "source": source, "run_id": run_id, "label": label, "short": short or label, "model": model,
        "scope": scope or {}, "has_conf": has_conf, "agnostic": agnostic,
        "info": info or {}, "images": images,
    }
