"""masterCompare: local site comparing test runs from different sources.  python server.py  ->  http://localhost:8800"""
import hashlib
import os
import re
import shutil
import time
import importlib
import json
import pickle
import pkgutil
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import scoring

HERE = Path(__file__).parent
# Docker / servers: MC_CONFIG = config file (also where added result folders are saved), MC_STATE = folder for the
# cache and the ground-truth edit log, MC_HOST / MC_PORT = where to listen. All default to "next to server.py".
CONFIG_FILE = Path(os.environ.get("MC_CONFIG") or HERE / "config.json")
STATE_DIR = Path(os.environ.get("MC_STATE") or HERE)
CFG = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
DATASET_ROOT = Path(CFG["dataset_root"])


class _RW:
    """Readers-writer lock. `with LOCK:` = exclusive (re-entrant for the same thread: scan(), config and ground-truth
    edits); `with READ:` = shared, so several users can score at the same time while a change waits for them and
    then blocks new requests for the moment it takes."""

    def __init__(self):
        self.c, self.readers, self.writer, self.depth, self.waiting = threading.Condition(), 0, None, 0, 0
        self.reader = _RWRead(self)

    def __enter__(self):
        me = threading.get_ident()
        with self.c:
            if self.writer == me:
                self.depth += 1
                return self
            self.waiting += 1
            while self.writer is not None or self.readers:
                self.c.wait()
            self.waiting -= 1
            self.writer, self.depth = me, 1
        return self

    def __exit__(self, *a):
        with self.c:
            self.depth -= 1
            if not self.depth:
                self.writer = None
                self.c.notify_all()


class _RWRead:
    def __init__(self, rw):
        self.rw = rw

    def __enter__(self):
        rw, me = self.rw, threading.get_ident()
        with rw.c:
            while rw.writer not in (None, me) or (rw.writer is None and rw.waiting):
                rw.c.wait()
            rw.readers += 1

    def __exit__(self, *a):
        with self.rw.c:
            self.rw.readers -= 1
            self.rw.c.notify_all()


LOCK = _RW()
READ = LOCK.reader
_REQ = threading.local()   # who sent the request being handled (for the ground-truth edit log)


def _who():
    return {"user": getattr(_REQ, "user", None) or None, "ip": getattr(_REQ, "ip", None)}


LOCAL_COST = {"gpu_watts": 450.0, "cpu_watts": 65.0, "price_per_kwh": 0.30, "price_currency": "EUR", "usd_per_unit": 1.0}
LOCAL_COST.update(CFG.get("local_cost", {}))


GT_COST = {"label": "Ground truth (human labelling)", "cost_per_image": 0.0, "currency": "USD", "usd_per_unit": 1.0, "sec_per_image": 0.0}
GT_COST.update(CFG.get("ground_truth", {}))


class Context:
    """Shared helpers handed to source plugins."""
    dataset_root = DATASET_ROOT
    local_cost = LOCAL_COST   # electricity model for local runs: gpu_watts, price_per_kwh, usd_per_unit

    def __init__(self):
        self._targets, self._names = {}, None

    def targets(self, dataset):
        """Class ids the prompts/refs target in a dataset: class ids found in its refImages truth."""
        if dataset not in self._targets:
            ids = []
            for f in sorted((DATASET_ROOT / "refImages" / dataset).glob("*/truth.json")):
                for o in _load_json(f).get("objects", []):
                    if o["class_name"].lower() != "other" and o["class"] not in ids:
                        ids.append(o["class"])
            self._targets[dataset] = ids
        return self._targets[dataset]

    def all_targets(self):
        """Class ids of every dataset's refImages (what a combined "allClasses" prompt asks for), in id order."""
        if "*" not in self._targets:
            ids = []
            for ds in sorted(self.dataset_names()):
                ids += [i for i in self.targets(ds) if i not in ids]
            self._targets["*"] = sorted(ids)
        return self._targets["*"]

    def dataset_names(self):
        try:
            return {p.name for p in (DATASET_ROOT / "testImages").iterdir() if p.is_dir()}
        except OSError:
            return set()

    def class_id(self, name):
        if self._names is None:
            self._names = {}
            for o in (o for t in load_truth().values() for s in t.values() for o in s["objs"]):
                self._names[o[4].lower()] = o[1]
        return self._names.get(str(name).lower())


def _load_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


CLASSES = {}   # class id -> name, as written in truth.json (incl. "Other")
GT_LOG = STATE_DIR / "gt_edits.jsonl"   # objects added to truth.json from the viewer (never inside .cache)
_TRUTH = None
_TRUTH_SIG, _TRUTH_T = None, 0.0
TRUTH_LOCK = threading.RLock()
_OFFS = {}


def offsets(ds):
    """(x1, y1, x2, y2) pixels trimmed left/top/right/bottom to get crop.png from org.png, from
    testImages/<ds>/crop_offsets.json {"OrgToCrop": {x1,x2,y1,y2}}. (0,0,0,0) if the file is missing."""
    if ds not in _OFFS:
        o = _load_json(DATASET_ROOT / "testImages" / ds / "crop_offsets.json").get("OrgToCrop") or {}
        _OFFS[ds] = tuple(int(o.get(k, 0)) for k in ("x1", "y1", "x2", "y2"))
    return _OFFS[ds]


def to_org_frame(entry):
    """Shift detections that are in crop.png pixels back into org.png pixels (the canonical frame).
    A plugin marks an image {"frame": "crop"|"org"} or gives {"size": [w, h]}; with only a size, a size equal to
    the crop size means crop."""
    truth = load_truth()
    n = 0
    for key, im in entry["images"].items():
        ds, sample = key.split("/", 1)
        t = truth.get(ds, {}).get(sample)
        if not t:
            continue
        x1, y1, x2, y2 = offsets(ds)
        fr = im.get("frame")
        if fr is None and im.get("size") and (x1 or y1 or x2 or y2):
            fr = "crop" if list(im["size"]) == [t["w"] - x1 - x2, t["h"] - y1 - y2] else "org"
        im["shift"] = [x1, y1] if fr == "crop" else [0, 0]
        if fr == "crop":
            for d in im["dets"] + im.get("others", []):
                b = d["b"]
                d["b"] = [b[0] + x1, b[1] + y1, b[2] + x1, b[3] + y1]
            n += 1
    entry["info"]["crop_images"] = n
    entry["has_letters"] = any("letter" in d for im in entry["images"].values() for d in im["dets"])
    return entry


def load_truth():
    """{dataset: {sample: {"w","h","objs": [(xyxy, cls, flags, id, name, letter, polygons)]}}} of testImages, loaded once."""
    global _TRUTH, _TRUTH_SIG, _TRUTH_T
    with TRUTH_LOCK:
        now = time.time()
        if _TRUTH is None or now - _TRUTH_T > 1.0:   # cheap (~50 ms for all files): notice edits made by other tools
            _TRUTH_T = now
            files = sorted((DATASET_ROOT / "testImages").glob("*/*/truth.json"))
            sig = tuple(f.stat().st_mtime_ns for f in files)
            if _TRUTH is None or sig != _TRUTH_SIG:
                changed = _TRUTH is not None
                _TRUTH, _TRUTH_SIG = _build_truth(), sig
                if changed:
                    MATCH_CACHE.clear()   # scores depend on the ground truth
    return _TRUTH


def _build_truth():
    if True:
        t = {}
        for f in (DATASET_ROOT / "testImages").glob("*/*/truth.json"):
            j = _load_json(f)
            ds = f.parent.parent.name
            x1, y1, x2, y2 = offsets(ds)
            # Canonical frame = org.png. Truth written for crop.png is shifted back by the crop offsets.
            is_crop = str(j.get("image", "org.png")).startswith("crop")
            dx, dy = (x1, y1) if is_crop else (0, 0)
            W = (j.get("width") or 0) + (x1 + x2 if is_crop else 0)
            H = (j.get("height") or 0) + (y1 + y2 if is_crop else 0)
            objs, others = [], []
            for o in j.get("objects", []):
                if o.get("class_name"):
                    CLASSES[o["class"]] = o["class_name"]
                if o.get("class_name", "").lower() == "other":
                    # "Other" is never scored; it marks an area to ignore (see scoring.match_entry)
                    b = o["bbox"]
                    others.append({"id": o.get("id"), "b": [b["x"] + dx, b["y"] + dy, b["x"] + b["w"] + dx, b["y"] + b["h"] + dy],
                                   "name": o["class_name"], "flags": (1 if o.get("uncompleted") else 0) | (2 if o.get("covered") else 0),
                                   "poly": [[[q[0] + dx, q[1] + dy] for q in ring] for ring in (o.get("polygons") or [])] or None})
                    continue
                b = o["bbox"]
                fl = (1 if o.get("uncompleted") else 0) | (2 if o.get("covered") else 0)
                objs.append(([b["x"] + dx, b["y"] + dy, b["x"] + b["w"] + dx, b["y"] + b["h"] + dy], o["class"], fl, o.get("id"), o["class_name"],
                             str(o.get("letter") or ""), [[[q[0] + dx, q[1] + dy] for q in ring] for ring in (o.get("polygons") or [])]))
            t.setdefault(ds, {})[f.parent.name] = {"w": W, "h": H, "objs": objs, "others": others, "crop": [x1, y1, W - x2, H - y2]}
        return t


# ---- plugins -------------------------------------------------------------------------------------
CTX = Context()
PLUGINS, WARNINGS, RUNS, ENTRIES, MATCH_CACHE = {}, [], [], {}, {}


def load_plugins():
    PLUGINS.clear()
    WARNINGS.clear()
    import sources
    importlib.reload(sources)
    for m in pkgutil.iter_modules(sources.__path__):
        if m.name.startswith("_") or m.name == "base":
            continue
        try:
            mod = importlib.import_module(f"sources.{m.name}")
            mod = importlib.reload(mod)
            PLUGINS[mod.NAME] = mod
        except Exception as e:  # noqa: BLE001
            WARNINGS.append(f"plugin {m.name} failed to load: {e}")


def scan():
    with LOCK:
        global _TRUTH
        _TRUTH = None
        _OFFS.clear()
        CTX._targets, CTX._names = {}, None
        load_plugins()
        global GEN
        GEN += 1
        RUNS.clear(); ENTRIES.clear(); MATCH_CACHE.clear()
        for name, mod in PLUGINS.items():
            roots = (CFG.get("sources", {}).get(name) or {}).get("roots", [])
            for root in roots:
                try:
                    for r in mod.discover(root, CTX):
                        r["source"], r["title"] = name, getattr(mod, "TITLE", name)
                        if any(x["source"] == name and x["path"] == r["path"] for x in RUNS):
                            continue  # same folder reachable through two roots
                        RUNS.append(r)
                except Exception as e:  # noqa: BLE001
                    WARNINGS.append(f"{name}: scanning {root} failed: {e}")
        RUNS.sort(key=lambda r: (r["source"], r.get("created") or ""), reverse=False)
        start_loader()


CACHE_DIR = STATE_DIR / ".cache"
CACHE_VERSION = "v8"  # bump when the entry format changes
GEN = 0
_RLOCKS, _RLOCKS_GUARD = {}, threading.Lock()
LOADER = {"total": 0, "done": 0, "running": False}


def _cache_path(run):
    h = hashlib.sha1(f"{run['source']}|{run['run_id']}|{run['path']}".encode()).hexdigest()[:16]
    return CACHE_DIR / f"{run['source']}_{h}.pkl"


def _signature(run):
    """None = never cache. Plugins may define signature(run) (cheap: file sizes/mtimes). The crop offsets are part of
    it because they change how boxes are converted."""
    fn = getattr(PLUGINS[run["source"]], "signature", None)
    if not fn:
        return None
    sig = fn(run)
    if sig is None:
        return None
    return (CACHE_VERSION, sig, tuple(sorted((d, offsets(d)) for d in load_truth())))


def _load_run(run):
    sig = _signature(run)
    cp = _cache_path(run)
    if sig is not None and cp.is_file():
        try:
            with open(cp, "rb") as f:
                got = pickle.load(f)
            if got.get("sig") == sig:
                return got["entries"]
        except Exception:  # noqa: BLE001
            pass
    ents = [to_org_frame(e) for e in PLUGINS[run["source"]].load(run, CTX)]
    if sig is not None:
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                pickle.dump({"sig": sig, "entries": ents}, f, protocol=4)
            tmp.replace(cp)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    return ents


def apply_local_cost(run, ents):
    """Local runs (no API bill) get an electricity estimate: time x power x price, in USD. A plugin opts in with
    power_watts(run, ctx) -> watts or None (e.g. None when it ran on a CPU of unknown power)."""
    fn = getattr(PLUGINS.get(run["source"]), "power_watts", None)
    watts = fn(run, CTX) if fn else None
    if not watts:
        return
    usd_per_ms = watts / 1000 / 3.6e6 * LOCAL_COST["price_per_kwh"] * LOCAL_COST["usd_per_unit"]
    for e in ents:
        e["info"]["power_watts"] = watts
        for im in e["images"].values():
            if im.get("cost") is None and im.get("ms"):
                im["cost"] = im["ms"] * usd_per_ms


def run_entries(run):
    """Entries of a run, loaded once (disk cache first). Safe to call from several threads."""
    rid = (run["source"], run["run_id"])
    if rid in ENTRIES:
        return ENTRIES[rid]
    with _RLOCKS_GUARD:
        lk = _RLOCKS.setdefault(rid, threading.Lock())
    with lk:
        if rid in ENTRIES:
            return ENTRIES[rid]
        gen = GEN
        try:
            ents = _load_run(run)
            apply_local_cost(run, ents)
        except Exception as e:  # noqa: BLE001
            WARNINGS.append(f"{run['source']}/{run['run_id']}: load failed: {e}")
            traceback.print_exc()
            ents = []
        if gen == GEN:
            ENTRIES[rid] = ents
        return ents


def start_loader():
    """Load every run in the background so the page can open at once and show them as they arrive."""
    runs, gen = list(RUNS), GEN
    LOADER.update(total=len(runs), done=0, running=True)

    def work():
        def one(r):
            if gen != GEN:
                return
            run_entries(r)
            LOADER["done"] += 1
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(one, runs))
        if gen == GEN:
            LOADER["running"] = False
    threading.Thread(target=work, daemon=True).start()


def entry_by_id(eid):
    src, rest = eid.split(":", 1)
    for run in RUNS:
        if run["source"] == src and (rest == run["run_id"] or rest.startswith(run["run_id"] + ":")):
            for e in run_entries(run):
                if e["id"] == eid:
                    return e
    return None


def matched(entry, iou, agnostic, crop=False, one_to_one=True):
    k = (entry["id"], iou, agnostic, crop, one_to_one)
    if k not in MATCH_CACHE:
        if len(MATCH_CACHE) > 300:   # many users with many settings: forget the oldest
            try:
                MATCH_CACHE.pop(next(iter(MATCH_CACHE)), None)
            except (RuntimeError, StopIteration):
                pass
        MATCH_CACHE[k] = scoring.match_entry(entry, load_truth(), iou, agnostic, crop, one_to_one)
    return MATCH_CACHE[k]


# ---- API -----------------------------------------------------------------------------------------
def api_runs():
    out = []
    for run in RUNS:
        ents = ENTRIES.get((run["source"], run["run_id"]))
        if ents is None:
            continue  # still loading in the background
        out.append({"source": run["source"], "title": run["title"], "run_id": run["run_id"], "label": run["label"],
                    "created": run.get("created", ""),
                    "entries": [{"id": e["id"], "label": e["label"], "folder": run["run_id"].split("/", 1)[1] if run["source"] == "yoloe_sam3" and "/" in run["run_id"] else run["run_id"], "short": e.get("short", e["label"]), "model": e["model"],
                                 "has_conf": e["has_conf"], "has_letters": e.get("has_letters", False),
                                 "agnostic": e["agnostic"], "n_images": len(e["images"]), "info": e["info"],
                                 "datasets": sorted({k.split("/")[0] for k in e["images"]})} for e in ents]})
    return {"runs": out, "local_cost": LOCAL_COST, "warnings": WARNINGS, "pending": len(RUNS) - len(out), "total": len(RUNS), "datasets": sorted(load_truth().keys()),
            "sources": [{"name": n, "title": getattr(m, "TITLE", n),
                         "roots": (CFG.get("sources", {}).get(n) or {}).get("roots", [])} for n, m in PLUGINS.items()]}


def img_no(sample):
    """The real image number: the digits at the end of the sample folder name (image_20260918_111724_032579_000003 -> 3)."""
    m = re.search(r"(\d+)$", sample)
    return int(m.group(1)) if m else None


def disp(e):
    """Leaderboard name: result folder / run (Claude folders already start with the folder name)."""
    folder = e["run_id"].split("/", 1)[1] if e["source"] == "yoloe_sam3" and "/" in e["run_id"] else e["run_id"]
    s = e.get("short") or e["label"]
    return s if s.startswith(folder) else f"{folder}/{s}"


def names_relate(e, gnames):
    """Does the run use class names that exist in the ground truth? Looks at every image (a sample from the start of the
    run can be one dataset whose objects the model named differently) and caches the run's names."""
    dn = e.get("_det_names")
    if dn is None:
        dn = e["_det_names"] = {str(d.get("name") or "").strip().lower() for im in e["images"].values() for d in im["dets"]}
    return bool(dn & gnames) or not dn


def _setup(p):
    iou = float(p.get("iou", 0.5))
    ag = bool(p.get("agnostic"))
    ents = [e for e in (entry_by_id(i) for i in p["entries"]) if e]
    ms = {e["id"]: matched(e, iou, ag, bool(p.get("crop")), bool(p.get("one_to_one", True))) for e in ents}
    dsf = set(p.get("datasets") or [])
    status = set(p.get("status") or [])
    lo, hi = p.get("img_from"), p.get("img_to")   # only images with a real number in this range (per dataset)

    def bound(v):
        """-> None (no limit), an int, or "start"/"end" (the first/last image number of each dataset)."""
        if v is None or str(v).strip() == "":
            return None
        v = str(v).strip().lower()
        if v in ("start", "first", "begin", "beginning"):
            return "start"
        if v in ("end", "last"):
            return "end"
        if v in ("other", "others"):
            return "other"
        try:
            return int(float(v))
        except ValueError:
            return None
    lo, hi = bound(lo), bound(hi)
    span = {}   # dataset -> (first, last) image number, only needed for "start"/"end"
    if "start" in (lo, hi) or "end" in (lo, hi):
        for e in ents:
            for k in e["images"]:
                n = img_no(k.split("/", 1)[1])
                if n is not None:
                    d = k.split("/")[0]
                    a, b = span.get(d, (n, n))
                    span[d] = (min(a, n), max(b, n))
    other = {}   # dataset -> number of the first image showing an object of a non-main class (same rule as the graph marker)
    if "other" in (lo, hi):
        T = load_truth()
        for d, samples in T.items():
            tot = {}
            for t in samples.values():
                for o in t["objs"]:
                    tot[o[4]] = tot.get(o[4], 0) + 1
            n_all = sum(tot.values()) or 1
            prim = {c for c, v in tot.items() if v / n_all >= 0.2}
            nums = [img_no(s) for s, t in samples.items() if any(o[4] not in prim for o in t["objs"])]
            nums = [n for n in nums if n is not None]
            if nums:
                other[d] = min(nums)

    def in_range(k):
        if lo is None and hi is None:
            return True
        d, s = k.split("/", 1)
        n = img_no(s)
        if n is None:
            return False
        a = span.get(d, (0, 0))
        o = other.get(d)   # "other" as a start = the first such image; as an end = the image just before it
        l = a[0] if lo == "start" else a[1] if lo == "end" else (o if o is not None else 10 ** 12) if lo == "other" else lo
        h = a[0] if hi == "start" else a[1] if hi == "end" else (o - 1 if o is not None else None) if hi == "other" else hi
        return (l is None or n >= l) and (h is None or n <= h)
    keysets = []
    for e in ents:
        keysets.append({k for k, im in e["images"].items()
                        if (not dsf or k.split("/")[0] in dsf) and (not status or im["status"] in status) and in_range(k)
                        and k in ms[e["id"]]})
    common = set.intersection(*keysets) if keysets else set()
    return ents, ms, keysets, common


def _keys(p, i, keysets, common):
    return sorted(common if p.get("same") else keysets[i])


def _gt_summary(keys):
    """Ground-truth object counts of the given images per subset and dataset (the 'model' that is always right)."""
    T = load_truth()
    out = {sb: {"all": {"n_img": 0, "n_gt": 0}, "ds": {}} for sb in scoring.SUBSETS}
    for k in keys:
        ds, sm = k.split("/", 1)
        t = T.get(ds, {}).get(sm)
        if not t:
            continue
        n = {"all": len(t["objs"]), "pure": 0, "notcut": 0, "partial": 0, "covered": 0}
        for o in t["objs"]:
            n["pure"] += o[2] == 0
            n["notcut"] += (o[2] & 1) == 0
            n["partial"] += bool(o[2] & 1)
            n["covered"] += bool(o[2] & 2)
        for sb in scoring.SUBSETS:
            for tgt in (out[sb]["all"], out[sb]["ds"].setdefault(ds, {"n_img": 0, "n_gt": 0})):
                tgt["n_img"] += 1
                tgt["n_gt"] += n[sb]
    return out


def api_leaderboard(p):
    """stats[subset] = {"all": summary (with curve), "ds": {dataset: summary}} per entry. One operating point per
    entry (best F1 on subset 'all', or the manual confidence) is used for every subset and dataset."""
    ents, ms, keysets, common = _setup(p)
    conf = p.get("conf")
    rows = []
    for i, e in enumerate(ents):
        keys = _keys(p, i, keysets, common)
        dsn = sorted({k.split("/")[0] for k in keys})
        P = scoring.prepare(ms[e["id"]], keys, dsn)
        base = scoring.stats(P, None, "all", e["has_conf"], conf, curve=True)
        used = base["conf"]
        # class recognition is judged on boxes matched without looking at the class (otherwise it is 100% by definition)
        PC = P if (p.get("agnostic") or e["agnostic"]) else scoring.prepare(
            matched(e, float(p.get("iou", 0.5)), True, bool(p.get("crop")), bool(p.get("one_to_one", True))), keys, dsn)
        # a run whose class names are unrelated to the ground-truth classes (e.g. prompt-free YOLOE) has no class recognition
        gnames = {str(v).strip().lower() for v in CLASSES.values()}
        rel = names_relate(e, gnames)
        # letter accuracy: share of detected lettered objects whose letter was read right (boxes matched ignoring class)
        ML = matched(e, float(p.get("iou", 0.5)), True, bool(p.get("crop")), True) if e.get("has_letters") else None
        la = lambda j, sub: scoring.letters(ML, [k for k in keys if j is None or k.split("/")[0] in {dsn[x] for x in (j if isinstance(j, list) else [j])}], sub)["acc_detected"] if ML is not None else None
        co = lambda r, j, sub: {**r, "cls_ok": scoring.stats(PC, j, sub, e["has_conf"], used)["cls_ok"] if rel else None, "letter_acc": la(j, sub)}
        st = {}
        vj = [dsn.index(d) for d in (p.get("view") or []) if d in dsn]
        for sub in scoring.SUBSETS:
            st[sub] = {"all": co(base if sub == "all" else scoring.stats(P, None, sub, e["has_conf"], used, curve=True), None, sub),
                       "ds": {ds: co(scoring.stats(P, j, sub, e["has_conf"], used), j, sub) for j, ds in enumerate(dsn)}}
            if 0 < len(vj) < len(dsn):   # the leaderboard "View": several datasets combined into one number set
                st[sub]["view"] = co(scoring.stats(P, vj, sub, e["has_conf"], used), vj, sub)
        rows.append({"id": e["id"], "label": disp(e), "short": e.get("short", e["label"]), "source": e["source"],
                     "has_conf": e["has_conf"], "has_letters": e.get("has_letters", False), "stats": st})
    keyset = sorted(common if p.get("same") else set().union(*keysets) if keysets else set())
    return {"rows": rows, "n_common": len(common), "gt": _gt_summary(keyset), "gt_cfg": GT_COST}


def api_letters(p):
    """Letter stats per entry that has letter data. The letter is judged on objects the model FOUND, matched by box
    only (class ignored): a model without reference images may call a lettered brick '2x2 brick', which must not hide
    that it read the letter. subset 'side' returns all four subsets in rows_by_sub."""
    p = {**p, "agnostic": True, "one_to_one": True}
    ents, ms, keysets, common = _setup(p)
    want = p.get("subset") if p.get("subset") in scoring.SUBSETS + ["side"] else "all"
    subs = scoring.SUBSETS if want == "side" else [want]
    by, skipped = {sb: [] for sb in subs}, []
    for i, e in enumerate(ents):
        if not e.get("has_letters"):
            skipped.append(e["label"])
            continue
        keys = _keys(p, i, keysets, common)
        for sb in subs:
            by[sb].append({"id": e["id"], "label": disp(e), "short": e.get("short", e["label"]),
                           **scoring.letters(ms[e["id"]], keys, sb)})
    out = {"rows": by["all"] if want == "side" else by[want], "skipped": skipped, "subset": want}
    if want == "side":
        out["rows_by_sub"] = by
    return out


def api_images(p):
    ents, ms, keysets, common = _setup(p)
    keys = sorted(common if p.get("same") else set().union(*keysets) if keysets else set())
    conf = p.get("conf")
    bconf = {}
    for i, e in enumerate(ents):
        ks = _keys(p, i, keysets, common)
        P = scoring.prepare(ms[e["id"]], ks, sorted({k.split("/")[0] for k in ks}))
        bconf[e["id"]] = scoring.stats(P, None, "all", e["has_conf"], conf)["conf"]
    out = []
    for k in keys:
        per = {}
        for e in ents:
            m = ms[e["id"]].get(k)
            if m is None:
                continue
            t = bconf[e["id"]]
            dets = [(d, tp) for d, tp, mg in m["dets"] if (t is None or (d["conf"] if d["conf"] is not None else 1.0) >= t) and mg != -2]
            tpn = sum(1 for _, tp in dets if tp)
            found = len({mg for d, tp, mg in m["dets"] if tp and (t is None or (d["conf"] if d["conf"] is not None else 1.0) >= t)})
            per[e["id"]] = [tpn, len(dets) - tpn, len(m["gts"]) - found]  # tp, fp, fn
        out.append({"key": k, "per": per})
    return {"images": out, "conf": bconf}


def gt_state():
    """From the edit log: (added, removed). added = {(key, id)} of objects added from the viewer and still present;
    removed = {(key, id): {"object": the full removed object, "was_added": bool}} that can be restored."""
    added, removed = set(), {}
    try:
        for line in GT_LOG.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            k = (r["key"], r["id"])
            if r["op"] == "add":
                added.add(k)
            elif r["op"] == "remove":
                removed[k] = {"object": r.get("object"), "was_added": k in added, "by": r.get("user")}
                added.discard(k)
            elif r["op"] == "restore":
                info = removed.pop(k, None)
                if info and info["was_added"]:
                    added.add((r["key"], r.get("new_id", r["id"])))
    except (OSError, ValueError):
        pass
    return added, removed


def gt_added():
    return gt_state()[0]


def _gt_file(key):
    ds, sample = key.split("/", 1)
    f = (DATASET_ROOT / "testImages" / ds / sample / "truth.json").resolve()
    if ".." in key or (DATASET_ROOT / "testImages").resolve() not in f.parents or not f.is_file():
        raise ValueError(f"no truth.json for {key}")
    return ds, f


def _gt_write(f, j):
    bak = f.with_name("truth.json.bak_masterCompare")   # the original, kept once
    if not bak.exists():
        shutil.copy2(f, bak)
    tmp = f.with_name("truth.json.tmp_masterCompare")
    tmp.write_text(json.dumps(j, indent=2), encoding="utf-8")
    os.replace(tmp, f)


def _gt_changed():
    global _TRUTH
    _TRUTH = None
    MATCH_CACHE.clear()


def api_gt_add(p):
    """Append one object to testImages/<ds>/<sample>/truth.json (coordinates given in org.png pixels)."""
    key = p["key"]
    ds, f = _gt_file(key)
    j = json.loads(f.read_text(encoding="utf-8"))
    x1o, y1o, _, _ = offsets(ds)
    is_crop = str(j.get("image", "org.png")).startswith("crop")
    dx, dy = (x1o, y1o) if is_crop else (0, 0)
    cls = int(p["class"])
    if cls not in CLASSES:
        raise ValueError("unknown class")
    b = [float(v) for v in p["bbox"]]
    if len(b) != 4 or b[2] <= b[0] or b[3] <= b[1]:
        raise ValueError("the box needs x2 > x1 and y2 > y1")
    b = [round(b[0]) - dx, round(b[1]) - dy, round(b[2]) - dx, round(b[3]) - dy]
    poly = p.get("poly")
    rings = [[[round(q[0]) - dx, round(q[1]) - dy] for q in ring] for ring in poly] if poly else \
            [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]]
    objs = j.setdefault("objects", [])
    nid = max([o.get("id", 0) for o in objs if isinstance(o.get("id"), int)] + [0]) + 1
    o = {"id": nid, "class": cls, "class_name": CLASSES[cls], "uncompleted": bool(p.get("partial")),
         "bbox": {"x": b[0], "y": b[1], "w": b[2] - b[0], "h": b[3] - b[1]}, "polygons": rings}
    if p.get("covered"):
        o["covered"] = True
    letter = str(p.get("letter") or "").strip().upper()[:1]
    if letter:
        o["letter"] = letter
    objs.append(o)
    _gt_write(f, j)
    with open(GT_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({**_who(), "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "op": "add", "key": key, "id": nid,
                             "from": p.get("from"), "object": o}) + "\n")
    _gt_changed()
    return {"id": nid}


def api_gt_remove(p):
    """Remove any object from truth.json. The removed object is kept in the log, so it can be restored."""
    key, oid = p["key"], int(p["id"])
    ds, f = _gt_file(key)
    j = json.loads(f.read_text(encoding="utf-8"))
    objs = j.get("objects", [])
    hit = [o for o in objs if o.get("id") == oid]
    if not hit:
        raise ValueError(f"object #{oid} not found")
    j["objects"] = [o for o in objs if o.get("id") != oid]
    _gt_write(f, j)
    with open(GT_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({**_who(), "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "op": "remove", "key": key, "id": oid, "object": hit[0]}) + "\n")
    _gt_changed()
    return {"ok": True}


def api_gt_restore(p):
    """Put a removed object back (its old id, or the next free one if that id has been taken meanwhile)."""
    key, oid = p["key"], int(p["id"])
    info = gt_state()[1].get((key, oid))
    if not info or not info.get("object"):
        raise ValueError("nothing to restore")
    ds, f = _gt_file(key)
    j = json.loads(f.read_text(encoding="utf-8"))
    objs = j.setdefault("objects", [])
    o = dict(info["object"])
    new_id = oid
    if any(x.get("id") == oid for x in objs):
        new_id = max([x.get("id", 0) for x in objs if isinstance(x.get("id"), int)] + [0]) + 1
        o["id"] = new_id
    objs.append(o)
    objs.sort(key=lambda x: x.get("id", 0))
    _gt_write(f, j)
    with open(GT_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({**_who(), "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "op": "restore", "key": key, "id": oid, "new_id": new_id}) + "\n")
    _gt_changed()
    return {"id": new_id}


def api_image(p):
    """One image for the viewer: ground truth objects (with polygons) and, per model, its detections with the match
    (gt_id, IoU) so the page can show what every model did with any object."""
    ents, ms, _, _ = _setup(p)
    key = p["key"]
    ds, sample = key.split("/", 1)
    t = load_truth()[ds][sample]
    bconf = p.get("bconf") or {}
    res = {"key": key, "w": t["w"], "h": t["h"], "crop": t["crop"], "truth": [], "models": {},
           "classes": [{"id": i, "name": n} for i, n in sorted(CLASSES.items())]}
    res["ground_other"] = t.get("others", [])
    added, removed = gt_state()
    res["removed"] = [{"id": i, "name": v["object"].get("class_name"), "letter": v["object"].get("letter", ""), "by": v.get("by")}
                      for (k, i), v in sorted(removed.items()) if k == key and v.get("object")]
    gt_all = {}
    for e in ents:
        m = ms[e["id"]].get(key)
        if m is None:
            continue
        im = e["images"][key]
        dx, dy = im.get("shift", (0, 0))
        polys = {}
        fn = getattr(PLUGINS.get(e["source"]), "polygons", None)
        run = next((r for r in RUNS if r["source"] == e["source"] and r["run_id"] == e["run_id"]), None)
        if fn and run:
            try:
                polys = fn(run, key, CTX) or {}
            except Exception:  # noqa: BLE001
                polys = {}
        gids = [g[3] if g[3] is not None else f"n{j}" for j, g in enumerate(m["gts"])]
        thr = bconf.get(e["id"])
        dets = []
        for d, tp, mg in m["dets"]:
            c = d["conf"] if d["conf"] is not None else 1.0
            if thr is not None and c < thr:
                continue
            poly = polys.get(d.get("i"))
            if poly and (dx or dy):
                poly = [[[q[0] + dx, q[1] + dy] for q in ring] for ring in poly]
            dets.append({"b": d["b"], "conf": d["conf"], "name": d["name"], "letter": d.get("letter"), "partial": d.get("partial"),
                         "tp": tp, "ignored": mg == -2, "gt_id": gids[mg] if tp else None,
                         "iou": float(scoring.iou_matrix([d["b"]], [m["gts"][mg][0]])[0, 0]) if tp else None,
                         "poly": poly or None})
        others = []
        for o in ([] if (p.get("agnostic") or e["agnostic"]) else im.get("others", [])):
            poly = polys.get(o.get("i"))
            if poly and (dx or dy):
                poly = [[[q[0] + dx, q[1] + dy] for q in ring] for ring in poly]
            others.append({**o, "poly": poly or None})
        hit = {x["gt_id"] for x in dets if x["tp"]}
        res["models"][e["id"]] = {"dets": dets, "others": others, "missed": [g for g in gids if g not in hit], "scope": gids,
                                  "ms": m["ms"], "cost": m["cost"], "status": m["status"]}
        for g, gid in zip(m["gts"], gids):
            gt_all[gid] = {"id": gid, "b": g[0], "name": g[4], "flags": g[2], "letter": g[5], "poly": g[6] or None,
                           "added": (key, gid) in added}
    res["truth"] = list(gt_all.values())
    return res


def api_timeline(p):
    """Per image TP/FP/FN of every entry in test order (datasets in name order, images by name), for all four subsets,
    at the entry's operating point (best-F1 confidence or the manual one). The page turns them into running averages."""
    ents, ms, keysets, common = _setup(p)
    conf = p.get("conf")
    keyset = sorted(common if p.get("same") else set().union(*keysets) if keysets else set())
    pos = {k: i for i, k in enumerate(keyset)}
    datasets, last = [], None
    for i, k in enumerate(keyset):
        d = k.split("/")[0]
        if d != last:
            datasets.append({"name": d, "start": i})
            last = d
    # first image of each dataset that shows a non-primary object (a class that is a small part of the dataset's ground truth)
    T = load_truth()
    for d in datasets:
        tot = {}
        for t in T.get(d["name"], {}).values():
            for o in t["objs"]:
                tot[o[4]] = tot.get(o[4], 0) + 1
        n_all = sum(tot.values()) or 1
        prim = {c for c, v in tot.items() if v / n_all >= 0.2}
        d["primary"] = sorted(prim)
        d["first_other"] = None
        for k in keyset:
            if k.split("/")[0] != d["name"]:
                continue
            t = T.get(d["name"], {}).get(k.split("/", 1)[1])
            if t and any(o[4] not in prim for o in t["objs"]):
                d["first_other"] = pos[k]
                d["first_other_class"] = next(o[4] for o in t["objs"] if o[4] not in prim)
                break
    out = []
    for i, e in enumerate(ents):
        keys = _keys(p, i, keysets, common)
        P = scoring.prepare(ms[e["id"]], keys, sorted({k.split("/")[0] for k in keys}))
        thr = scoring.stats(P, None, "all", e["has_conf"], conf)["conf"]
        idx, cnt = [], {sb: [[], [], [], []] for sb in scoring.SUBSETS}   # tp (detections), fp, fn, found (objects)
        for k in keys:
            m = ms[e["id"]].get(k)
            if m is None:
                continue
            gts = m["gts"]
            n = {"all": len(gts), "pure": 0, "notcut": 0, "partial": 0, "covered": 0}
            for g in gts:
                f = g[2]
                n["pure"] += f == 0
                n["notcut"] += (f & 1) == 0
                n["partial"] += bool(f & 1)
                n["covered"] += bool(f & 2)
            tp = {sb: 0 for sb in scoring.SUBSETS}
            fset = {sb: set() for sb in scoring.SUBSETS}
            fp = 0
            for d, tpf, mg in m["dets"]:
                c = d["conf"] if d["conf"] is not None else 1.0
                if thr is not None and c < thr:
                    continue
                if mg == -2:
                    continue   # inside an "Other" area: ignored
                if not tpf:
                    fp += 1
                    continue
                f = gts[mg][2]
                tp["all"] += 1
                fset["all"].add(mg)
                if f == 0:
                    tp["pure"] += 1; fset["pure"].add(mg)
                if not f & 1:
                    tp["notcut"] += 1; fset["notcut"].add(mg)
                if f & 1:
                    tp["partial"] += 1; fset["partial"].add(mg)
                if f & 2:
                    tp["covered"] += 1; fset["covered"].add(mg)
            idx.append(pos[k])
            for sb in scoring.SUBSETS:
                cnt[sb][0].append(tp[sb]); cnt[sb][1].append(fp); cnt[sb][2].append(n[sb] - len(fset[sb])); cnt[sb][3].append(len(fset[sb]))
        out.append({"id": e["id"], "label": disp(e), "short": e.get("short", e["label"]), "conf": thr, "idx": idx,
                    "counts": cnt})
    return {"n": len(keyset), "datasets": datasets, "rows": out}


def api_graph(p):
    """Running values for the "Over the test run" graph and its export: for every entry and image (test order) the
    precision, recall, F1, TP, FP, FN, AP and class recognition over the images behind it (window = last N images or all
    so far, restart = per dataset). p: subset, tl_win, tl_restart, tl_off (dataset names left out)."""
    import bisect
    tl = api_timeline(p)
    ents, ms, keysets, common = _setup(p)
    sb = p.get("subset") or "all"
    win, restart = int(p.get("tl_win") or 0), bool(p.get("tl_restart"))
    off = set(p.get("tl_off") or [])
    starts = [d["start"] for d in tl["datasets"]]
    gnames = {str(v).strip().lower() for v in CLASSES.values()}
    agp = bool(p.get("agnostic"))

    def prf(t, f, found, miss):
        some = t + f + found + miss > 0
        pr = t / (t + f) if t + f else (0.0 if some else None)
        rc = found / (found + miss) if found + miss else (0.0 if some else None)
        f1 = (2 * pr * rc / (pr + rc) if pr + rc else 0.0) if pr is not None and rc is not None else None
        return pr, rc, f1
    out = []
    for i, (e, r) in enumerate(zip(ents, tl["rows"])):
        pairs = [(k, ix) for k, ix in zip([k for k in _keys(p, i, keysets, common) if ms[e["id"]].get(k) is not None], r["idx"])
                 if k.split("/")[0] not in off]
        keys, idx = [k for k, _ in pairs], [ix for _, ix in pairs]
        thr = r["conf"]
        mag = ms[e["id"]] if agp or e["agnostic"] else matched(e, float(p.get("iou", 0.5)), True, bool(p.get("crop")), bool(p.get("one_to_one", True)))
        rel = names_relate(e, gnames)
        dsn = sorted({k.split("/")[0] for k in keys})
        P_ = scoring.prepare(ms[e["id"]], keys, dsn)
        PC_ = scoring.prepare(mag, keys, dsn)
        o = {"id": e["id"], "label": disp(e), "keys": keys, "idx": idx, **{m: [] for m in ("p", "r", "f1", "tp", "fp", "fn", "ap", "cls_ok")}}
        seg, prev = 0, None
        for j in range(len(keys)):
            d_now = bisect.bisect_right(starts, idx[j]) - 1
            if prev is not None and d_now != prev and restart:
                seg = j
            prev = d_now
            frm = seg if restart else 0
            if win:
                frm = max(frm, j - win + 1)
            s1 = scoring.stats(P_, None, sb, e["has_conf"], thr, rng=(frm, j))
            pr, rc, f1 = prf(s1["tp"], s1["fp"], s1["n_gt"] - s1["fn"], s1["fn"])
            cr = scoring.stats(PC_, None, sb, e["has_conf"], thr, rng=(frm, j))["cls_ok"] if rel else None
            for m, v in (("p", pr), ("r", rc), ("f1", f1), ("tp", s1["tp"]), ("fp", s1["fp"]), ("fn", s1["fn"]), ("ap", s1["ap"]), ("cls_ok", cr)):
                o[m].append(v)
        out.append(o)
    return {"rows": out}


def _image_values(p):
    """Per model the value of every image for time_ms / f1 / precision / recall (box plot and histogram):
    -> [(entry, confidence used, subset, {metric: [(dataset, value)]}, ["ALL", datasets...])]. Precision = TP/(TP+FP),
    recall = found/(found+missed), F1 = 2TP/(2TP+FP+missed); undefined values (no detections / no ground truth) are left out."""
    sb = p.get("subset") or "all"
    tl = api_timeline(p)
    ents, ms, keysets, common = _setup(p)
    out = []
    for i, (e, r) in enumerate(zip(ents, tl["rows"])):
        keys = [k for k in _keys(p, i, keysets, common) if ms[e["id"]].get(k) is not None]
        tp_, fp_, miss_, found_ = (r["counts"][sb][c] for c in range(4))
        vals = {"time_ms": [], "f1": [], "precision": [], "recall": []}
        for k, a, b, c, d in zip(keys, tp_, fp_, miss_, found_):
            ds = k.split("/")[0]
            ms_ = ms[e["id"]][k].get("ms")
            if ms_ is not None:
                vals["time_ms"].append((ds, float(ms_)))
            if a + b:
                vals["precision"].append((ds, a / (a + b)))
            if d + c:
                vals["recall"].append((ds, d / (d + c)))
            if 2 * a + b + c:
                vals["f1"].append((ds, 2 * a / (2 * a + b + c)))
        out.append((e, r["conf"], sb, vals, ["ALL"] + sorted({k.split("/")[0] for k in keys})))
    return out


HIST_HEAD = ["source", "label", "entry_id", "group", "metric", "subset", "confidence_used", "n_images", "bin", "bin_from", "bin_to",
             "count", "share"]


def api_hist(p):
    """Histogram of the same per-image values as the box plot: p["bins"] (default 20) equal bins per metric and group, the
    same for every model so they can be compared: 0-1 for F1 / precision / recall (the last bin includes 1), 0 to the
    largest time for time_ms (p["bins"] = "1s": time in 1-second bins). share = count / n_images. -> rows (HIST_HEAD)."""
    import numpy as np
    sec = str(p.get("bins") or "").lower() in ("1s", "sec", "second")   # time in whole seconds (other metrics: 20 bins)
    nb = 20 if sec else max(2, min(200, int(p.get("bins") or 20)))
    data = _image_values(p)
    rows = []
    groups = sorted({g for d in data for g in d[4]}, key=lambda x: (x != "ALL", x))
    for g in groups:
        for met in ("time_ms", "f1", "precision", "recall"):
            lists = {d[0]["id"]: np.array([x for ds, x in d[3][met] if g == "ALL" or ds == g], dtype=float) for d in data}
            top = 1.0 if met != "time_ms" else max([float(v.max()) for v in lists.values() if len(v)] + [1e-9])
            if sec and met == "time_ms":
                edges = np.arange(0, (min(int(top // 1000), 3000) + 1) * 1000 + 1, 1000.0)   # 0-1 s, 1-2 s, ... (the last bin includes its upper edge)
            else:
                edges = np.linspace(0, top, nb + 1)
            nbm = len(edges) - 1
            for e, conf, sb, vals, grs in data:
                v = lists[e["id"]]
                if g not in grs:
                    continue
                cnt = np.histogram(v, bins=edges)[0] if len(v) else np.zeros(nbm, dtype=int)
                for b in range(nbm):
                    rows.append([e["source"], disp(e), e["id"], g, met, sb, conf if conf is not None else "", len(v), b + 1,
                                 float(edges[b]), float(edges[b + 1]), int(cnt[b]), float(cnt[b] / len(v)) if len(v) else ""])
    return rows


BOX_HEAD = ["source", "label", "entry_id", "group", "metric", "subset", "confidence_used", "n_images", "min", "whisker_low", "q1",
            "median", "q3", "whisker_high", "max", "mean", "iqr", "n_outliers"]


def api_boxplot(p):
    """Box-plot numbers of the per-image time, F1, precision and recall: one row (BOX_HEAD) per model x group (all
    datasets, then each dataset) x metric. Per image: precision = TP/(TP+FP), recall = found/(found+missed), F1 =
    2TP/(2TP+FP+missed); an image where the value is undefined (no detections / no ground truth in the subset) is left
    out of that metric. The Subset setting decides which objects count."""
    import numpy as np
    rows = []
    for e, conf, sb, vals, groups in _image_values(p):
        for g in groups:
            for met, lst in vals.items():
                v = np.array([x for ds, x in lst if g == "ALL" or ds == g], dtype=float)
                base = [e["source"], disp(e), e["id"], g, met, sb, conf if conf is not None else ""]
                if not len(v):
                    rows.append(base + [0] + [""] * 10)
                    continue
                q1, med, q3 = (float(x) for x in np.percentile(v, [25, 50, 75]))
                iqr = q3 - q1
                inside = v[(v >= q1 - 1.5 * iqr) & (v <= q3 + 1.5 * iqr)]
                rows.append(base + [len(v), float(v.min()), float(inside.min()), q1, med, q3, float(inside.max()), float(v.max()),
                                    float(v.mean()), iqr, int(len(v) - len(inside))])
    return rows



def api_export(p):
    """CSV text for the data behind the charts. kind: stats | curves | letters_summary | letters_perletter |
    letters_confusion | letters_matrix | images. Every row repeats the settings used."""
    import csv
    import io
    kind = p.get("kind", "stats")
    cfg = {"iou": p.get("iou", 0.5), "conf_mode": "auto_best_f1" if p.get("conf") is None else f"manual_{p.get('conf')}",
           "same_images_only": int(bool(p.get("same"))), "crop_area_only": int(bool(p.get("crop"))),
           "class_agnostic": int(bool(p.get("agnostic"))), "one_to_one": int(bool(p.get("one_to_one", True))), "dataset_filter": "|".join(p.get("datasets") or []) or "all"}
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")

    def put(head, rows):
        w.writerow(head + list(cfg))
        for r in rows:
            w.writerow(list(r) + list(cfg.values()))

    if kind == "perclass":
        # wide format, ONE row per model: first the numbers over all classes (per subset and dataset group), then one block
        # per ground-truth class (per subset, over all datasets): gt, tp, fp, fn, precision, recall, f1, confidence_used, iou
        import re
        ents, ms, keysets, common = _setup(p)
        names = dict(CLASSES)
        gt_classes = [n for _, n in sorted(names.items()) if str(n).lower() != "other"]
        slug = lambda n: re.sub(r"[^a-z0-9]+", "_", str(n).lower()).strip("_")
        grp_ds = [("", None), ("d1", 1), ("d2", 2), ("d3", 3), ("d4", 4), ("d5wo", 5), ("d5w", 5)]
        stats_h = ["gt", "tp", "fp", "fn", "precision", "recall", "f1", "class_reg", "confidence_used", "iou"]
        head = ["source", "sub_source", "class_filter", "dataset", "conf_mode", "same_images_only", "crop_area_only", "class_agnostic", "one_to_one"]
        head += ["time_ms_mean"] + ["d%d_time_ms_mean" % n for n in range(1, 6)]   # average model time per image
        for g, _ in grp_ds:
            for sb in scoring.SUBSETS:
                head += [("%s_" % g if g else "") + sb + "_" + h for h in stats_h]
        for cn in gt_classes:
            for sb in scoring.SUBSETS:
                head += ["class_%s_%s_%s" % (slug(cn), sb, h) for h in stats_h]
        w.writerow(head)
        runs = [e["id"].rsplit(":", 1)[0] for e in ents]
        dsf = "|".join(p.get("datasets") or []) or "ALL"
        mode = "auto_best_f1" if p.get("conf") is None else "manual_%s" % p.get("conf")
        for i, e in enumerate(ents):
            keys = _keys(p, i, keysets, common)
            dsn = sorted({k.split("/")[0] for k in keys})
            P = scoring.prepare(ms[e["id"]], keys, dsn)
            used = scoring.stats(P, None, "all", e["has_conf"], p.get("conf"))["conf"] if e["has_conf"] else None
            shorts = [x.get("short", x["label"]) for x in ents]
            sub_src = e.get("short", e["label"]) if shorts.count(e.get("short", e["label"])) == 1 else "%s / %s" % (e["id"].split(":")[1] if ":" in e["id"] else "", e.get("short", e["label"]))
            # class registration: judged on boxes matched without looking at the class; blank when the run's class names
            # are unrelated to the ground truth (same rule as the leaderboard column)
            rel = names_relate(e, {str(v).strip().lower() for v in CLASSES.values()})
            agn = None
            if rel:
                agn = ms[e["id"]] if (p.get("agnostic") or e["agnostic"]) else matched(
                    e, float(p.get("iou", 0.5)), True, bool(p.get("crop")), bool(p.get("one_to_one", True)))
            pcs = {sb: scoring.perclass(ms[e["id"]], keys, sb, used, names, agn) for sb in scoring.SUBSETS}

            def cell(sb, g, di, cn):   # [gt, found, tp, fp] or None; cn None = all classes
                pc = pcs[sb]
                if g == "":
                    dd = pc["ALL"]
                else:
                    dname = next((d for d in pc if d.startswith("dataset%d_" % di)), None)
                    if dname is None:
                        return None
                    dd = pc[dname]
                items = [(c, v) for c, v in dd.items() if cn is None or c == cn]
                if di == 5:
                    items = [(c, v) for c, v in items if ("letter" in c.lower()) == (g == "d5w")]
                if not items:
                    return None
                return [sum(v[j] for _, v in items) for j in range(6)]

            def vals(c):
                if not c or (c[0] == 0 and c[2] == 0 and c[3] == 0):
                    return [""] * 10
                gt, fd, tp, fp, cn_, cok_ = c
                pr = tp / (tp + fp) if tp + fp else None
                rc = fd / gt if gt else None
                f1 = 2 * pr * rc / (pr + rc) if pr and rc else (0.0 if pr is not None and rc is not None else None)
                cr = cok_ / cn_ if cn_ else None
                return ["" if v is None else v for v in (gt, tp, fp, gt - fd, pr, rc, f1, cr, used, p.get("iou", 0.5))]

            row = [e["source"], sub_src, "ALL", dsf, mode, int(bool(p.get("same"))), int(bool(p.get("crop"))), int(bool(p.get("agnostic"))), int(bool(p.get("one_to_one", True)))]
            tms = scoring.stats(P, None, "all", e["has_conf"], used)["ms"]
            row.append("" if tms is None else tms)
            for n in range(1, 6):
                j = next((x for x, d in enumerate(dsn) if d.startswith("dataset%d_" % n)), None)
                v = scoring.stats(P, j, "all", e["has_conf"], used)["ms"] if j is not None else None
                row.append("" if v is None else v)
            for g, di in grp_ds:
                for sb in scoring.SUBSETS:
                    row += vals(cell(sb, g, di, None))
            for cn in gt_classes:
                for sb in scoring.SUBSETS:
                    row += vals(cell(sb, "", None, cn))
            w.writerow(row)
    elif kind in ("stats", "curves"):
        lb = api_leaderboard(p)
        if kind == "stats":
            cols = ["n_img", "n_gt", "n_det", "tp", "fp", "fn", "p", "r", "f1", "cls_ok", "letter_acc", "ap", "conf", "ms", "ms_med", "cost", "cost_per_img"] + ['f1_per_cost', 'p_per_cost', 'r_per_cost', 'f1_per_cost_img', 'p_per_cost_img', 'r_per_cost_img', 'time_per_cost', 'time_per_cost_img']
            rows = []
            for r in lb["rows"]:
                for sub, d in r["stats"].items():
                    for ds, sm in [("ALL", d["all"])] + sorted(d["ds"].items()):
                        rows.append([r["id"], r["source"], r["label"], ds, sub] + [sm.get(c) for c in cols])
            put(["entry_id", "source", "label", "dataset", "subset", "images", "gt", "detections", "tp", "fp", "fn",
                 "precision", "recall", "f1", "class_ok", "ap", "confidence_used", "ms_mean", "ms_median", "cost_total_usd",
                 "cost_per_image_usd", "f1_per_cost", "precision_per_cost", "recall_per_cost", "f1_per_cost_per_image",
                 "precision_per_cost_per_image", "recall_per_cost_per_image", "time_ms_per_cost", "time_ms_per_cost_per_image"], rows)
        else:
            rows = [[r["id"], r["label"], sub, c[0], c[1], c[2], c[3]] for r in lb["rows"] if r["has_conf"]
                    for sub, d in r["stats"].items() for c in d["all"].get("curve", [])]
            put(["entry_id", "label", "subset", "confidence", "precision", "recall", "f1"], rows)
    elif kind.startswith("letters"):
        lt = api_letters({**p, "subset": p.get("subset") if p.get("subset") != "side" else "all"})
        sub = lt["subset"]
        if kind == "letters_summary":
            cols = ["n_gt_letter", "detected", "missed", "correct", "answered", "errors", "acc_detected", "acc_overall",
                    "answer_rate", "false_letter", "nonletter_matched", "false_letter_rate", "top1_share"]
            put(["entry_id", "label", "subset"] + cols, [[r["id"], r["label"], sub] + [r[c] for c in cols] for r in lt["rows"]])
        elif kind == "letters_perletter":
            put(["entry_id", "label", "subset", "letter", "n", "correct", "accuracy", "errors", "most_common_wrong", "most_common_wrong_n"],
                [[r["id"], r["label"], sub, L, v["n"], v["correct"], v["acc"], v["errors"], v["top_wrong"], v["top_wrong_n"]]
                 for r in lt["rows"] for L, v in r["per_letter"].items()])
        elif kind == "letters_confusion":
            put(["entry_id", "label", "subset", "truth_letter", "predicted_letter", "count"],
                [[r["id"], r["label"], sub, L, pl or "(none)", c] for r in lt["rows"]
                 for L, v in sorted(r["confusion"].items()) for pl, c in sorted(v.items())])
        else:  # letters_matrix: one row per truth letter, one column per predicted letter
            letters = [chr(65 + i) for i in range(26)]
            put(["entry_id", "label", "subset", "truth_letter"] + ["pred_" + c for c in letters] + ["pred_(none)"],
                [[r["id"], r["label"], sub, L] + [r["confusion"].get(L, {}).get(pl, 0) for pl in letters] + [r["confusion"].get(L, {}).get("", 0)]
                 for r in lt["rows"] for L in letters])
    elif kind == "histogram":
        put(HIST_HEAD, api_hist(p))
    elif kind == "boxplot":
        put(BOX_HEAD, api_boxplot(p))
    elif kind == "images":
        im = api_images(p)
        ents, ms, _, _ = _setup(p)
        agp = bool(p.get("agnostic"))
        rows = []
        for e in ents:
            # class recognition on boxes matched without looking at the class (all subsets, all classes)
            mag = ms[e["id"]] if agp or e["agnostic"] else matched(e, float(p.get("iou", 0.5)), True, bool(p.get("crop")), bool(p.get("one_to_one", True)))
            t = im["conf"][e["id"]]
            for x in im["images"]:
                if e["id"] not in x["per"]:
                    continue
                k = x["key"]
                m = ms[e["id"]].get(k)
                ma = mag.get(k)
                cr = ""
                if ma:
                    ok = [c for (d, tp, mg), c in zip(ma["dets"], ma.get("cok") or []) if tp and (t is None or (d["conf"] if d["conf"] is not None else 1.0) >= t)]
                    n = len([1 for d, tp, mg in ma["dets"] if tp and (t is None or (d["conf"] if d["conf"] is not None else 1.0) >= t)])
                    cr = sum(ok) / n if n else ""
                tm = m["ms"] if m and m.get("ms") is not None else ""
                rows.append([k.split("/")[0], k.split("/")[1], e["id"], e["label"]] + x["per"][e["id"]] + [tm, tm / 1000 if tm != "" else "", cr])
        put(["dataset", "sample", "entry_id", "label", "tp", "fp", "fn", "time_ms", "time_s", "class_reg"], rows)
    elif kind == "graph":
        # the data behind "Over the test run": one row per model and image, in test order. Every value is the average over
        # the images so far, exactly as the graph draws it (window / restart as set above the graph).
        sb = p.get("subset") or "all"
        win, restart = int(p.get("tl_win") or 0), bool(p.get("tl_restart"))
        rows = []
        for r in api_graph(p)["rows"]:
            for j, k in enumerate(r["keys"]):
                ds, sm = k.split("/", 1)
                no = img_no(sm)
                rows.append([r["label"], r["id"], ds, sm, "" if no is None else no, r["idx"][j] + 1] + [r[m][j] for m in ("p", "r", "f1", "tp", "fp", "fn", "ap", "cls_ok")] + [sb, win or "all", int(restart)])
        put(["model", "entry_id", "dataset", "sample", "image_no", "graph_x", "precision", "recall", "f1", "tp", "fp", "fn", "ap", "class_reg",
             "subset", "avg_window_images", "restart_per_dataset"],
            [["" if v is None else v for v in r2] for r2 in rows])
    else:
        raise ValueError(f"unknown export kind {kind}")
    return {"filename": f"masterCompare_{kind}.csv", "csv": out.getvalue()}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body, separators=(",", ":")).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if ctype != "image/png" else "max-age=3600")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        try:
            if path == "/api/runs":
                with READ:
                    return self._send(200, api_runs())
            if path.startswith("/img/"):
                ds, sample = path[5:].split("/", 1)
                f = DATASET_ROOT / "testImages" / ds / sample / "org.png"
                if ".." in path or not f.is_file():
                    return self._send(404, b"", "text/plain")
                return self._send(200, f.read_bytes(), "image/png")
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            f = (HERE / "static" / rel).resolve()
            if (HERE / "static").resolve() not in f.parents or not f.is_file():
                return self._send(404, b"not found", "text/plain")
            ct = {"html": "text/html", "js": "text/javascript", "css": "text/css"}.get(f.suffix[1:], "application/octet-stream")
            return self._send(200, f.read_bytes(), ct + "; charset=utf-8")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._send(500, {"error": str(e)})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            n = int(self.headers.get("Content-Length") or 0)
            p = json.loads(self.rfile.read(n) or b"{}")
            _REQ.user = unquote(self.headers.get("X-User") or "").strip()[:40]
            _REQ.ip = self.client_address[0]
            # changes (config, rescans, ground truth) are exclusive; everything that only scores runs in parallel
            with (LOCK if path in ("/api/addroot", "/api/removeroot", "/api/refresh", "/api/gt/add", "/api/gt/remove", "/api/gt/restore") else READ):
                if path == "/api/addroot" or path == "/api/removeroot":
                    src, root = p.get("source"), str(p.get("root", "")).strip().replace("\\", "/")
                    if src not in PLUGINS:
                        return self._send(400, {"error": f"unknown source '{src}'"})
                    roots = CFG.setdefault("sources", {}).setdefault(src, {}).setdefault("roots", [])
                    if path == "/api/addroot":
                        if not Path(root).is_dir():
                            return self._send(400, {"error": f"not a folder: {root}"})
                        if root not in roots:
                            roots.append(root)
                    elif root in roots:
                        roots.remove(root)
                    CONFIG_FILE.write_text(json.dumps(CFG, indent=2), encoding="utf-8")
                    scan()
                    return self._send(200, api_runs())
                if path == "/api/refresh":
                    scan()
                    return self._send(200, api_runs())
                fn = {"/api/leaderboard": api_leaderboard, "/api/images": api_images, "/api/image": api_image,
                      "/api/letters": api_letters, "/api/export": api_export,
                      "/api/timeline": api_timeline, "/api/graph": api_graph,
    "/api/boxplot": lambda p: {"head": BOX_HEAD, "rows": api_boxplot(p)},
    "/api/hist": lambda p: {"head": HIST_HEAD, "rows": api_hist(p)}, "/api/gt/add": api_gt_add, "/api/gt/remove": api_gt_remove, "/api/gt/restore": api_gt_restore}.get(path)
                if not fn:
                    return self._send(404, {"error": "unknown"})
                return self._send(200, fn(p))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._send(500, {"error": str(e)})


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    port = int(os.environ.get("MC_PORT") or CFG.get("port", 8800))
    host = str(os.environ.get("MC_HOST") or CFG.get("host", "127.0.0.1"))
    for i, a in enumerate(sys.argv):   # python server.py --host 0.0.0.0 --port 8800  (host 0.0.0.0 = reachable by other PCs)
        if a == "--host" and i + 1 < len(sys.argv):
            host = sys.argv[i + 1]
        elif a == "--port" and i + 1 < len(sys.argv):
            port = int(sys.argv[i + 1])

    class Server(ThreadingHTTPServer):
        allow_reuse_address = False  # on Windows SO_REUSEADDR would let a second server bind the same port silently
        daemon_threads = True
        request_queue_size = 64

    try:
        srv = Server((host, port), H)
    except OSError:
        sys.exit(f"Port {port} is already in use - another masterCompare is probably running. Close it "
                 f"(or change \"port\" in config.json) and start again.")
    scan()  # runs load in the background; the page shows them as they arrive
    print(f"masterCompare on http://localhost:{port}  ({len(RUNS)} runs, plugins: {', '.join(PLUGINS)})", flush=True)
    if host not in ("127.0.0.1", "localhost", "::1"):
        import socket
        try:
            ips = sorted({i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)})
        except OSError:
            ips = []
        print("shared with the network (no login!): " + ", ".join(f"http://{i}:{port}" for i in ips or [host]), flush=True)
    if "--no-browser" not in sys.argv and host in ("127.0.0.1", "localhost", "0.0.0.0", "::1"):
        import webbrowser
        webbrowser.open(f"http://localhost:{port}")
    srv.serve_forever()
