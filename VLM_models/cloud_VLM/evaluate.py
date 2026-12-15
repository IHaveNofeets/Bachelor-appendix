"""Score finished tests (precision, recall, class ok), focused on objects that are NOT cut.

    python evaluate.py TEST [TEST ...] [--samples-file FILE] [--baseline TEST] [--errors] [--json OUT]

Matching is the viewer's: greedy box IoU >= 0.5 (highest IoU first) between prediction and truth in the
crop frame (truth is shifted with the OrgToCrop offsets stored in meta.json). "Cut" = truth `uncompleted`
(or `partial`) / prediction `partial`.

Headline numbers (non-cut):
  recall    = non-cut truth objects that were found / all non-cut truth objects
  precision = predictions on non-cut objects that are right / all predictions that are not cut. Predictions
              that match a CUT truth object, or are flagged partial and unmatched, are ignored, so a model is
              neither rewarded nor punished for the border objects.
  class ok  = matched non-cut pairs with the same class ("other" is right for every non-target class)
  score     = mean(precision, recall, class ok)   (the number prompts are ranked by)
The same numbers over all objects (cut included) are printed as "all"."""
import argparse
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

import yaml

from dataset import class_names, crop_offsets, refs_for, truth_to_crop

HERE = Path(__file__).resolve().parent


def iou(a, b):
    if not a or not b:
        return 0.0
    x1, y1, x2, y2 = max(a["x"], b["x"]), max(a["y"], b["y"]), min(a["x"] + a["w"], b["x"] + b["w"]), min(a["y"] + a["h"], b["y"] + b["h"])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    u = a["w"] * a["h"] + b["w"] * b["h"] - i
    return i / u if u > 0 else 0.0


def match(pred, truth, min_iou):
    pairs = sorted(((iou(p.get("bbox"), t.get("bbox")), i, j) for i, p in enumerate(pred) for j, t in enumerate(truth)),
                   key=lambda x: -x[0])
    pm, tm = {}, {}
    for v, i, j in pairs:
        if v >= min_iou and i not in pm and j not in tm:
            pm[i], tm[j] = (j, v), (i, v)
    return pm, tm


lc = lambda v: str(v if v is not None else "").strip().lower()
truth_cut = lambda o: bool(o.get("uncompleted") or o.get("partial"))
pred_cut = lambda o: bool(o.get("partial") or o.get("uncompleted"))


ALIAS = {}  # predicted class name -> truth class names it counts as (see --alias)


def same_class(p, t, targets):
    pn, tn = lc(p.get("class_name")), lc(t.get("class_name"))
    if pn and tn:
        return pn == tn or tn in ALIAS.get(pn, ()) or (pn == "other" and tn not in targets)
    return isinstance(p.get("class"), int) and p.get("class") == t.get("class")


def read_progress(out_root: Path) -> dict:
    last = {}
    f = out_root / "progress.jsonl"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                last[e["key"]] = e
    return last


def sample_counts(out_root: Path, dataset_root, key: str, entry: dict, min_iou: float, targets_cache: dict, to_crop=False):
    """Per-sample counts (a dict of numbers) plus the lists needed for the error report."""
    ds, sid = key.split("/", 1)
    d = out_root / ds / sid
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else entry
    truth = json.loads((Path(dataset_root) / "testImages" / ds / sid / "truth.json").read_text(encoding="utf-8"))
    if meta.get("crop"):
        truth = truth_to_crop(truth, meta["crop"])
    t_objs = truth.get("objects") or []
    p_objs, parsed = [], False
    if (d / "result.json").exists():
        r = json.loads((d / "result.json").read_text(encoding="utf-8"))
        p_objs, parsed = [o for o in (r.get("objects") or []) if isinstance(o, dict)], True
    if to_crop and not meta.get("crop"):
        # an org.png test: move truth and prediction into the crop frame, so it is scored on the same objects as a crop test
        off = crop_offsets(Path(dataset_root) / "testImages" / ds)
        org = json.loads((Path(dataset_root) / "testImages" / ds / sid / "truth.json").read_text(encoding="utf-8"))
        t_objs = truth_to_crop(org, off)["objects"]
        p_objs = truth_to_crop({"width": org["width"], "height": org["height"], "objects": p_objs}, off)["objects"]
        meta = {**meta, "crop": off}
    tk = (ds, bool(meta.get("refs")), bool(meta.get("crop")), tuple(meta.get("class_names") or ()))
    if meta.get("class_names"):  # recorded by the run (also covers --combine-classes)
        targets_cache[tk] = [lc(n) for n in meta["class_names"]]
    if tk not in targets_cache:
        refs = refs_for(dataset_root, ds, crop=bool(meta.get("crop"))) if meta.get("refs") else []
        targets_cache[tk] = [lc(n) for n in class_names(ds, refs)]
    targets = targets_cache[tk]

    pm, tm = match(p_objs, t_objs, min_iou)
    c = Counter(samples=1, parse_fail=0 if parsed else 1, n_pred=len(p_objs), n_truth=len(t_objs))
    errs = {"fp": [], "fn": [], "class": [], "cut": [], "letter": []}
    c["tp_all"], c["fp_all"], c["fn_all"] = len(pm), len(p_objs) - len(pm), len(t_objs) - len(tm)
    for i, (j, v) in pm.items():
        p, t = p_objs[i], t_objs[j]
        ok = same_class(p, t, targets)
        c["cls_all"] += ok
        c["iou_sum_all"] += v
        c["cutflag_ok"] += pred_cut(p) == truth_cut(t)
        if not ok:
            errs["class"].append((lc(p.get("class_name")), lc(t.get("class_name"))))
        if pred_cut(p) != truth_cut(t):
            errs["cut"].append(("pred cut" if pred_cut(p) else "pred not cut", "truth cut" if truth_cut(t) else "truth not cut"))
        if t.get("letter"):
            c["letter_n"] += 1
            good = lc(p.get("letter")) == lc(t.get("letter"))
            c["letter_ok"] += good
            if not good:
                errs["letter"].append((str(p.get("letter") or ""), str(t.get("letter"))))
        if not truth_cut(t):
            c["tp_nc"] += 1
            c["cls_nc"] += ok
            c["iou_sum_nc"] += v
    for j, t in enumerate(t_objs):
        if not truth_cut(t):
            c["truth_nc"] += 1
            if j not in tm:
                c["fn_nc"] += 1
                errs["fn"].append((lc(t.get("class_name")), t.get("bbox")))
    for i, p in enumerate(p_objs):
        if i not in pm and not pred_cut(p):
            c["fp_nc"] += 1
            errs["fp"].append((lc(p.get("class_name")), p.get("bbox")))
    c["duration"] = meta.get("duration_s") or 0
    c["cost"] = meta.get("cost_usd") or 0
    c["out_tokens"] = (meta.get("usage") or {}).get("output_tokens", 0)
    return c, errs


def ratio(a, b):
    return a / b if b else float("nan")


def metrics(c):
    p = ratio(c["tp_nc"], c["tp_nc"] + c["fp_nc"])
    r = ratio(c["tp_nc"], c["truth_nc"])
    k = ratio(c["cls_nc"], c["tp_nc"])
    pa, ra = ratio(c["tp_all"], c["tp_all"] + c["fp_all"]), ratio(c["tp_all"], c["n_truth"])
    return {"precision": p, "recall": r, "class_ok": k, "score": (p + r + k) / 3,
            "f1": ratio(2 * p * r, p + r), "iou": ratio(c["iou_sum_nc"], c["tp_nc"]),
            "all_precision": pa, "all_recall": ra, "all_class_ok": ratio(c["cls_all"], c["tp_all"]),
            "cutflag_ok": ratio(c["cutflag_ok"], c["tp_all"]), "letter_ok": ratio(c["letter_ok"], c["letter_n"]),
            "samples": c["samples"], "parse_fail": c["parse_fail"], "truth_nc": c["truth_nc"],
            "fp_nc": c["fp_nc"], "fn_nc": c["fn_nc"], "avg_s": ratio(c["duration"], c["samples"]),
            "avg_out_tokens": ratio(c["out_tokens"], c["samples"]), "cost": c["cost"]}


def total(cs):
    t = Counter()
    for c in cs:
        t.update(c)
    return t


def bootstrap(cs, n=1000, seed=1, ref=None):
    """95% CI of precision / recall / class ok / score over samples (paired with `ref` when given)."""
    rng, out = random.Random(seed), {k: [] for k in ("precision", "recall", "class_ok", "score")}
    for _ in range(n):
        idx = [rng.randrange(len(cs)) for _ in cs]
        m = metrics(total(cs[i] for i in idx))
        if ref is not None:
            m0 = metrics(total(ref[i] for i in idx))
            m = {k: m[k] - m0[k] for k in out}
        for k in out:
            if m[k] == m[k]:
                out[k].append(m[k])
    q = lambda v, f: sorted(v)[min(len(v) - 1, int(f * len(v)))] if v else float("nan")
    return {k: (q(v, 0.025), q(v, 0.975)) for k, v in out.items()}


def load_test(name, cfg, keys=None, min_iou=0.5, to_crop=False):
    out_root = Path(cfg["output_root"]) / name
    prog = read_progress(out_root)
    cache, per = {}, {}
    for key, e in prog.items():
        if keys is not None and key not in keys:
            continue
        per[key] = sample_counts(out_root, cfg["dataset_root"], key, e, min_iou, cache, to_crop)
    return per


def pct(v):
    return "  –  " if v != v else f"{100 * v:5.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tests", nargs="+")
    ap.add_argument("--samples-file", help="only these samples (default: every sample of the test)")
    ap.add_argument("--baseline", help="test to compare against (paired bootstrap on the shared samples)")
    ap.add_argument("--min-iou", type=float, default=0.5)
    ap.add_argument("--errors", action="store_true", help="print the error breakdown")
    ap.add_argument("--per-dataset", action="store_true")
    ap.add_argument("--alias", help='count predicted names as truth names, e.g. "playground slide=slide;rock panel=brown rock|gray rock"')
    ap.add_argument("--to-crop", action="store_true", help="score org.png tests in the crop frame too (compare them with crop tests)")
    ap.add_argument("--json", help="write the metrics of every test to this file")
    a = ap.parse_args()
    for part in (a.alias or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            ALIAS[lc(k)] = {lc(x) for x in v.split("|")}
    cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    keys = None
    if a.samples_file:
        keys = {l.strip() for l in Path(a.samples_file).read_text(encoding="utf-8").splitlines()
                if l.strip() and not l.strip().startswith("#")}
    tests = {t: load_test(t, cfg, keys, a.min_iou, a.to_crop) for t in a.tests + ([a.baseline] if a.baseline else [])}
    shared = set.intersection(*(set(v) for v in tests.values()))
    summary = {}
    print(f"{'test':34s} {'n':>3s} {'prec':>6s} {'recall':>6s} {'cls ok':>6s} {'score':>6s} | {'F1':>5s} {'IoU':>5s} {'all P':>5s} {'all R':>5s} {'all cls':>7s} {'cut ok':>6s} {'letter':>6s} | {'fp':>3s} {'fn':>3s} {'fail':>4s} {'s/img':>5s} {'outtok':>6s}")
    for name, per in tests.items():
        cs = [per[k][0] for k in sorted(shared)]
        m = metrics(total(cs))
        summary[name] = {**m, "ci": bootstrap(cs) if len(cs) > 1 else {}}
        print(f"{name[:34]:34s} {m['samples']:3d} {pct(m['precision'])}  {pct(m['recall'])}  {pct(m['class_ok'])}  {pct(m['score'])} | "
              f"{pct(m['f1'])} {m['iou']:5.3f} {pct(m['all_precision'])} {pct(m['all_recall'])} {pct(m['all_class_ok'])}   {pct(m['cutflag_ok'])} {pct(m['letter_ok'])} | "
              f"{m['fp_nc']:3d} {m['fn_nc']:3d} {m['parse_fail']:4d} {m['avg_s']:5.1f} {m['avg_out_tokens']:6.0f}")
        ci = summary[name]["ci"]
        if ci:
            print(f"{'':34s}     95% CI  prec {ci['precision'][0] * 100:.1f}-{ci['precision'][1] * 100:.1f}  recall {ci['recall'][0] * 100:.1f}-{ci['recall'][1] * 100:.1f}"
                  f"  cls {ci['class_ok'][0] * 100:.1f}-{ci['class_ok'][1] * 100:.1f}  score {ci['score'][0] * 100:.1f}-{ci['score'][1] * 100:.1f}")
        if a.per_dataset:
            for ds in sorted({k.split('/')[0] for k in shared}):
                dm = metrics(total(per[k][0] for k in sorted(shared) if k.startswith(ds + "/")))
                print(f"    {ds[:40]:40s} n={dm['samples']:3d} prec {pct(dm['precision'])} recall {pct(dm['recall'])} cls {pct(dm['class_ok'])} score {pct(dm['score'])}  (nc truth {dm['truth_nc']}, fp {dm['fp_nc']}, fn {dm['fn_nc']})")
        if a.errors:
            errs = {k: [] for k in ("fp", "fn", "class", "cut", "letter")}
            for k in shared:
                for kind, lst in per[k][1].items():
                    errs[kind] += lst
            print("    class confusions (pred -> truth):", dict(Counter(f"{p} -> {t}" for p, t in errs["class"]).most_common(8)))
            print("    false positives by class:", dict(Counter(c for c, _ in errs["fp"]).most_common(6)))
            print("    missed (non-cut) by class:", dict(Counter(c for c, _ in errs["fn"]).most_common(6)))
            print("    cut-flag errors:", dict(Counter(f"{p} / {t}" for p, t in errs["cut"])))
            print("    letter errors:", len(errs["letter"]), errs["letter"][:6])
    if a.baseline:
        base = [tests[a.baseline][k][0] for k in sorted(shared)]
        print(f"\nDelta vs baseline {a.baseline} (paired bootstrap over {len(shared)} shared samples, percentage points):")
        mb = metrics(total(base))
        for name, per in tests.items():
            if name == a.baseline:
                continue
            cs = [per[k][0] for k in sorted(shared)]
            m, ci = metrics(total(cs)), bootstrap(cs, ref=base)
            line = "  ".join(f"{k} {100 * (m[k] - mb[k]):+5.1f} [{ci[k][0] * 100:+.1f},{ci[k][1] * 100:+.1f}]" for k in ("precision", "recall", "class_ok", "score"))
            print(f"  {name[:34]:34s} {line}")
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
