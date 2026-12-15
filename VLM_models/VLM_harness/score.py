"""Score harness runs against truth.json; writes one object-level CSV per run:
runs/<model>/<dataset>/<run>/scores.csv.

Every truth object and every prediction gets one row. A truth object and a prediction are matched (one row,
status TP) when their boxes overlap with IoU >= --iou, ignoring class, so location, class and partial are scored
independently:
  location  TP / FN (missed truth) / FP (prediction without truth)
  count     per frame: rows with a truth object vs rows with a prediction
  class     class_correct on TP rows
  partial   partial_correct on TP rows (truth "uncompleted" vs the prediction's "partial" field; missing = wrong)
  letter    letter_correct on TP rows (truth OCR string vs the prediction's "letter" field; missing = wrong)
Filter truth_partial to exclude partial objects.
"""
import argparse
import csv
import json
import re
from pathlib import Path

from harness.parse import extract_json

ROOT = Path(__file__).parent
COLUMNS = [
    "model", "run", "frame", "status",
    "truth_id", "truth_class", "truth_partial", "truth_letter", "truth_x1", "truth_y1", "truth_x2", "truth_y2",
    "pred_index", "pred_label", "pred_partial", "pred_letter", "pred_x1", "pred_y1", "pred_x2", "pred_y2",
    "iou", "class_correct", "partial_correct", "letter_correct", "frame_error",
]


def norm_label(s: str) -> str:
    return re.sub(r"[\s_-]+", " ", str(s)).strip().lower()


def norm_letter(s: str) -> str:
    return s.strip().casefold()


def iou(a: list[float], b: list[float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def load_truth(record: dict) -> list[dict]:
    """Truth objects with boxes clipped to the crop area the model saw; objects fully outside it are dropped."""
    t = json.loads((ROOT / record["truth"]).read_text())
    W, H = record["image_size"]
    left, top, right, bottom = record.get("crop_offset", (0, 0, 0, 0))
    cx1, cy1, cx2, cy2 = left, top, W - right, H - bottom
    out = []
    for o in t["objects"]:
        b = o["bbox"]
        box = [max(b["x"], cx1), max(b["y"], cy1), min(b["x"] + b["w"], cx2), min(b["y"] + b["h"], cy2)]
        if box[2] - box[0] < 1 or box[3] - box[1] < 1:
            continue
        out.append({
            "id": o["id"], "class": o["class_name"], "partial": bool(o.get("uncompleted")),
            "letter": o.get("letter", ""), "bbox": box,
        })
    return out


def load_predictions(record: dict) -> list[dict]:
    """Use saved parsed detections, recovering new letter fields from raw output for older runs."""
    preds = [dict(p) for p in record.get("detections") or []]
    raw = record.get("raw")
    if not raw or all("letter" in p for p in preds):
        return preds

    obj = extract_json(raw)
    items = obj.get("objects", []) if isinstance(obj, dict) else obj
    if isinstance(items, list) and len(items) == len(preds):
        for pred, item in zip(preds, items):
            if "letter" not in pred and isinstance(item, dict):
                pred["letter"] = item.get("letter")
    return preds


def match(truth: list[dict], preds: list[dict], thr: float) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching by highest IoU, class-agnostic."""
    pairs = sorted(
        ((iou(t["bbox"], p["bbox"]), ti, pi) for ti, t in enumerate(truth) for pi, p in enumerate(preds)),
        reverse=True,
    )
    used_t, used_p, out = set(), set(), []
    for v, ti, pi in pairs:
        if v < thr:
            break
        if ti in used_t or pi in used_p:
            continue
        used_t.add(ti)
        used_p.add(pi)
        out.append((ti, pi, v))
    return out


def frame_rows(record: dict, model: str, run: str, frame: str, thr: float) -> list[dict]:
    truth = load_truth(record)
    preds = load_predictions(record)
    error = record.get("error") or record.get("request_error") or record.get("parse_error") or ""
    base = {"model": model, "run": run, "frame": frame, "frame_error": error}

    def truth_cols(t):
        x1, y1, x2, y2 = t["bbox"]
        return {"truth_id": t["id"], "truth_class": t["class"], "truth_partial": t["partial"],
                "truth_letter": t["letter"],
                "truth_x1": x1, "truth_y1": y1, "truth_x2": x2, "truth_y2": y2}

    def pred_cols(i, p):
        x1, y1, x2, y2 = p["bbox"]
        return {"pred_index": i, "pred_label": p["label"], "pred_partial": p.get("partial", ""),
                "pred_letter": p.get("letter", ""),
                "pred_x1": x1, "pred_y1": y1, "pred_x2": x2, "pred_y2": y2}

    rows = []
    matches = match(truth, preds, thr)
    matched_t = {ti for ti, _, _ in matches}
    matched_p = {pi for _, pi, _ in matches}
    for ti, pi, v in matches:
        t, p = truth[ti], preds[pi]
        partial = p.get("partial")
        letter = p.get("letter")
        rows.append({**base, "status": "TP", **truth_cols(t), **pred_cols(pi, p), "iou": round(v, 4),
                     "class_correct": norm_label(p["label"]) == norm_label(t["class"]),
                     "partial_correct": isinstance(partial, bool) and partial == t["partial"],
                     "letter_correct": (
                         isinstance(letter, str) and isinstance(t["letter"], str)
                         and norm_letter(letter) == norm_letter(t["letter"])
                     )})
    for ti, t in enumerate(truth):
        if ti not in matched_t:
            rows.append({**base, "status": "FN", **truth_cols(t)})
    for pi, p in enumerate(preds):
        if pi not in matched_p:
            rows.append({**base, "status": "FP", **pred_cols(pi, p)})
    return rows


def score_run(run_dir: Path, thr: float) -> Path | None:
    model = json.loads((run_dir / "meta.json").read_text())["model_name"]
    rows = []
    for f in sorted(run_dir.glob("*.json")):
        if f.name in ("meta.json", "summary.json"):
            continue
        record = json.loads(f.read_text())
        if record.get("truth"):
            rows.extend(frame_rows(record, model, run_dir.name, f.stem, thr))
    if not rows:
        return None
    out = run_dir / "scores.csv"
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", type=Path, nargs="*",
                    help="run folders or directories containing runs (default: everything in --runs)")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--iou", type=float, default=0.5, help="min IoU for a correct location")
    args = ap.parse_args()

    run_dirs = []
    for p in args.paths or [args.runs]:
        if (p / "meta.json").exists():
            run_dirs.append(p)
        else:
            run_dirs.extend(sorted(m.parent for m in p.rglob("meta.json")))
    for run_dir in run_dirs:
        out = score_run(run_dir, args.iou)
        if out:
            print(out)


if __name__ == "__main__":
    main()
