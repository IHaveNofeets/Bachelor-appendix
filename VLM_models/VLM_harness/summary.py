"""Print per-run detection, class, partial, and letter scores from scores.csv (run score.py first)."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from score import norm_label

ROOT = Path(__file__).parent


def pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "  n/a "


def summarize(rows):
    tp = [r for r in rows if r["status"] == "TP"]
    fn = sum(r["status"] == "FN" for r in rows)
    fp = sum(r["status"] == "FP" for r in rows)
    counts = defaultdict(lambda: [0, 0])  # (run, frame) -> [truth objects, detections]
    for r in rows:
        c = counts[(r["run"], r["frame"])]
        c[0] += r["status"] != "FP"
        c[1] += r["status"] != "FN"
    exact = sum(t == d for t, d in counts.values())
    abs_err = sum(abs(t - d) for t, d in counts.values()) / len(counts) if counts else 0
    mean_iou = sum(float(r["iou"]) for r in tp) / len(tp) if tp else 0
    return {
        "TP/FN/FP": f"{len(tp)}/{fn}/{fp}",
        "precision": pct(len(tp), len(tp) + fp),
        "recall": pct(len(tp), len(tp) + fn),
        "F1": pct(2 * len(tp), 2 * len(tp) + fn + fp),
        "IoU": f"{mean_iou:.3f}",
        "exact count": pct(exact, len(counts)),
        "count MAE": f"{abs_err:.2f}",
        "class acc": pct(sum(r["class_correct"] == "True" for r in tp), len(tp)),
        "partial acc": pct(sum(r["partial_correct"] == "True" for r in tp), len(tp)),
        "letter acc": (
            pct(sum(r["letter_correct"] == "True" for r in tp), len(tp))
            if rows and "letter_correct" in rows[0] else "  n/a "
        ),
    }


def summarize_class(rows, class_name):
    target = norm_label(class_name)
    class_tp = sum(
        row["status"] == "TP"
        and norm_label(row.get("truth_class", "")) == target
        and norm_label(row.get("pred_label", "")) == target
        for row in rows
    )
    truth_count = sum(
        row["status"] in ("TP", "FN")
        and norm_label(row.get("truth_class", "")) == target
        for row in rows
    )
    predicted_count = sum(
        row["status"] == "FP" and norm_label(row.get("pred_label", "")) == target
        or row["status"] == "TP" and norm_label(row.get("pred_label", "")) == target
        for row in rows
    )
    class_fn = truth_count - class_tp
    class_fp = predicted_count - class_tp
    return {
        "TP/FN/FP": f"{class_tp}/{class_fn}/{class_fp}",
        "precision": pct(class_tp, predicted_count),
        "recall": pct(class_tp, truth_count),
        "F1": pct(2 * class_tp, 2 * class_tp + class_fn + class_fp),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", type=Path, nargs="*",
                    help="run folders or directories containing runs (default: everything in runs/)")
    ap.add_argument("--exclude-partial", action="store_true", help="drop truth objects marked uncompleted")
    ap.add_argument("--class", dest="target_class",
                    help="report target-class precision/recall/F1; target-class predictions on other objects count as false positives")
    args = ap.parse_args()

    csvs = []
    for p in args.paths or [ROOT / "runs"]:
        csvs.extend([p / "scores.csv"] if (p / "scores.csv").exists() else sorted(p.rglob("scores.csv")))
    by_model = defaultdict(list)
    for f in csvs:
        rows = list(csv.DictReader(f.open()))
        if args.exclude_partial:
            rows = [r for r in rows if r["status"] == "FP" or r["truth_partial"] != "True"]
        if not rows:
            continue

        meta_path = f.parent / "meta.json"
        metadata = {}
        if meta_path.exists():
            with meta_path.open() as meta_file:
                metadata = json.load(meta_file)
        dataset = metadata.get("dataset") or f.parent.parent.name
        model = metadata.get("model_name") or rows[0].get("model", "unknown")
        by_model[model].append((f"{dataset}/{f.parent.name}", rows))

    for model, files in sorted(by_model.items()):
        table = {}
        for dataset_run, rows in files:
            table[dataset_run] = (
                summarize_class(rows, args.target_class) if args.target_class
                else summarize(rows)
            )
        if not table:
            continue

        cols = list(next(iter(table.values())))
        name_w = max([len("dataset/run")] + [len(m) for m in table])
        widths = [max(len(c), *(len(v[c]) for v in table.values())) for c in cols]

        heading = model
        if args.target_class:
            heading += f" (class: {args.target_class})"
        if args.exclude_partial:
            heading += " (partials excluded)"
        print(f"\n{heading}")
        print("  ".join(["dataset/run".ljust(name_w)] + [c.rjust(w) for c, w in zip(cols, widths)]))
        for m, v in table.items():
            print("  ".join([m.ljust(name_w)] + [v[c].rjust(w) for c, w in zip(cols, widths)]))


if __name__ == "__main__":
    main()
