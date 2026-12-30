import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = {
    0: "2x4 brick",
    1: "Slide",
    2: "Brown rock",
    3: "gray rock",
    4: "2x2 brick",
    5: "2x2 brick with letter",
}
PROMPT = (
    "Detect every visible object in this conveyor image. Return only a JSON array. "
    "For each object include label, bbox_2d as [x1,y1,x2,y2] in 0-1000 coordinates "
    "relative to the image, and partial as a boolean. For a 2x2 brick with letter, "
    "include letter only when it is visible. Use only these labels: "
    "2x4 brick, Slide, Brown rock, gray rock, 2x2 brick, 2x2 brick with letter. "
    "Sort objects top-to-bottom, then left-to-right. Return [] if no objects are visible."
)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare crop-based Qwen detection data.")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "trainImages")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "prepared_data")
    parser.add_argument("--max-image-side", type=int, default=1024)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--embargo", type=int, default=10)
    parser.add_argument("--reuse-images", action="store_true")
    return parser.parse_args()


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def normalized_box(obj, offsets, width, height):
    bbox = obj["bbox"]
    x1 = bbox["x"] - offsets["x1"]
    y1 = bbox["y"] - offsets["y1"]
    x2 = x1 + bbox["w"]
    y2 = y1 + bbox["h"]
    clipped = x1 < 0 or y1 < 0 or x2 > width or y2 > height
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    box = [
        round(1000 * x1 / width),
        round(1000 * y1 / height),
        round(1000 * x2 / width),
        round(1000 * y2 / height),
    ]
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box, clipped


def prepare_objects(annotation, offsets, width, height, counters):
    objects = []
    for obj in annotation["objects"]:
        class_id = obj["class"]
        if class_id == 6:
            counters["dropped_other_objects"] += 1
            continue
        if class_id not in CLASS_NAMES:
            raise ValueError(f"Unknown class id {class_id}")
        if obj["class_name"] != CLASS_NAMES[class_id]:
            raise ValueError(
                f"Class name mismatch for class {class_id}: {obj['class_name']!r}"
            )
        result = normalized_box(obj, offsets, width, height)
        if result is None:
            counters["fully_outside_objects"] += 1
            continue
        box, crop_clipped = result
        target = {
            "label": CLASS_NAMES[class_id],
            "bbox_2d": box,
            "partial": bool(obj.get("uncompleted", False) or crop_clipped),
        }
        if class_id == 5 and obj.get("letter"):
            target["letter"] = obj["letter"]
        objects.append(target)
        counters[f"class:{CLASS_NAMES[class_id]}"] += 1
        if target["partial"]:
            counters["partial_objects"] += 1
    objects.sort(key=lambda item: (item["bbox_2d"][1], item["bbox_2d"][0]))
    return objects


def draw_debug(image_path, output_path, objects):
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for obj in objects:
        x1, y1, x2, y2 = obj["bbox_2d"]
        box = (
            round(x1 * width / 1000),
            round(y1 * height / 1000),
            round(x2 * width / 1000),
            round(y2 * height / 1000),
        )
        color = "red" if obj["partial"] else "lime"
        label = obj["label"]
        if "letter" in obj:
            label += f" {obj['letter']}"
        if obj["partial"]:
            label += " partial"
        draw.rectangle(box, outline=color, width=3)
        draw.text((box[0], max(0, box[1] - 14)), label, fill=color)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=92)


def split_indices(count, validation_ratio, embargo):
    validation_start = round(count * (1 - validation_ratio))
    if validation_start <= embargo or count - validation_start <= embargo:
        raise ValueError("Embargo is too large for a dataset folder")
    train = range(0, validation_start - embargo)
    validation = range(validation_start + embargo, count)
    excluded = set(range(validation_start - embargo, validation_start + embargo))
    return {"train": train, "validation": validation}, excluded


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            file.write("\n")


def main():
    args = parse_args()
    if args.max_image_side < 1 or args.embargo < 0:
        raise ValueError("max-image-side must be positive and embargo cannot be negative")
    if not 0 < args.validation_ratio < 1:
        raise ValueError("validation-ratio must be between 0 and 1")
    output_dir = args.output_dir.resolve()
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    records = {"train": [], "validation": []}
    excluded_records = []
    debug_samples = []
    totals = Counter()
    split_stats = {name: Counter() for name in records}

    dataset_dirs = sorted(path for path in args.input_dir.glob("dataset*") if path.is_dir())
    if not dataset_dirs:
        raise FileNotFoundError(f"No dataset folders found under {args.input_dir}")

    for dataset_dir in dataset_dirs:
        offsets = read_json(dataset_dir / "crop_offsets.json")["OrgToCrop"]
        sample_dirs = sorted(path for path in dataset_dir.glob("image_*") if path.is_dir())
        assignments, excluded = split_indices(
            len(sample_dirs), args.validation_ratio, args.embargo
        )
        split_for_index = {
            index: split_name
            for split_name, indices in assignments.items()
            for index in indices
        }

        for index, sample_dir in enumerate(sample_dirs):
            if index in excluded:
                excluded_records.append(
                    {"dataset": dataset_dir.name, "sample": sample_dir.name, "reason": "temporal_embargo"}
                )
                continue

            split_name = split_for_index[index]
            annotation = read_json(sample_dir / "truth.json")
            source_image = sample_dir / "crop.png"
            with Image.open(source_image) as opened:
                width, height = opened.size
            expected_size = (
                annotation["width"] - offsets["x1"] - offsets["x2"],
                annotation["height"] - offsets["y1"] - offsets["y2"],
            )
            if (width, height) != expected_size:
                raise ValueError(
                    f"Crop size mismatch in {sample_dir}: {(width, height)} != {expected_size}"
                )
            targets = prepare_objects(annotation, offsets, width, height, split_stats[split_name])
            scale = min(1, args.max_image_side / max(width, height))
            resized = (round(width * scale), round(height * scale))

            image_ref = Path("images") / dataset_dir.name / f"{sample_dir.name}.jpg"
            destination = output_dir / image_ref
            destination.parent.mkdir(parents=True, exist_ok=True)
            reuse_image = False
            if args.reuse_images and destination.is_file():
                with Image.open(destination) as existing:
                    reuse_image = existing.size == resized
            if not reuse_image:
                with Image.open(source_image) as opened:
                    image = opened.convert("RGB")
                if image.size != resized:
                    image = image.resize(resized, Image.Resampling.LANCZOS)
                image.save(destination, "JPEG", quality=90)
            target_text = json.dumps(targets, ensure_ascii=False, separators=(",", ":"))
            records[split_name].append(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": image_ref.as_posix()},
                                {"type": "text", "text": PROMPT},
                            ],
                        },
                        {"role": "assistant", "content": target_text},
                    ]
                }
            )
            split_stats[split_name]["images"] += 1
            split_stats[split_name]["empty_images"] += not targets
            split_stats[split_name]["letter_labels"] += sum("letter" in obj for obj in targets)
            totals["images"] += 1
            if targets and dataset_dir.name not in {item[0] for item in debug_samples}:
                debug_samples.append((dataset_dir.name, destination, targets))

    for split_name, split_records in records.items():
        write_jsonl(output_dir / f"{split_name}.jsonl", split_records)
    (output_dir / "test.jsonl").unlink(missing_ok=True)
    write_jsonl(output_dir / "excluded.jsonl", excluded_records)
    for dataset_name, image_path, targets in debug_samples:
        draw_debug(image_path, output_dir / "debug" / f"{dataset_name}.jpg", targets)

    manifest = {
        "source_dir": str(args.input_dir.resolve()),
        "image_size_long_side_max": args.max_image_side,
        "validation_ratio": args.validation_ratio,
        "temporal_embargo_samples_per_boundary": args.embargo,
        "coordinate_format": "integer xyxy values in [0, 1000], relative to resized image aspect ratio",
        "classes": CLASS_NAMES,
        "splits": {name: dict(stats) for name, stats in split_stats.items()},
        "excluded_temporal_embargo_samples": len(excluded_records),
        "total_images": totals["images"],
        "dropped_other_objects": sum(stats["dropped_other_objects"] for stats in split_stats.values()),
        "fully_outside_objects": sum(stats["fully_outside_objects"] for stats in split_stats.values()),
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(json.dumps(manifest["splits"], indent=2))
    print(f"Excluded temporal samples: {len(excluded_records)}")
    print(f"Prepared data: {output_dir}")


if __name__ == "__main__":
    main()