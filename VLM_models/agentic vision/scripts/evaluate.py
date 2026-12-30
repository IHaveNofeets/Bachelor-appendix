import argparse
import ast
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
IOU_THRESHOLD = 0.5


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a Qwen detector on prepared JSONL data.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "prepared_data")
    parser.add_argument("--split", choices=("validation", "train"), default="validation")
    parser.add_argument("--limit", type=int, default=1, help="Use 0 for the complete split")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def load_records(path, limit):
    with path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    return records if limit == 0 else records[:limit]


def read_example(record, data_dir):
    messages = record["messages"]
    image_part = next(
        item for item in messages[0]["content"] if item.get("type") == "image"
    )
    text_part = next(
        item for item in messages[0]["content"] if item.get("type") == "text"
    )
    image_path = data_dir / image_part["image"]
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    targets = json.loads(messages[1]["content"])
    return image, text_part["text"], targets, image_part["image"]


def parse_output(raw):
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        raise ValueError("No JSON array found")
    text = text[start : end + 1]
    try:
        result = json.loads(text)
        strict_json = True
    except json.JSONDecodeError:
        result = ast.literal_eval(text)
        strict_json = False
    if not isinstance(result, list):
        raise ValueError("Model output is not a JSON list")
    return result, strict_json


def box_iou(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def valid_detection(item):
    if not isinstance(item, dict):
        return False
    box = item.get("bbox_2d")
    return (
        isinstance(item.get("label"), str)
        and isinstance(box, list)
        and len(box) == 4
        and all(isinstance(value, (int, float)) and 0 <= value <= 1000 for value in box)
        and box[0] < box[2]
        and box[1] < box[3]
    )


def accumulate_metrics(predictions, targets, stats):
    classes = set(item["label"] for item in targets)
    classes.update(item.get("label") for item in predictions if isinstance(item, dict))
    for class_name in classes:
        if not isinstance(class_name, str):
            continue
        expected = [item for item in targets if item["label"] == class_name]
        emitted = [
            item
            for item in predictions
            if isinstance(item, dict) and item.get("label") == class_name and valid_detection(item)
        ]
        unmatched = set(range(len(expected)))
        matches = []
        for prediction in emitted:
            best_index, best_iou = None, 0.0
            for index in unmatched:
                score = box_iou(prediction["bbox_2d"], expected[index]["bbox_2d"])
                if score > best_iou:
                    best_index, best_iou = index, score
            if best_index is not None and best_iou >= IOU_THRESHOLD:
                unmatched.remove(best_index)
                matches.append((prediction, expected[best_index]))
        stats[class_name]["tp"] += len(matches)
        stats[class_name]["fp"] += len(emitted) - len(matches)
        stats[class_name]["fn"] += len(expected) - len(matches)
        stats[class_name]["iou_sum"] += sum(
            box_iou(prediction["bbox_2d"], target["bbox_2d"])
            for prediction, target in matches
        )
        stats[class_name]["matched"] += len(matches)
        if class_name == "2x2 brick with letter":
            for prediction, target in matches:
                if "letter" in target:
                    stats[class_name]["letter_total"] += 1
                    stats[class_name]["letter_correct"] += prediction.get("letter") == target["letter"]


def main():
    args = parse_args()
    if args.limit < 0 or args.max_new_tokens < 1:
        raise ValueError("limit cannot be negative and max-new-tokens must be positive")
    data_dir = args.data_dir.resolve()
    records = load_records(data_dir / f"{args.split}.jsonl", args.limit)
    if not records:
        raise ValueError("No records found for evaluation")

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    results = []
    class_stats = defaultdict(lambda: defaultdict(float))
    parseable = 0
    strict_json = 0
    valid_json = 0
    generation_seconds = 0.0
    for index, record in enumerate(records):
        image, prompt, targets, image_ref = read_example(record, data_dir)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(model.device)
        start_time = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
        elapsed = time.perf_counter() - start_time
        generation_seconds += elapsed
        response_tokens = generated[:, inputs["input_ids"].shape[1] :]
        raw = processor.batch_decode(response_tokens, skip_special_tokens=True)[0]
        predictions = None
        error = None
        try:
            predictions, is_strict_json = parse_output(raw)
            parseable += 1
            strict_json += is_strict_json
            if all(valid_detection(item) for item in predictions):
                valid_json += 1
            accumulate_metrics(predictions, targets, class_stats)
        except (ValueError, json.JSONDecodeError, SyntaxError) as exc:
            error = str(exc)
            accumulate_metrics([], targets, class_stats)
        results.append(
            {
                "image": image_ref,
                "raw_output": raw,
                "predictions": predictions,
                "parse_error": error,
                "generation_seconds": elapsed,
            }
        )
        print(f"[{index + 1}/{len(records)}] {elapsed:.2f}s {image_ref}", flush=True)

    metrics = {
        "model": args.model,
        "split": args.split,
        "evaluated_images": len(records),
        "strict_json_rate": strict_json / len(records),
        "parseable_detection_list_rate": parseable / len(records),
        "valid_detection_list_rate": valid_json / len(records),
        "mean_generation_seconds": generation_seconds / len(records),
        "classes": {},
    }
    for class_name, values in sorted(class_stats.items()):
        tp, fp, fn = values["tp"], values["fp"], values["fn"]
        metrics["classes"][class_name] = {
            "precision_iou_0_5": tp / (tp + fp) if tp + fp else 0.0,
            "recall_iou_0_5": tp / (tp + fn) if tp + fn else 0.0,
            "mean_matched_iou": values["iou_sum"] / values["matched"] if values["matched"] else 0.0,
            "true_positives": int(tp),
            "false_positives": int(fp),
            "false_negatives": int(fn),
        }
        if class_name == "2x2 brick with letter":
            metrics["classes"][class_name]["letter_accuracy"] = (
                values["letter_correct"] / values["letter_total"]
                if values["letter_total"]
                else None
            )
            metrics["classes"][class_name]["letter_examples"] = int(values["letter_total"])

    output_path = args.output or (ROOT / "runs" / f"{args.split}_baseline.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump({"metrics": metrics, "predictions": results}, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(json.dumps(metrics, indent=2))
    print(f"Results written to {output_path}")


if __name__ == "__main__":
    main()
