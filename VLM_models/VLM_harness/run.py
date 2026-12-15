"""Run models from models.yaml over dataset frames; sends crop.png, saves raw output, detections in org.png
pixels and annotated org images to runs/<model>/<dataset>/<timestamp>/.
Use --useRef to include examples from prompts/refrences/refImages/<dataset>/."""
import argparse
import json
import statistics
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import yaml
from PIL import Image

from harness.client import ModelClient
from harness.dataset import Frame, crop_to_org, find_frames
from harness.imaging import downscale, draw_detections, load_image
from harness.parse import parse_detections

ROOT = Path(__file__).parent
USER_PROMPT = "Detect every object in this image."


def run_model(name: str, cfg: dict, dataset: str, frames: list[Frame], system_prompt: str, user_prompt: str,
              out_root: Path, reference_paths: list[Path] | None = None,
              reference_truth_paths: dict[Path, Path] | None = None,
              save_annotated_images: bool = True):
    reference_images = []
    reference_truths = []
    for path in reference_paths or []:
        image = load_image(path)
        reference_images.append(downscale(image, cfg["max_side"]))
        truth_path = reference_truth_paths.get(path) if reference_truth_paths else None
        reference_truths.append(load_reference_truth(truth_path, path) if truth_path else None)
    run_dir = out_root / name / dataset / f"{datetime.now():%Y%m%d-%H%M%S-%f}"
    run_dir.mkdir(parents=True)
    (run_dir / "meta.json").write_text(json.dumps(
        {"model_name": name, "dataset": dataset, "config": cfg,
         "save_annotated_images": save_annotated_images,
         "system_prompt": system_prompt, "user_prompt": user_prompt,
         "reference_images": [str(path.resolve()) for path in reference_paths or []],
         "reference_truths": [str(reference_truth_paths[path].resolve())
                              if reference_truth_paths and path in reference_truth_paths else None
                              for path in reference_paths or []]},
        indent=2,
    ))

    client = ModelClient(cfg)
    latencies, usages, failures = [], [], 0
    if frames:
        warmup_image = Image.effect_noise((cfg["max_side"], cfg["max_side"]), 100).convert("RGB")
        print(f"  [{name}] warming up model with an untimed vision request")
        client.detect(system_prompt, user_prompt, warmup_image)

    for frame in frames:
        original = load_image(frame.org)
        crop = load_image(frame.crop)
        left, top, right, bottom = frame.offset
        record = {
            "image": str(frame.org), "crop": str(frame.crop),
            "truth": str(frame.truth) if frame.truth else None,
            "crop_offset": list(frame.offset), "image_size": original.size, "crop_size": crop.size,
        }
        out_json = run_dir / f"{frame.name}.json"
        if crop.size != (original.width - left - right, original.height - top - bottom):
            record["error"] = f"crop size {crop.size} does not match org {original.size} minus offsets {frame.offset}"
            failures += 1
            print(f"  [{name}] {frame.name}: {record['error']}")
            out_json.write_text(json.dumps(record, indent=2))
            continue
        sent = downscale(crop, cfg["max_side"])
        record["sent_size"] = sent.size
        try:
            raw, latency, usage = client.detect(system_prompt, user_prompt, sent,
                                                reference_images=reference_images,
                                                reference_truths=reference_truths)
        except Exception as e:  # keep going so one bad request doesn't kill a long run
            record["request_error"] = repr(e)
            failures += 1
            print(f"  [{name}] {frame.name}: request failed: {e}")
            out_json.write_text(json.dumps(record, indent=2))
            continue

        latencies.append(latency)
        usages.append(usage)
        record.update(raw=raw, latency_s=round(latency, 3), usage=usage)
        tok = (f", {usage['input_tokens']} in / {usage['output_tokens']} out tok"
               if "input_tokens" in usage else "")
        try:
            # Parse against the crop, then shift into org.png pixels (the truth.json coordinate space).
            dets, problems = parse_detections(
                raw, cfg["coord_format"], crop.size, sent.size, cfg.get("bbox_order", "xyxy")
            )
            dets = crop_to_org(dets, frame.offset)
            record.update(detections=[asdict(d) for d in dets], problems=problems)
            if save_annotated_images:
                draw_detections(original, dets).save(run_dir / f"{frame.name}.jpg", quality=90)
            print(f"  [{name}] {frame.name}: {len(dets)} objects, {latency:.1f}s{tok}"
                  + (f", {len(problems)} problems" if problems else ""))
        except ValueError as e:
            record["parse_error"] = str(e)
            failures += 1
            print(f"  [{name}] {frame.name}: parse failed: {e}")
        out_json.write_text(json.dumps(record, indent=2))

    summary = {"images": len(frames), "ok": len(frames) - failures, **summarize(latencies, usages)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    mean = f"{summary['mean_latency_s']:.2f}s" if latencies else "n/a"
    tok = (f", mean tokens {summary['mean_input_tokens']:.0f} in / {summary['mean_output_tokens']:.0f} out"
           if "mean_input_tokens" in summary else "")
    print(f"[{name}] done: {summary['ok']}/{len(frames)} ok, mean latency {mean}{tok} -> {run_dir}")


def summarize(latencies: list[float], usages: list[dict]) -> dict:
    out = {}
    if latencies:
        out.update(
            mean_latency_s=round(statistics.mean(latencies), 3),
            median_latency_s=round(statistics.median(latencies), 3),
            total_latency_s=round(sum(latencies), 3),
        )
    for key in ("input_tokens", "output_tokens", "prompt_tokens_per_s", "gen_tokens_per_s"):
        vals = [u[key] for u in usages if u.get(key) is not None]
        if vals:
            out[f"mean_{key}"] = round(statistics.mean(vals), 2)
            if key.endswith("_tokens"):
                out[f"total_{key}"] = sum(vals)
    return out


def find_references(reference_dir: Path) -> tuple[list[Path], dict[Path, Path]]:
    truth_paths = {}
    replaced_images = set()
    for truth_path in sorted(reference_dir.rglob("truth.json")):
        try:
            truth = json.loads(truth_path.read_text())
            image_name = truth["image"]
            if not isinstance(image_name, str) or Path(image_name).name != image_name:
                raise ValueError("image must be a filename in the annotation folder")
            named_image_path = truth_path.parent / image_name
            image_path = truth_path.parent / "crop.png"
            if not image_path.is_file():
                image_path = named_image_path
            elif image_path != named_image_path:
                replaced_images.add(named_image_path)
            if not image_path.is_file():
                raise ValueError(f"reference image not found: {image_path}")
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(f"invalid reference annotation {truth_path}: {error}") from error
        truth_paths[image_path] = truth_path

    standalone = (
        path for path in reference_dir.glob("*")
        if path.is_file() and path.suffix.lower() in {
            ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif",
        } and path not in replaced_images
    )
    return sorted(set(standalone) | truth_paths.keys()), truth_paths


def load_reference_truth(truth_path: Path, image_path: Path) -> dict:
    truth = json.loads(truth_path.read_text())
    if image_path.name != "crop.png" or truth.get("image") == "crop.png":
        return truth

    offsets_path = truth_path.parent.parent / "crop_offsets.json"
    if offsets_path.is_file():
        offsets = json.loads(offsets_path.read_text())["OrgToCrop"]
        left, top, right, bottom = offsets["x1"], offsets["y1"], offsets["x2"], offsets["y2"]
    else:
        left, top, right, bottom = 0, 0, 0, 0

    width = truth["width"] - left - right
    height = truth["height"] - top - bottom
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid crop dimensions in reference annotation {truth_path}")

    visible_objects = []
    for obj in truth.get("objects", []):
        bbox = obj["bbox"]
        x1 = max(bbox["x"] - left, 0)
        y1 = max(bbox["y"] - top, 0)
        x2 = min(bbox["x"] + bbox["w"] - left, width)
        y2 = min(bbox["y"] + bbox["h"] - top, height)
        if x2 <= x1 or y2 <= y1:
            continue
        obj["bbox"] = {"x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1}
        obj["polygons"] = [
            [[point[0] - left, point[1] - top] for point in polygon]
            for polygon in obj.get("polygons", [])
        ]
        visible_objects.append(obj)

    truth.update(image="crop.png", width=width, height=height, objects=visible_objects)
    return truth


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images", type=Path, help="Images folder, one dataset folder, or one frame folder")
    model_group = ap.add_mutually_exclusive_group(required=True)
    model_group.add_argument("-m", "--models", nargs="+", help="model names from the config")
    model_group.add_argument("--all-models", action="store_true",
                             help="queue every model in the config over the selected datasets")
    ap.add_argument("--config", type=Path, default=ROOT / "models.yaml")
    ap.add_argument("--prompt", type=Path,
                    help="override the model-family system prompt for every selected model")
    ap.add_argument("--useRef", action="store_true", help="include reference images and annotations for each dataset")
    ap.add_argument("--out", type=Path, default=ROOT / "runs")
    ap.add_argument("--stride", type=int, default=1, help="use every n-th frame of each dataset")
    ap.add_argument("--limit", type=int, help="max number of frames per dataset")
    ap.add_argument("--skip-annotated-images", action="store_true",
                    help="save predictions and metadata but do not write annotated preview JPGs")
    args = ap.parse_args()

    config = yaml.safe_load(args.config.read_text())
    models = list(config["models"]) if args.all_models else (args.models or [])
    unknown = [m for m in models if m not in config["models"]]
    if unknown:
        raise SystemExit(f"unknown models {unknown}; available: {list(config['models'])}")

    datasets = {ds: frames[::args.stride][:args.limit] for ds, frames in find_frames(args.images).items()}
    if not any(datasets.values()):
        raise SystemExit(f"no frames (folders with crop.png) found in {args.images}")

    run_count = len(models) * len(datasets)
    print(f"Queueing {run_count} model/dataset runs across {len(models)} models and {len(datasets)} datasets.")

    prompt_files = config.get("prompts", {})
    references = {}
    if args.useRef:
        reference_dir = ROOT / "prompts" / "refrences" / "refImages"
        try:
            references = {dataset: find_references(reference_dir / dataset) for dataset in datasets}
        except ValueError as error:
            raise SystemExit(str(error)) from error
    failed_runs = []
    for name in models:
        cfg = {**config.get("defaults", {}), **config["models"][name]}
        if args.prompt:
            system_prompt = args.prompt.read_text()
        else:
            prompt_family = cfg.get("prompt_family", "qwen")
            prompt_file = prompt_files.get(prompt_family)
            if prompt_file is None and prompt_family == "qwen":
                prompt_file = "prompts/detection_system.txt"
            if prompt_file is None:
                raise SystemExit(f"no system prompt configured for prompt family {prompt_family!r}")
            prompt_path = ROOT / prompt_file
            system_prompt = prompt_path.read_text()
        for dataset, frames in datasets.items():
            reference_paths, reference_truth_paths = references.get(dataset, ([], {}))
            try:
                run_model(name, cfg, dataset, frames, system_prompt, USER_PROMPT, args.out,
                          reference_paths=reference_paths, reference_truth_paths=reference_truth_paths,
                          save_annotated_images=not args.skip_annotated_images)
            except Exception as error:
                failure = f"{name}/{dataset}: {error!r}"
                failed_runs.append(failure)
                print(f"[queue] run failed; continuing: {failure}", file=sys.stderr)

    if failed_runs:
        raise SystemExit(f"{len(failed_runs)} queued run(s) failed")


if __name__ == "__main__":
    main()
