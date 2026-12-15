"""Benchmark Claude models on the dataset and save JSON answers. Backends: the Anthropic
Messages API (needs ANTHROPIC_API_KEY) or `claude -p` (uses a Claude subscription login).

    python run.py run --test-name pilot --max-tests 5 [--dry-run]
    python run.py summary --test-name pilot
    python run.py show --test-name pilot [--sample <dataset>/<sampleId> | --index N]
"""
import argparse
import base64
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import yaml

from autolimit import AutoLimiter
from api_client import (Client, build_messages, cost_usd, describe_request, encode_image,
                        estimate_image_tokens, scale_coords)
from cli_client import CliClient
from tool_client import ToolClient
from harness_client import HarnessClient, capture_messages, describe_request_harness, encode_image_harness
from dataset import class_names, list_samples, refs_for, select_range
from extract import extract_json

HERE = Path(__file__).resolve().parent
MAX_CONSECUTIVE_ERRORS = 3
# Statuses that count as a finished sample; error and timeout are retried on the next run.
DONE_STATUSES = {"ok", "parse_error", "refusal", "truncated"}
TRUTH_KEYS = ("image", "width", "height", "objects")


def rename_fields(obj: dict, renames) -> dict:
    """Object with keys renamed (e.g. truth "uncompleted" -> prompt schema "partial"), order kept."""
    if not renames or not isinstance(obj, dict):
        return obj
    return {renames.get(k, k): v for k, v in obj.items()}


def load_config(args) -> dict:
    cfg = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8")) or {}
    for k, v in vars(args).items():
        if v is not None and k not in ("cmd",):
            cfg[k] = v
    if isinstance(cfg.get("datasets"), str):
        cfg["datasets"] = [s.strip() for s in cfg["datasets"].split(",") if s.strip()]
    if not cfg.get("test_name"):
        cfg["test_name"] = f"{datetime.now():%Y%m%d_%H%M%S}_{cfg['model']}"
    return cfg


# ---- request ------------------------------------------------------------------
class RequestBuilder:
    """Renders the prompt and image blocks. Encoded ref images are cached per dataset, and the
    system prompt only depends on the dataset, so the cached prefix is identical across samples."""

    def __init__(self, cfg, datasets=None):
        self.cfg = cfg
        self.template = (HERE / cfg["prompt_file"]).read_text(encoding="utf-8")
        self._refs, self._names, self._images, self._lock = {}, {}, {}, threading.Lock()
        # --combine-classes: the classes and refs of all these datasets are merged and used for every sample
        self.combined = sorted(datasets) if cfg.get("combine_classes") and datasets else None

    def _encode(self, path):
        c = self.cfg
        if c["backend"] == "harness":  # the harness's own image handling: downscale to max_side, JPEG
            return encode_image_harness(path, c["max_side"], c.get("harness_path") or "")
        return encode_image(path, c["max_long_edge"], c["max_pixels"], c["jpeg_quality"])

    def _ref_image(self, ref):
        with self._lock:
            if ref.key not in self._images:
                self._images[ref.key] = self._encode(ref.image)
            return self._images[ref.key]

    def _dataset_refs(self, dataset):
        if not self.cfg["use_refs"]:
            return []
        if dataset not in self._refs:
            self._refs[dataset] = refs_for(self.cfg["dataset_root"], dataset, crop=self.cfg["use_crop"])
        return self._refs[dataset]

    def all_refs(self, dataset):
        """Refs sent with a sample of this dataset: its own, or those of all selected datasets when combined."""
        if self.combined is None:
            return self._dataset_refs(dataset)
        return [r for ds in self.combined for r in self._dataset_refs(ds)]

    def class_names(self, dataset):
        """The target class names in the prompt, from every ref of the dataset (not only the ones sent) so the prompt stays
        stable. Combined: the names of all selected datasets, each from its own refs."""
        key = "*" if self.combined is not None else dataset
        if key not in self._names:
            names = []
            for ds in (self.combined or [dataset]):
                for n in class_names(ds, self._dataset_refs(ds)):
                    if n not in names:
                        names.append(n)
            self._names[key] = names
        return self._names[key]

    def build(self, sample):
        """Returns (system prompt, messages, test EncodedImage, [(ref key, EncodedImage), ...])."""
        refs = [r for r in self.all_refs(sample.dataset) if r.sample_id != sample.sample_id]
        assert all(r.sample_id != sample.sample_id for r in refs), "sample used as its own reference"
        test = self._encode(sample.image)
        ref_items = []
        for r in refs:
            img = self._ref_image(r)
            truth = {k: v for k, v in r.truth_json().items() if k in TRUTH_KEYS}
            truth["objects"] = [rename_fields(o, self.cfg.get("ref_rename")) for o in truth.get("objects") or []]
            if self.cfg.get("only_bbox"):  # refs show boxes only, no polygons
                truth["objects"] = [{k: v for k, v in o.items() if k != "polygons"} for o in truth["objects"]]
            ref_items.append((img, scale_coords(truth, *img.scale)))
            img.truth = ref_items[-1][1]  # harness backend: detect() takes the annotation with the image

        ref_json = ""
        if ref_items:
            same = "of all the object types you have to detect" if self.combined is not None else "of the same object type"
            ref_json = (f"\nBefore the test image you get {len(ref_items)} reference example(s) {same}, each image "
                        "followed by its correct JSON answer in the schema below.\n")
        values = {
            "dataset": "mixed" if self.combined is not None else sample.dataset,
            "image": sample.image_name,
            "width": test.sent_size[0],
            "height": test.sent_size[1],
            "class_hint": '" or "'.join(self.class_names(sample.dataset)),
            "ref_json": ref_json,
        }
        prompt = self.template
        for k, v in values.items():  # plain replace: the template contains literal JSON braces
            prompt = prompt.replace("{" + k + "}", str(v))
        if self.cfg["backend"] == "harness":  # the request as the harness's detect() builds it
            messages = capture_messages(self.cfg, prompt.strip(), test, [img for img, _ in ref_items])
        else:
            messages = build_messages(ref_items, test)
        return prompt.strip(), messages, test, [(r.key, img) for r, (img, _) in zip(refs, ref_items)]


# ---- output -----------------------------------------------------------------
def write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def read_progress(out_root: Path) -> dict:
    """Last progress entry per sample key."""
    last, f = {}, out_root / "progress.jsonl"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                last[e["key"]] = e
    return last


def check_result(parsed, w, h):
    """Returns (status, n_objects, n_boxes_outside_frame)."""
    if not isinstance(parsed, dict) or not isinstance(parsed.get("objects"), list):
        return "parse_error", None, None
    outside = 0
    for obj in parsed["objects"]:
        b = obj.get("bbox") if isinstance(obj, dict) else None
        try:
            if b["x"] < 0 or b["y"] < 0 or b["x"] + b["w"] > w or b["y"] + b["h"] > h:
                outside += 1
        except (TypeError, KeyError):
            outside += 1
    return "ok", len(parsed["objects"]), outside


def sent_image_paths(cfg, sample, refs) -> list:
    """Files of the compressed images the harness backend sends, in block order: the refs once per run in
    <output>/refImages/<dataset>/<sample>/, the test image next to its result."""
    out = Path(cfg["output_root"]) / cfg["test_name"]
    return [(out / "refImages" / k / "sent.jpg").resolve() for k, _ in refs]         + [(out / sample.dataset / sample.sample_id / "sent.jpg").resolve()]


def save_sent_images(cfg, sample, test, refs):
    """Writes the JPEGs the harness backend sends, so the paths in prompt.txt exist."""
    for path, img in zip(sent_image_paths(cfg, sample, refs), [i for _, i in refs] + [test]):
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(base64.b64decode(img.block["source"]["data"]))


def prompt_text(cfg, sample, system, messages, test, refs) -> str:
    """The request as sent (images named by their dataset path), saved as prompt.txt."""
    name = sample.image_name
    if cfg["backend"] == "harness":  # like the harness: images as file paths, here the JPEGs that are sent
        return describe_request_harness(system, messages, sent_image_paths(cfg, sample, refs))
    images = [(f"refImages/{k}/{name}", img) for k, img in refs] + [(f"testImages/{sample.key}/{name}", test)]
    return describe_request(system, messages, images)


def prices_for(cfg):
    """Price entry of the model: by its exact id ("openai/gpt-4.1"), else without the provider prefix."""
    prices, model = cfg.get("prices") or {}, cfg["model"]
    return prices.get(model) or prices.get(model.split("/", 1)[-1])


def run_one(cfg, client, builder, sample):
    """Returns (meta, response text, parsed result or None, prompt text)."""
    t0 = time.time()
    meta = {"backend": cfg["backend"], "model": cfg["model"], "effort": cfg["effort"], "use_refs": cfg["use_refs"],
            "image_file": sample.image_name, "crop": sample.offsets,  # crop = OrgToCrop offsets, None for org.png
            "class_names": builder.class_names(sample.dataset), "combine_classes": builder.combined is not None}
    prompt = ""
    try:
        system, messages, test, refs = builder.build(sample)
        prompt = prompt_text(cfg, sample, system, messages, test, refs)
        if cfg["backend"] == "harness":
            save_sent_images(cfg, sample, test, refs)
        meta.update(image=test.info(), refs=[k for k, _ in refs])
        res = client.call(system, messages, ctx={"image": str(sample.image), "sample": sample.key, "dataset": sample.dataset,
                                                    "test": test, "refs": [img for _, img in refs]})
    except Exception as e:
        meta.update(status="error", error=f"{type(e).__name__}: {e}", duration_s=round(time.time() - t0, 1),
                    finished=datetime.now().isoformat(timespec="seconds"))
        return meta, "", None, prompt

    status, parsed = res.status, None
    if status == "ok":
        sx, sy = test.scale
        parsed = extract_json(res.text)
        status, n_obj, outside = check_result(parsed, *test.sent_size)
        if status == "ok":
            parsed = scale_coords(parsed, 1 / sx, 1 / sy)  # back to the original image frame
            meta.update(n_objects=n_obj, n_boxes_outside_frame=outside)
        else:
            parsed = None
    if res.tool_calls:  # tools backend: short copy in meta.json, the full log goes to tool_calls.json (see record)
        meta["tool_calls"] = [{**c, "input": c["input"][:500], "output": c["output"][:1000]} for c in res.tool_calls]
        meta["_tool_log"] = res.tool_calls
    meta.update(
        status=status,
        error=res.error,
        stop_reason=res.stop_reason,
        request_id=res.request_id,
        usage=res.usage,
        cost_usd=res.cost_usd if res.cost_usd is not None
        else cost_usd(res.usage, prices_for(cfg)),
        retries=res.retries,
        limits=res.limits,
        duration_s=round(time.time() - t0, 1),
        finished=datetime.now().isoformat(timespec="seconds"),
    )
    return meta, res.text, parsed, prompt


def record(out_root: Path, sample, meta: dict, text: str, parsed, prompt: str, lock):
    d = out_root / sample.dataset / sample.sample_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "raw_response.txt").write_text(text or "", encoding="utf-8")
    if prompt:
        (d / "prompt.txt").write_text(prompt, encoding="utf-8")
    if parsed is not None:
        write_json(d / "result.json", parsed)
    elif (d / "result.json").exists():  # stale result from an earlier run (--overwrite)
        (d / "result.json").unlink()
    log = meta.pop("_tool_log", None)
    if log:
        write_json(d / "tool_calls.json", log)
    write_json(d / "meta.json", meta)
    with lock, open(out_root / "progress.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"index": sample.index, "key": sample.key, **meta}) + "\n")


# ---- commands -----------------------------------------------------------------
def dry_run(cfg, builder, todo):
    prices = prices_for(cfg)
    for s in todo:
        system, messages, test, refs = builder.build(s)
        blocks = messages[-1]["content"]
        img_tokens = sum(estimate_image_tokens(*img.sent_size) for img in [test] + [i for _, i in refs])
        text_chars = len(system) + sum(len(b.get("text", "")) for b in blocks)
        est_in = img_tokens + text_chars // 4
        print(f"\n=== [{s.index}] {s.key}")
        print(f"test image: {test.info()}")
        for key, img in refs:
            print(f"ref: {key}  {img.info()}")
        line = f"est. input tokens ~{est_in} (images ~{img_tokens})"
        if prices:
            line += f", est. uncached input cost ${est_in * prices['input'] / 1e6:.4f} (output not included)"
        print(line)
    print("\n--- full prompt for the last sample (saved as prompt.txt in real runs) ---\n"
          + prompt_text(cfg, s, system, messages, test, refs))


def fmt_duration(s: float) -> str:
    s = int(round(s))
    d, h, m = s // 86400, s % 86400 // 3600, s % 3600 // 60
    return f"{d}d {h}h" if d else f"{h}h {m:02d}m" if h else f"{m}m {s % 60:02d}s"


def random_order(samples, cfg, evenly):
    """Samples in random order. evenly: one sample from each dataset in turn, so any first N (--max-tests) are spread
    evenly over the datasets. The order depends only on --random-seed (and the selected samples), so with the same seed
    a rerun without --overwrite continues the same selection. The seed used is stored in cfg and printed."""
    if cfg.get("random_seed") is None:
        cfg["random_seed"] = random.SystemRandom().randrange(2 ** 31)
    rng = random.Random(cfg["random_seed"])
    print(f"random selection, seed {cfg['random_seed']}" + (", spread evenly over the datasets" if evenly else ""))
    if not evenly:
        return rng.sample(samples, len(samples))
    groups = {}
    for s in samples:
        groups.setdefault(s.dataset, []).append(s)
    queues = [rng.sample(g, len(g)) for _, g in sorted(groups.items())]
    out = []
    while any(queues):
        round_ = [q.pop() for q in queues if q]
        rng.shuffle(round_)  # which dataset comes first within a round is random too
        out += round_
    return out


def cmd_run(cfg):
    samples = list_samples(cfg["dataset_root"], cfg.get("datasets"), crop=cfg["use_crop"],
                           images_root=cfg.get("images_path") if cfg["backend"] == "harness" else None)
    if cfg.get("samples_file"):  # fixed list of "<dataset>/<sampleId>" lines (# = comment), e.g. a dev set
        lines = Path(cfg["samples_file"]).read_text(encoding="utf-8").splitlines()
        wanted = {l.strip() for l in lines if l.strip() and not l.strip().startswith("#")}
        missing = wanted - {s.key for s in samples}
        if missing:
            raise SystemExit(f"{cfg['samples_file']}: {len(missing)} samples not found, e.g. {sorted(missing)[0]}")
        samples = [s for s in samples if s.key in wanted]
    todo = select_range(samples, cfg.get("start_index") or 0, cfg.get("start_at") or "")
    if cfg.get("random") or cfg.get("random_evenly_spread") or cfg.get("random_seed") is not None:
        todo = random_order(todo, cfg, evenly=bool(cfg.get("random_evenly_spread")))
    out_root = Path(cfg["output_root"]) / cfg["test_name"]
    if not cfg["overwrite"]:
        progress = read_progress(out_root)
        todo = [s for s in todo if progress.get(s.key, {}).get("status") not in DONE_STATUSES]
    if str(cfg["max_tests"]).lower() != "all":
        todo = todo[: int(cfg["max_tests"])]
    print(f"{len(samples)} samples selected, running {len(todo)} with {cfg['model']} -> {out_root}")
    if not todo:
        return
    builder = RequestBuilder(cfg, {s.dataset for s in samples})
    if builder.combined is not None:
        refs = builder.all_refs(None)
        mb = sum(builder._ref_image(r).b64_bytes for r in refs) / 1e6
        print(f"combine-classes: {len(builder.combined)} datasets, {len(refs)} refs (~{mb:.1f} MB), classes: "
              + ", ".join(builder.class_names(None)))
        if mb > 28:
            raise SystemExit("the combined refs are too large for one request (API limit 32 MB): select fewer --datasets")
    if cfg["dry_run"]:
        return dry_run(cfg, builder, todo)
    if cfg["backend"] == "tools" and not cfg.get("tools_path"):
        raise SystemExit("--backend tools needs --tools-path (a tools .json/.yaml file or a folder of them)")
    if cfg.get("effort") == "none" and cfg["backend"] != "harness":
        raise SystemExit("--effort none only works with --backend harness")
    if cfg.get("images_path") and cfg["backend"] != "harness":
        raise SystemExit("--images only works with --backend harness")
    if cfg.get("tools_path") and cfg["backend"] != "tools":
        raise SystemExit("--tools-path only works with --backend tools")
    if cfg.get("cli_tools") and cfg["backend"] != "cli":
        raise SystemExit("--cli-tools only works with --backend cli")
    if cfg["autolimit"] and cfg["backend"] != "cli":
        raise SystemExit("--autolimit needs --backend cli: the usage windows only exist on a subscription")

    args = (cfg["model"], cfg["max_tokens"], cfg["effort"], cfg["max_time_s"],
            cfg["max_retries"], cfg["backoff_base_s"], cfg["backoff_max_s"])
    if cfg["backend"] == "tools":
        client = ToolClient(*args, tools_path=cfg["tools_path"], max_rounds=cfg["max_tool_rounds"])
        print(f"tools backend: {len(client.api_tools)} tools from {cfg['tools_path']}: "
              + ", ".join(f"{t['name']}{'' if t['name'] in client.local else ' (server tool)'}" for t in client.api_tools))
    elif cfg["backend"] == "harness":
        client = HarnessClient(cfg, cfg["max_retries"], cfg["backoff_base_s"], cfg["backoff_max_s"])
    else:
        client = CliClient(*args, claude_cmd=cfg.get("claude_cmd") or "", tools=cfg.get("cli_tools") or "") if cfg["backend"] == "cli" else Client(*args)
    out_root.mkdir(parents=True, exist_ok=True)
    test_file = out_root / "test.json"
    test_info = json.loads(test_file.read_text(encoding="utf-8")) if test_file.exists() else {"runs": []}
    run_info = {"started": datetime.now().isoformat(timespec="seconds"), "model": cfg["model"],
                "config": dict(cfg), "counts": {}}
    test_info["runs"].append(run_info)
    write_json(test_file, test_info)

    lock, counts, total_cost = threading.Lock(), {}, 0.0
    state = {"n": 0, "errors": 0, "dur": 0.0}
    pool = ThreadPoolExecutor(max_workers=max(1, int(cfg["concurrency"])))
    limiter = AutoLimiter(cfg["autolimit_safety"], cfg["autolimit_recalc"],
                          float(cfg["autolimit_max_wait_h"]) * 3600) if cfg["autolimit"] else None

    def eta():
        """' | ETA 14:32 (1h 12m)' from the average request time of this run (empty when done)."""
        remaining = len(todo) - state["n"]
        if remaining <= 0 or not state["n"]:
            return ""
        per_test = state["dur"] / state["n"] / max(1, int(cfg["concurrency"]))
        secs = limiter.finish_in(remaining, per_test) if limiter else remaining * per_test
        if secs is None:
            return " | ETA: the weekly limit stops the run first"
        return f" | ETA ~{datetime.fromtimestamp(time.time() + secs):%a %H:%M} ({fmt_duration(secs)} left)"

    def run_chunk(chunk):
        """Runs the samples. Returns (stop?, samples to run again)."""
        nonlocal total_cost
        futures = {pool.submit(run_one, cfg, client, builder, s): s for s in chunk}
        again = []
        for fut in as_completed(futures):
            s = futures[fut]
            if fut.cancelled():  # not started when the usage limit was hit
                again.append(s)
                continue
            meta, text, parsed, prompt = fut.result()
            record(out_root, s, meta, text, parsed, prompt, lock)
            state["n"] += 1
            state["dur"] += meta.get("duration_s") or 0
            counts[meta["status"]] = counts.get(meta["status"], 0) + 1
            total_cost += meta.get("cost_usd") or 0
            u = meta.get("usage") or {}
            extra = f"in={u.get('input_tokens', 0)}+cache {u.get('cache_read_input_tokens', 0)}r/" \
                    f"{u.get('cache_creation_input_tokens', 0)}w out={u.get('output_tokens', 0)}" if u else meta.get("error")
            print(f"[{state['n']}/{len(todo)}] #{s.index} {s.key}: {meta['status']} ({meta['duration_s']}s) {extra}{eta()}")
            for c in meta.get("tool_calls") or []:
                print(f"      tool {c['name']} {c['input'][:90]} -> {'ERROR ' if c.get('is_error') else ''}{c['output'][:90]!r} ({c['duration_s'] if c.get('duration_s') is not None else '-'}s)")
            if limiter:
                limiter.record(meta.get("limits"))

            if meta["status"] == "limit":
                resets = getattr(client, "limit_resets_at", None)
                print(f"Subscription usage limit reached{' (resets ' + resets + ')' if resets else ''}")
                if not limiter or not limiter.hit_limit():
                    print("stopping. Rerun the same command later to resume.")
                    return True, []
                for f in futures:
                    f.cancel()
                again.append(s)  # not finished: run it again after the reset
                continue
            state["errors"] = state["errors"] + 1 if meta["status"] == "error" else 0
            if state["errors"] >= MAX_CONSECUTIVE_ERRORS:
                print(f"{MAX_CONSECUTIVE_ERRORS} errors in a row - stopping. Check the API key, model and errors above.")
                return True, []
        return False, again

    try:
        queue = list(todo)
        while queue:
            size = limiter.next_chunk(len(queue)) if limiter else len(queue)
            if size <= 0:
                break
            stop, again = run_chunk(queue[:size])
            queue = again + queue[size:]
            if limiter:
                limiter.mark()
                print(limiter.describe())
            if stop:
                break
    except KeyboardInterrupt:
        print("\nInterrupted - rerun the same command to resume.")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        run_info["ended"] = datetime.now().isoformat(timespec="seconds")
        run_info["counts"] = counts
        run_info["cost_usd"] = round(total_cost, 4)
        if limiter:
            run_info["autolimit"] = limiter.history
        write_json(test_file, test_info)
    print(f"done: {counts}, cost ${total_cost:.4f}")
    cmd_summary(cfg)


def cmd_summary(cfg):
    """Parse-success rate, token counts and cost over the latest attempt of every sample."""
    out_root = Path(cfg["output_root"]) / cfg["test_name"]
    entries = list(read_progress(out_root).values())
    if not entries:
        print(f"no progress.jsonl entries in {out_root}")
        return
    counts = {}
    for e in entries:
        counts[e["status"]] = counts.get(e["status"], 0) + 1
    finished = [e for e in entries if e["status"] in DONE_STATUSES]
    tok = {k: sum((e.get("usage") or {}).get(k, 0) for e in entries)
           for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")}
    cost = sum(e.get("cost_usd") or 0 for e in entries)
    outside = sum(e.get("n_boxes_outside_frame") or 0 for e in entries)
    n_obj = sum(e.get("n_objects") or 0 for e in entries)
    print(f"\n{out_root}\nsamples: {len(entries)}  statuses: {counts}")
    if finished:
        print(f"parse success: {counts.get('ok', 0)}/{len(finished)} finished "
              f"({100 * counts.get('ok', 0) / len(finished):.1f}%)")
    print(f"objects: {n_obj}, boxes outside frame: {outside}")
    print("tokens: " + ", ".join(f"{k}={v}" for k, v in tok.items()))
    if any(e.get("backend") == "cli" for e in entries):
        print("(cli backend: cost is the API list-price equivalent reported by claude -p, not billed)")
    calls = [c for e in entries for c in (e.get("tool_calls") or [])]
    if calls:
        per = {}
        for c in calls:
            n = per.setdefault(c["name"], [0, 0, 0.0])
            n[0] += 1; n[1] += bool(c.get("is_error")); n[2] += c.get("duration_s") or 0
        used = sum(1 for e in entries if e.get("tool_calls"))
        print(f"tool calls: {len(calls)} in {used}/{len(entries)} samples; " + ", ".join(
            f"{k} x{v[0]}" + (f" ({v[1]} errors)" if v[1] else "") + f" {v[2] / v[0]:.1f}s avg" for k, v in per.items()))
    print(f"cost: ${cost:.4f} total, ${cost / len(entries):.4f}/sample "
          f"-> ~${cost / len(entries) * 1215:.2f} for 1215 samples at this rate")


def cmd_show(cfg):
    """Build the interactive viewer (viewer.html in the test folder) and open it in the browser."""
    import webbrowser
    from show import build_viewer
    out_root = Path(cfg["output_root"]) / cfg["test_name"]
    progress = read_progress(out_root)
    if not progress:
        raise SystemExit(f"no samples in {out_root / 'progress.jsonl'}")
    start = cfg.get("sample") or ""
    if cfg.get("index") is not None:
        start = next((k for k, e in progress.items() if e["index"] == cfg["index"]), "")
    if not start:  # the most recently finished sample
        start = list(progress)[-1]
    out = build_viewer(out_root, cfg["dataset_root"], progress, start, show_truth=cfg.get("truth", True),
                       min_iou=cfg.get("min_iou") or 0.5)
    print(out)
    if cfg.get("open", True):
        webbrowser.open(out.as_uri())


def max_tests_arg(v: str):
    if v.lower() == "all":
        return "all"
    try:
        return int(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f'expected a number or "all", got {v!r}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "summary", "show"):
        p = sub.add_parser(name)
        p.add_argument("--test-name", dest="test_name")
        if name in ("show", "run"):  # viewer options; for run they apply with --show
            p.add_argument("--sample", help="sample to open first: <dataset>/<sampleId> (default: last finished)")
            p.add_argument("--index", type=int, help="sample to open first, by global index")
            p.add_argument("--no-truth", dest="truth", action="store_false", help="start with the ground truth hidden")
            p.add_argument("--no-open", dest="open", action="store_false", help="only write viewer.html")
            p.add_argument("--min-iou", dest="min_iou", type=float, help="box IoU for a match (default 0.5)")
        if name == "run":
            p.add_argument("--model", help="claude-opus-5-5 | claude-sonnet-5-5 | claude-haiku-5-5")
            p.add_argument("--backend", choices=["cli", "api", "tools", "harness"],
                           help="cli = claude -p, api = ANTHROPIC_API_KEY, tools = api + the tools in --tools-path, "
                                "harness = vlm harness via requesty.ai (REQUESTY_API_KEY)")
            p.add_argument("--images", dest="images_path", help="harness backend: folder of <dataset>/<frame>/crop.png "
                           "test images (e.g. ./images) instead of <dataset_root>/testImages")
            p.add_argument("--tools-path", dest="tools_path", help="tools backend: a tools .json/.yaml file or a folder of them")
            p.add_argument("--cli-tools", dest="cli_tools", help='cli backend: Claude Code tools the model may use, e.g. "WebSearch,WebFetch,Read" or "default" (default: none)')
            p.add_argument("--max-tool-rounds", dest="max_tool_rounds", type=int, help="tools backend: most tool rounds per sample (default 25)")
            p.add_argument("--effort", choices=["none", "low", "medium", "high", "xhigh", "max"],
                           help="thinking depth; none (harness backend only) sends no reasoning_effort")
            p.add_argument("--max-tokens", dest="max_tokens", type=int)
            p.add_argument("--start-index", dest="start_index", type=int)
            p.add_argument("--random", action="store_true", default=None,
                           help="take the samples (--max-tests of them) at random instead of in order")
            p.add_argument("--random-seed", dest="random_seed", type=int,
                           help="seed of --random, for the same selection again (default: a new one, printed and saved in test.json)")
            p.add_argument("--random-evenly-spread", dest="random_evenly_spread", action="store_true", default=None,
                           help="--random, with the same number of samples from every selected dataset (implies --random)")
            p.add_argument("--start-at", dest="start_at", help="<dataset>/<sampleId>")
            p.add_argument("--datasets", help="comma separated dataset names")
            p.add_argument("--samples-file", dest="samples_file", help="only run the samples listed in this file (one <dataset>/<sampleId> per line)")
            p.add_argument("--max-tests", dest="max_tests", type=max_tests_arg, help='number, or "all"')
            p.add_argument("--max-time", dest="max_time_s", type=float, help="seconds per request")
            p.add_argument("--concurrency", type=int)
            p.add_argument("--autolimit", action="store_true", default=None,
                           help="cli backend: measure the 5h/weekly usage per test and pause until the window resets")
            p.add_argument("--autolimit-safety", dest="autolimit_safety", type=float,
                           help="share of each window left unused (default 0.1)")
            p.add_argument("--autolimit-recalc", dest="autolimit_recalc", type=int,
                           help="re-measure usage at least every N tests (default 100)")
            p.add_argument("--autolimit-max-wait", dest="autolimit_max_wait_h", type=float,
                           help="longest pause in hours; a longer wait stops the run (default 6)")
            p.add_argument("--refs", dest="use_refs", action="store_true", default=None)
            p.add_argument("--no-refs", dest="use_refs", action="store_false")
            p.add_argument("--combine-classes", dest="combine_classes", action="store_true", default=None,
                           help="merge the class names and refs of all selected datasets and use them for every sample")
            p.add_argument("--only-bbox", dest="only_bbox", action="store_true", default=None,
                           help="leave the polygons out of the reference JSON (refs show bbox only)")
            p.add_argument("--crop", dest="use_crop", action="store_true", default=None,
                           help="send crop.png, refs and truth shifted by crop_offsets.json (default)")
            p.add_argument("--no-crop", dest="use_crop", action="store_false", help="send org.png instead")
            p.add_argument("--prompt-file", dest="prompt_file")
            p.add_argument("--overwrite", action="store_true", default=None)
            p.add_argument("--dry-run", dest="dry_run", action="store_true", default=False)
            p.add_argument("--show", action="store_true", default=False,
                           help="open the viewer for this test when the run ends")
    args = ap.parse_args()
    cfg = load_config(args)
    if args.cmd in ("summary", "show") and not args.test_name:
        ap.error(f"{args.cmd} needs --test-name")
    {"run": cmd_run, "summary": cmd_summary, "show": cmd_show}[args.cmd](cfg)
    if args.cmd == "run" and cfg.get("show") and not cfg.get("dry_run"):
        cmd_show(cfg)


if __name__ == "__main__":
    sys.exit(main())
