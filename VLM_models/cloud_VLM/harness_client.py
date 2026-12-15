"""`harness` backend: the vlm harness (E:/vlm_harness/vlm) talking to requesty.ai.

The request is made by the harness itself: images are loaded, downscaled and JPEG-encoded with harness.imaging,
and the message layout, the temperature, max_tokens, json_mode, seed and extra_body handling, the usage stats
and the user prompt ("Detect every object in this image.") come from harness.client.ModelClient.detect and the
harness's run.py. Only the endpoint differs: requesty.ai instead of a local server. None of the local models
of the harness's models.yaml are used.

Kept from this project: the system prompt, the reference examples and the JSON parsing.

Needs REQUESTY_API_KEY. Model ids are Requesty ids, "provider/model"; a bare name such as claude-opus-5-5
gets the "anthropic/" prefix.
"""
import importlib.util
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import openai

from api_client import CallResult, EncodedImage

DEFAULT_HARNESS_PATH = "E:/vlm_harness/vlm"
DEFAULT_BASE_URL = "https://router.requesty.ai/v1"
EFFORTS = {"low", "medium", "high"}  # chat/completions reasoning_effort values; xhigh/max are sent as high


def import_harness(harness_path: str = ""):
    """Puts the vlm harness on sys.path and returns its imaging module."""
    path = str(Path(harness_path or DEFAULT_HARNESS_PATH))
    if not Path(path, "harness", "client.py").exists():
        raise SystemExit(f"vlm harness not found at {path} (set harness_path in config.yaml)")
    if path not in sys.path:
        sys.path.insert(0, path)
    from harness import imaging
    return imaging


def harness_user_prompt(harness_path: str = "") -> str:
    """USER_PROMPT of the harness's run.py (loaded by path: this project has its own run.py)."""
    import_harness(harness_path)
    spec = importlib.util.spec_from_file_location("vlm_harness_run", Path(harness_path or DEFAULT_HARNESS_PATH) / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.USER_PROMPT


def encode_image_harness(path, max_side: int, harness_path: str = "") -> EncodedImage:
    """Image handling of the harness: EXIF-rotate, convert to RGB, downscale so the long edge is at most
    max_side (never upscaled), JPEG quality 95. orig_size is the size after EXIF rotation. The sent PIL image
    is kept as .pil, and ref images get their annotation as .truth, because detect() takes both."""
    imaging = import_harness(harness_path)
    img = imaging.load_image(Path(path))
    sent = imaging.downscale(img, max_side)
    b64 = imaging.to_data_url(sent).split(",", 1)[1]
    block = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}
    enc = EncodedImage(block, img.size, sent.size, "harness_jpeg", len(b64))
    enc.pil, enc.truth = sent, None
    return enc


def requesty_model(model: str) -> str:
    return model if "/" in model else f"anthropic/{model}"


def model_cfg(cfg: dict, effort: str) -> dict:
    """The per-model config dict that harness ModelClient expects (keys as in the harness's models.yaml)."""
    extra = dict(cfg.get("extra_body") or {})
    if effort and effort != "none":  # "none": send no reasoning_effort at all
        extra.setdefault("reasoning_effort", effort if effort in EFFORTS else "high")
    out = {"base_url": cfg.get("requesty_base_url") or DEFAULT_BASE_URL, "api_key_env": "REQUESTY_API_KEY",
           "model": requesty_model(cfg["model"]), "temperature": cfg.get("temperature", 0),
           "max_tokens": cfg["max_tokens"], "extra_body": extra or None}
    for k in ("json_mode", "seed"):
        if cfg.get(k) is not None:
            out[k] = cfg[k]
    return out


def capture_messages(cfg: dict, system: str, test: EncodedImage, refs: list) -> list:
    """The chat messages that ModelClient.detect sends, captured by running it against a stub instead of the
    network (so prompt.txt and --dry-run show exactly what detect builds)."""
    import_harness(cfg.get("harness_path") or "")
    from harness.client import ModelClient
    seen = {}

    def create(**kw):
        seen.update(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=""))], usage=None, model_extra=None)

    stub = ModelClient.__new__(ModelClient)
    stub.cfg = model_cfg(cfg, cfg.get("effort"))
    stub.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    stub.detect(system, harness_user_prompt(cfg.get("harness_path") or ""), test.pil,
                [r.pil for r in refs], [r.truth for r in refs])
    return seen["messages"]


def describe_request_harness(system: str, messages: list, paths: list) -> str:
    """Readable copy of the request like the harness's meta.json: system prompt, then every block in order,
    each image as the path of its file. messages: chat messages from detect; paths: image files in block order."""
    out, files = ["=== SYSTEM ===", system, ""], iter(paths)
    for m in messages:
        if m["role"] == "system":
            continue
        out.append(f"=== {m['role'].upper()} ===")
        for b in m["content"]:
            out.append(f"[image: {next(files, '?')}]" if b["type"] == "image_url" else b["text"])
        out.append("")
    return "\n".join(out)


class HarnessClient:
    def __init__(self, cfg: dict, max_retries=6, backoff_base_s=5.0, backoff_max_s=120.0):
        import_harness(cfg.get("harness_path") or "")
        from harness.client import ModelClient
        self.cfg = cfg
        self.max_tokens = cfg["max_tokens"]
        self.user_prompt = harness_user_prompt(cfg.get("harness_path") or "")
        self.max_retries, self.backoff_base_s, self.backoff_max_s = max_retries, backoff_base_s, backoff_max_s
        # ModelClient reads the key from the env var and raises a clear error if it is missing.
        self.harness = ModelClient(model_cfg(cfg, cfg.get("effort")))
        # Retries are done here so each one is logged in meta.json, as in the api backend.
        self.harness.client = self.harness.client.with_options(
            max_retries=0, timeout=openai.Timeout(cfg["max_time_s"], connect=30.0))

    def call(self, system: str, messages: list, ctx=None) -> CallResult:
        """messages is not used: detect() builds the request itself from ctx["test"] and ctx["refs"]."""
        retries = []
        for attempt in range(self.max_retries + 1):
            try:
                text, _latency, stats = self.harness.detect(
                    system, self.user_prompt, ctx["test"].pil,
                    [r.pil for r in ctx["refs"]], [r.truth for r in ctx["refs"]])
                usage = {"input_tokens": stats.get("input_tokens", 0), "output_tokens": stats.get("output_tokens", 0),
                         "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
                # detect() does not return finish_reason: an answer that used all of max_tokens counts as truncated.
                truncated = usage["output_tokens"] >= self.max_tokens
                return CallResult("truncated" if truncated else "ok", text=text, usage=usage, retries=retries)
            except openai.APIStatusError as e:
                if e.status_code != 429 and e.status_code < 500:
                    return CallResult("error", error=f"{e.status_code}: {e.message}",
                                      request_id=e.request_id, retries=retries)
                err, retry_after = f"{e.status_code}: {e.message}", e.response.headers.get("retry-after")
            except openai.APIConnectionError as e:  # includes APITimeoutError
                err, retry_after = f"{type(e).__name__}: {e}", None
            if attempt == self.max_retries:
                return CallResult("error", error=f"retries exhausted: {err}", retries=retries)
            delay = min(self.backoff_base_s * 2 ** attempt + random.uniform(0, 1), self.backoff_max_s)
            if retry_after:
                try:
                    delay = max(delay, float(retry_after))
                except ValueError:
                    pass
            retries.append({"attempt": attempt + 1, "error": err[:300], "wait_s": round(delay, 1)})
            time.sleep(delay)
