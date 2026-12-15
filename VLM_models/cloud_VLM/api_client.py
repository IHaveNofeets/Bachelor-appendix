"""Anthropic Messages API wrapper: image encoding, content blocks, streaming call with retries."""
import base64
import io
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import anthropic
from PIL import Image

MAX_IMAGE_B64 = 5_000_000  # API limit per image is 5 MB (base64 payload); kept slightly conservative
MEDIA_TYPES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp", "GIF": "image/gif"}


# ---- images -------------------------------------------------------------------
@dataclass
class EncodedImage:
    block: dict           # {"type": "image", "source": {...}}
    orig_size: tuple      # (w, h) of the file on disk
    sent_size: tuple      # (w, h) the model sees
    encoding: str         # original | webp_lossless | jpeg
    b64_bytes: int

    @property
    def scale(self):
        """(sx, sy) = sent / original. (1.0, 1.0) means coordinates need no mapping."""
        return self.sent_size[0] / self.orig_size[0], self.sent_size[1] / self.orig_size[1]

    def info(self) -> dict:
        return {"orig_size": list(self.orig_size), "sent_size": list(self.sent_size),
                "scale": [round(s, 6) for s in self.scale], "encoding": self.encoding,
                "b64_bytes": self.b64_bytes}


def _b64_len(n: int) -> int:
    return (n + 2) // 3 * 4


def encode_image(path: Path, max_long_edge=2576, max_pixels=3_750_000, jpeg_quality=95) -> EncodedImage:
    """Send the file as-is if it fits; else re-encode at full size (lossless WebP, then JPEG);
    downscale only if the pixel limits or the 5 MB limit still can't be met."""
    raw = Path(path).read_bytes()
    im = Image.open(io.BytesIO(raw))
    im.load()
    w, h = im.size
    scale = min(1.0, max_long_edge / max(w, h), (max_pixels / (w * h)) ** 0.5)

    def done(data: bytes, media: str, size, encoding):
        b64 = base64.standard_b64encode(data).decode("ascii")
        block = {"type": "image", "source": {"type": "base64", "media_type": media, "data": b64}}
        return EncodedImage(block, (w, h), size, encoding, len(b64))

    raw_fits = scale == 1.0 and im.format in MEDIA_TYPES and _b64_len(len(raw)) <= MAX_IMAGE_B64
    if raw_fits and im.format != "PNG":
        return done(raw, MEDIA_TYPES[im.format], (w, h), "original")

    rgb = im.convert("RGB")
    while True:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        img = rgb if size == (w, h) else rgb.resize(size, Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, "WEBP", lossless=True, method=4)
        # Same pixels as the PNG but ~2.5x smaller, which keeps multi-ref requests far below 32 MB.
        if raw_fits and len(raw) <= buf.tell():
            return done(raw, "image/png", (w, h), "original")
        if _b64_len(buf.tell()) <= MAX_IMAGE_B64:
            return done(buf.getvalue(), "image/webp", size, "webp_lossless")
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=jpeg_quality)
        if _b64_len(buf.tell()) <= MAX_IMAGE_B64:
            return done(buf.getvalue(), "image/jpeg", size, "jpeg")
        scale *= 0.9


def scale_coords(data: dict, sx: float, sy: float) -> dict:
    """Copy of a truth/result dict with width/height, bboxes and polygons multiplied by (sx, sy)."""
    if (sx, sy) == (1.0, 1.0):
        return data
    out = json.loads(json.dumps(data))
    for k, f in (("width", sx), ("height", sy)):
        if isinstance(out.get(k), (int, float)):
            out[k] = round(out[k] * f)
    for obj in out.get("objects") or []:
        b = obj.get("bbox")
        if isinstance(b, dict):
            for k, f in (("x", sx), ("w", sx), ("y", sy), ("h", sy)):
                if isinstance(b.get(k), (int, float)):
                    b[k] = round(b[k] * f)
        for poly in obj.get("polygons") or []:
            for pt in poly:
                if isinstance(pt, list) and len(pt) >= 2:
                    pt[0], pt[1] = round(pt[0] * sx), round(pt[1] * sy)
    return out


def estimate_image_tokens(w: int, h: int) -> int:
    """Rough image token count (pixels / 750). Use the pilot's real usage for cost planning."""
    return -(-w * h // 750)


# ---- request --------------------------------------------------------------------
def build_messages(refs: List[tuple], test_image: EncodedImage) -> list:
    """refs: [(EncodedImage, truth dict in the sent frame), ...]. The reference blocks are the
    same for every sample of a dataset, so the last one carries a cache breakpoint."""
    content = []
    for i, (img, truth) in enumerate(refs, 1):
        content += [
            {"type": "text", "text": f"Reference example {i}:"},
            img.block,
            {"type": "text", "text": f"Correct JSON for reference example {i}:\n"
                                     + json.dumps(truth, separators=(",", ":"))},
        ]
    if content:
        content[-1] = {**content[-1], "cache_control": {"type": "ephemeral"}}
    content += [{"type": "text", "text": "Test image:"}, test_image.block]
    return [{"role": "user", "content": content}]


def describe_request(system: str, messages: list, images: List[tuple]) -> str:
    """Readable copy of a request: the system prompt and every content block in order, with text
    exactly as sent and images as one line each. images: [(name, EncodedImage), ...] in block order."""
    out, imgs = ["=== SYSTEM ===", system, ""], iter(images)
    for m in messages:
        out.append(f"=== {m['role'].upper()} ===")
        for b in m["content"]:
            if b["type"] == "image":
                name, img = next(imgs, ("?", None))
                out.append(f"[image: {name}" + (f" | sent {img.sent_size[0]}x{img.sent_size[1]}, scale "
                           f"{img.scale[0]:.3f}, {img.encoding}, {img.b64_bytes} base64 bytes" if img else "") + "]")
            else:
                out.append(b.get("text", ""))
            if "cache_control" in b:
                out.append("[cache breakpoint]")
        out.append("")
    return "\n".join(out)


@dataclass
class CallResult:
    status: str                    # ok | timeout | refusal | truncated | error | limit (cli only)
    text: str = ""
    usage: dict = field(default_factory=dict)
    stop_reason: Optional[str] = None
    request_id: Optional[str] = None
    error: Optional[str] = None
    retries: list = field(default_factory=list)
    cost_usd: Optional[float] = None   # set by backends that report cost themselves
    tool_calls: list = field(default_factory=list)  # tools backend: one entry per tool call
    limits: Optional[dict] = None      # cli only: {"five_hour"|"seven_day": {utilization, resetsAt, status}}


class Client:
    def __init__(self, model, max_tokens, effort, max_time_s, max_retries=6,
                 backoff_base_s=5.0, backoff_max_s=120.0):
        self.model, self.max_tokens, self.effort = model, max_tokens, effort
        self.max_time_s = max_time_s
        self.max_retries, self.backoff_base_s, self.backoff_max_s = max_retries, backoff_base_s, backoff_max_s
        # Retries are done here (not by the SDK) so each one can be logged in meta.json.
        self.client = anthropic.Anthropic(max_retries=0, timeout=anthropic.Timeout(max_time_s, connect=30.0))

    def call(self, system: str, messages: list, ctx=None) -> CallResult:
        retries = []
        for attempt in range(self.max_retries + 1):
            try:
                res = self._stream(system, messages)
                res.retries = retries
                return res
            except anthropic.APIStatusError as e:
                if e.status_code != 429 and e.status_code < 500:
                    return CallResult("error", error=f"{e.status_code}: {e.message}",
                                      request_id=e.request_id, retries=retries)
                err, retry_after = f"{e.status_code}: {e.message}", e.response.headers.get("retry-after")
            except anthropic.APIConnectionError as e:  # includes APITimeoutError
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

    def _stream(self, system: str, messages: list) -> CallResult:
        t0, text = time.time(), []
        with self.client.messages.stream(
            model=self.model,
            max_tokens=self.max_tokens,
            output_config={"effort": self.effort},
            system=[{"type": "text", "text": system}],
            messages=messages,
        ) as stream:
            for event in stream:
                if event.type == "text":
                    text.append(event.text)
                if time.time() - t0 > self.max_time_s:
                    return CallResult("timeout", text="".join(text), request_id=stream.request_id,
                                      error=f"no complete answer after {self.max_time_s}s")
            msg = stream.get_final_message()
            request_id = stream.request_id

        u = msg.usage
        usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                 "cache_creation_input_tokens": u.cache_creation_input_tokens or 0,
                 "cache_read_input_tokens": u.cache_read_input_tokens or 0}
        status = {"refusal": "refusal", "max_tokens": "truncated"}.get(msg.stop_reason, "ok")
        answer = "".join(b.text for b in msg.content if b.type == "text")
        return CallResult(status, text=answer, usage=usage, stop_reason=msg.stop_reason,
                          request_id=request_id)


def cost_usd(usage: dict, prices: Optional[dict]) -> Optional[float]:
    if not prices or not usage:
        return None
    m = 1e-6
    return round(usage.get("input_tokens", 0) * prices["input"] * m
                 + usage.get("output_tokens", 0) * prices["output"] * m
                 + usage.get("cache_creation_input_tokens", 0) * prices.get("cache_write", prices["input"]) * m
                 + usage.get("cache_read_input_tokens", 0) * prices.get("cache_read", prices["input"]) * m, 6)
