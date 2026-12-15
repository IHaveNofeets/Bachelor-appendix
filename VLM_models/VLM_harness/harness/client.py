import json
import os
import time

from openai import OpenAI
from PIL import Image

from .imaging import to_data_url


class ModelClient:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        key_env = cfg.get("api_key_env")
        if key_env and not os.environ.get(key_env):
            raise SystemExit(f"environment variable {key_env} is not set")
        api_key = os.environ[key_env] if key_env else "not-needed"
        self.client = OpenAI(base_url=cfg["base_url"], api_key=api_key)

    def detect(self, system_prompt: str, user_prompt: str, image: Image.Image,
               reference_images: list[Image.Image] | None = None,
               reference_truths: list[dict | None] | None = None) -> tuple[str, float, dict]:
        """Returns (raw response text, latency in seconds, usage stats)."""
        if reference_truths is not None and len(reference_truths) != len(reference_images or []):
            raise ValueError("reference images and annotations must have matching lengths")
        content = []
        if reference_images:
            content.append({"type": "text", "text": (
                "The following reference images show example objects to help identify their classes. "
                "Do not report detections from the reference images."
            )})
            for index, reference in enumerate(reference_images, start=1):
                content.extend([
                    {"type": "text", "text": f"Reference image {index}:"},
                    {"type": "image_url", "image_url": {"url": to_data_url(reference)}},
                ])
                truth = reference_truths[index - 1] if reference_truths is not None else None
                if truth is not None:
                    content.append({"type": "text", "text": (
                        f"Annotation for reference image {index} (bbox x, y, w, h and polygons "
                        "are in pixels relative to the reference image dimensions in this JSON; "
                        "the displayed image may be resized): " + json.dumps(truth, ensure_ascii=False)
                    )})
            content.append({"type": "text", "text": (
                "Target image: report detections only for this image. "
                "All coordinates and image borders refer to this target image."
            )})
        content.extend([
            {"type": "image_url", "image_url": {"url": to_data_url(image)}},
            {"type": "text", "text": user_prompt},
        ])
        kwargs = {}
        if self.cfg.get("json_mode"):
            kwargs["response_format"] = {"type": "json_object"}
        if "seed" in self.cfg:
            kwargs["seed"] = self.cfg["seed"]

        start = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.cfg["model"],
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": content,
                },
            ],
            temperature=self.cfg["temperature"],
            max_tokens=self.cfg["max_tokens"],
            extra_body=self.cfg.get("extra_body"),
            **kwargs,
        )
        latency = time.perf_counter() - start
        return resp.choices[0].message.content or "", latency, extract_usage(resp)


def extract_usage(resp) -> dict:
    """Token counts from the standard `usage` field, plus llama.cpp's non-standard `timings` if present."""
    stats = {}
    if resp.usage:
        stats.update(
            input_tokens=resp.usage.prompt_tokens,
            output_tokens=resp.usage.completion_tokens,
            total_tokens=resp.usage.total_tokens,
        )
    timings = (resp.model_extra or {}).get("timings")
    if timings:
        stats.update(
            prompt_ms=round(timings.get("prompt_ms", 0), 1),
            prompt_tokens_per_s=round(timings.get("prompt_per_second", 0), 2),
            gen_ms=round(timings.get("predicted_ms", 0), 1),
            gen_tokens_per_s=round(timings.get("predicted_per_second", 0), 2),
            cached_tokens=timings.get("cache_n"),
        )
    return stats
