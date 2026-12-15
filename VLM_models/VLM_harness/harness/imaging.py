import base64
import colorsys
import hashlib
import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .parse import Detection


def load_image(path: Path) -> Image.Image:
    # Apply EXIF rotation so boxes line up with what the model actually saw.
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def downscale(img: Image.Image, max_side: int) -> Image.Image:
    scale = max_side / max(img.size)
    if scale >= 1:
        return img
    return img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)


def to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _color(label: str) -> tuple[int, int, int]:
    hue = int(hashlib.md5(label.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def draw_detections(img: Image.Image, detections: list[Detection]) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    line = max(2, round(max(out.size) / 400))
    font = ImageFont.load_default(size=max(12, round(max(out.size) / 60)))
    for det in detections:
        color = _color(det.label)
        text = det.label
        if det.letter:
            text += f" ({det.letter})"
        if det.partial:
            text += " (partial)"
        draw.rectangle(det.bbox, outline=color, width=line)
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        x, y = det.bbox[0], det.bbox[1] - (b - t) - 4
        if y < 0:
            y = det.bbox[1]
        draw.rectangle([x, y, x + (r - l) + 4, y + (b - t) + 4], fill=color)
        draw.text((x + 2, y + 2 - t), text, fill="black", font=font)
    return out
