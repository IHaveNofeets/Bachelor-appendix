"""Example tool for --backend tools: crops a region of the test image and enlarges it.
Input (JSON on stdin): {"x": 0, "y": 0, "w": 400, "h": 400}  (pixels of the image the model sees).
The image is WEBSITEAPI_IMAGE. Output: {"image_path": ..., "text": ...}."""
import json
import os
import sys
import tempfile

from PIL import Image

args = json.load(sys.stdin)
im = Image.open(os.environ["WEBSITEAPI_IMAGE"]).convert("RGB")
x, y = max(0, int(args["x"])), max(0, int(args["y"]))
x2, y2 = min(im.width, x + int(args["w"])), min(im.height, y + int(args["h"]))
if x2 <= x or y2 <= y:
    sys.exit(f"empty region: image is {im.width}x{im.height}")
part = im.crop((x, y, x2, y2))
f = min(1600 / max(part.size), 3.0)
part = part.resize((max(1, round(part.width * f)), max(1, round(part.height * f))), Image.LANCZOS)
path = os.path.join(tempfile.mkdtemp(prefix="zoom_"), "zoom.png")
part.save(path)
print(json.dumps({"image_path": path,
                  "text": f"Region x={x} y={y} w={x2 - x} h={y2 - y} enlarged {f:.1f}x. Add ({x}, {y}) to coordinates in this view."}))
