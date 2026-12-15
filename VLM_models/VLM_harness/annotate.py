"""Annotate an image from a saved raw model response, e.g. output pasted from Copilot Chat."""
import argparse
from pathlib import Path

from harness.imaging import draw_detections, load_image
from harness.parse import BBOX_ORDERS, COORD_FORMATS, parse_detections


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", type=Path)
    ap.add_argument("response", type=Path, help="text file containing the model's raw response")
    ap.add_argument("--coord-format", default="norm1000", choices=COORD_FORMATS)
    ap.add_argument("--bbox-order", default="xyxy", choices=BBOX_ORDERS)
    ap.add_argument("-o", "--output", type=Path)
    args = ap.parse_args()

    img = load_image(args.image)
    dets, problems = parse_detections(args.response.read_text(), args.coord_format, img.size,
                                      bbox_order=args.bbox_order)
    for p in problems:
        print("warning:", p)

    out = args.output or args.response.with_name(f"{args.image.stem}_annotated.jpg")
    draw_detections(img, dets).save(out, quality=90)
    print(f"{len(dets)} objects -> {out}")


if __name__ == "__main__":
    main()
