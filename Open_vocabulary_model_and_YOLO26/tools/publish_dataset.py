#!/usr/bin/env python3
"""Export the labelled dataset as crop-space WebDataset tar shards, ready to publish.

    python tools/publish_dataset.py [--src E:/Dataset] [--dst E:/publishedDataset] [--shard-size 2GB] [--dry-run]

Reads   <src>/{trainImages,testImages}/<dataset>/[crop_offsets.json]
                                                          /<image>/{crop.png, org.png, truth.json}
Writes  <dst>/data/{train,test}-NNNN.tar   per image two members sharing a key:
                                                 <dataset>/<image>.png   (crop.png; org.png when the dataset has no crop)
                                                 <dataset>/<image>.json  (truth.json in the pixels of that png)
        <dst>/manifest.jsonl, classes.json, README.md

The png files are copied byte for byte. org.png and crop_offsets.json are not published: the truths are moved
into crop pixels here, the same way the tools in dockers/ do it. The three splits are never mixed in one shard.
A re-run continues where an interrupted one stopped (finished shards are listed in manifest.jsonl).
Only the standard library is used.
"""
import argparse
import io
import json
import os
import re
import sys
import tarfile

SPLITS = {"train": "trainImages", "test": "testImages"}  # refImages (prompt references) are not published
IMAGE_FILE = "org.png"
CROP_FILE = "crop.png"
OFFSETS_FILE = "crop_offsets.json"
TRUTH_FILE = "truth.json"


# ---------- crop transform: copied from dockers/batch-yolo26/dataset.py (keep in sync) ----------
def _clip_polygon(pts, w, h):
    """The part of a polygon inside the rectangle 0..w x 0..h (Sutherland-Hodgman)."""
    for inside, cut in ((lambda p: p[0] >= 0, lambda a, b: _cut_x(a, b, 0)),
                        (lambda p: p[0] <= w, lambda a, b: _cut_x(a, b, w)),
                        (lambda p: p[1] >= 0, lambda a, b: _cut_y(a, b, 0)),
                        (lambda p: p[1] <= h, lambda a, b: _cut_y(a, b, h))):
        out = []
        for i, cur in enumerate(pts):
            prev = pts[i - 1]
            if inside(cur):
                if not inside(prev):
                    out.append(cut(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(cut(prev, cur))
        pts = out
        if not pts:
            break
    return pts


def _cut_x(a, b, x):
    t = (x - a[0]) / (b[0] - a[0])
    return [x, a[1] + t * (b[1] - a[1])]


def _cut_y(a, b, y):
    t = (y - a[1]) / (b[1] - a[1])
    return [a[0] + t * (b[0] - a[0]), y]


def crop_truth(truth, off):
    """truth.json (org.png pixels) -> the same in crop pixels, off = crop_offsets.json's OrgToCrop."""
    dx, dy = off["x1"], off["y1"]
    w, h = truth["width"] - off["x1"] - off["x2"], truth["height"] - off["y1"] - off["y2"]
    objects = []
    for o in truth.get("objects", []):
        b = o["bbox"]
        x1, y1, x2, y2 = b["x"] - dx, b["y"] - dy, b["x"] + b["w"] - dx, b["y"] + b["h"] - dy
        cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
        if cx2 <= cx1 or cy2 <= cy1:
            continue  # outside the crop
        o = dict(o, bbox={"x": cx1, "y": cy1, "w": cx2 - cx1, "h": cy2 - cy1})
        if (cy1, cy2) != (y1, y2):  # DIFFERS from the tools (any cut): only a cut at the top or bottom counts
            o["uncompleted"] = True
        polys = (_clip_polygon([[px - dx, py - dy] for px, py in p], w, h) for p in o.get("polygons") or [])
        o["polygons"] = [p for p in polys if len(p) >= 3]
        objects.append(o)
    return dict(truth, width=w, height=h, objects=objects)
# ---------- end of copied code ----------


def to_published(truth, off):
    """truth.json -> the published truth: in crop pixels, "uncompleted" renamed "partial", and every file
    with exactly the same fields and types (Hugging Face turns the json files into one Arrow table, which
    cannot merge int with float, or objects that have different fields)."""
    new = truth if off is None else crop_truth(truth, off)
    objects = []
    for o in new.get("objects", []):
        b = o["bbox"]
        objects.append({
            "id": int(o["id"]),
            "class": int(o["class"]),
            "class_name": o["class_name"],
            "bbox": {k: float(b[k]) for k in ("x", "y", "w", "h")},
            "polygons": [[[float(px), float(py)] for px, py in p] for p in o.get("polygons") or []],
            "partial": bool(o.get("uncompleted", False)),
            "covered": bool(o.get("covered", False)),
            "letter": o.get("letter") or "",
        })
    return {
        "image": new["image"],
        "width": int(new["width"]),
        "height": int(new["height"]),
        "draft": {"model": (new.get("draft") or {}).get("model") or ""},
        "objects": objects,
    }


def read_offsets(dataset_dir):
    """OrgToCrop of a dataset folder as {x1, x2, y1, y2}, or None when it has no crop_offsets.json."""
    path = os.path.join(dataset_dir, OFFSETS_FILE)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        o2c = json.load(f)["OrgToCrop"]
    return {k: int(o2c.get(k, 0)) for k in ("x1", "x2", "y1", "y2")}


def parse_size(text):
    m = re.fullmatch(r"\s*([\d.]+)\s*([kmgt]?)b?\s*", text.lower())
    if not m:
        raise argparse.ArgumentTypeError(f"bad size: {text!r} (e.g. 2GB, 500MB)")
    return int(float(m.group(1)) * 1024 ** ("kmgt".index(m.group(2)) + 1 if m.group(2) else 0))


def key_part(name):
    """WebDataset splits a member name at the first dot, so dots in a name become underscores."""
    return name.replace(".", "_")


def list_images(src):
    """Yield (split, dataset, image, img_dir, offsets) in a sorted, deterministic order; count skipped folders."""
    skipped = []
    for split, folder in SPLITS.items():
        sdir = os.path.join(src, folder)
        if not os.path.isdir(sdir):
            continue
        for dataset in sorted(os.listdir(sdir)):
            ddir = os.path.join(sdir, dataset)
            if not os.path.isdir(ddir):
                continue
            off = read_offsets(ddir)
            image_file = IMAGE_FILE if off is None else CROP_FILE
            for image in sorted(os.listdir(ddir)):
                idir = os.path.join(ddir, image)
                if not os.path.isdir(idir):
                    continue
                if os.path.isfile(os.path.join(idir, image_file)) and os.path.isfile(os.path.join(idir, TRUTH_FILE)):
                    yield split, dataset, image, idir, off, image_file
                else:
                    skipped.append(idir)
    list_images.skipped = skipped


class Writer:
    """Appends images to <dst>/data/<split>-NNNN.tar and closes a shard once it passes the target size."""

    def __init__(self, data_dir, manifest, shard_size, first_index):
        self.data_dir, self.manifest, self.shard_size = data_dir, manifest, shard_size
        self.next_index = dict(first_index)  # split -> number of the next shard
        self.split = self.tar = self.tmp = self.name = None
        self.size = 0
        self.rows = []
        self.shards = 0

    def _open(self, split):
        self.split = split
        idx = self.next_index.get(split, 0)
        self.next_index[split] = idx + 1
        self.name = f"{split}-{idx:04d}.tar"
        self.tmp = os.path.join(self.data_dir, self.name + ".tmp")
        self.tar = tarfile.open(self.tmp, "w", format=tarfile.GNU_FORMAT)
        self.size = 0
        self.rows = []

    def close(self):
        if self.tar is None:
            return
        self.tar.close()
        os.replace(self.tmp, os.path.join(self.data_dir, self.name))  # complete shards only, never half-written ones
        for row in self.rows:  # the manifest is written after the shard, so it lists finished shards only
            self.manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.manifest.flush()
        self.shards += 1
        print(f"  {self.name}: {len(self.rows)} images, {self.size / 1024 ** 3:.2f} GB", flush=True)
        self.tar = None

    def add(self, split, key, png_path, truth_bytes, row):
        if self.tar is not None and (split != self.split or self.size >= self.shard_size):
            self.close()
        if self.tar is None:
            self._open(split)
        info = self.tar.gettarinfo(png_path, key + ".png")
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        with open(png_path, "rb") as f:
            self.tar.addfile(info, f)
        info = tarfile.TarInfo(key + ".json")
        info.size, info.mtime = len(truth_bytes), os.path.getmtime(png_path)
        self.tar.addfile(info, io.BytesIO(truth_bytes))
        self.size += os.path.getsize(png_path) + len(truth_bytes)
        self.rows.append(dict(row, shard=self.name))


README = """---
license: cc-by-4.0
task_categories:
- object-detection
configs:
- config_name: default
  data_files:
  - split: train
    path: "data/train-*.tar"
  - split: test
    path: "data/test-*.tar"
dataset_info:
  features:
  - name: __key__
    dtype: string
  - name: __url__
    dtype: string
  - name: png
    dtype: image
  - name: json
    struct:
    - name: image
      dtype: string
    - name: width
      dtype: int64
    - name: height
      dtype: int64
    - name: draft
      struct:
      - name: model
        dtype: string
    - name: objects
      list:
      - name: id
        dtype: int64
      - name: class
        dtype: int64
      - name: class_name
        dtype: string
      - name: bbox
        struct:
        - name: x
          dtype: float64
        - name: y
          dtype: float64
        - name: w
          dtype: float64
        - name: h
          dtype: float64
      - name: polygons
        list:
          list:
            list: float64
      - name: partial
        dtype: bool
      - name: covered
        dtype: bool
      - name: letter
        dtype: string
tags:
- webdataset
- image
size_categories:
- 1K<n<10K
---

# Dataset

Object-detection images with per-object boxes and polygons, published as WebDataset tar shards.

## Layout

- `data/{train,test}-NNNN.tar`: each image is two members with the same key,
  `<dataset>/<image>.png` and `<dataset>/<image>.json` (dots in names are written as `_`).
- `manifest.jsonl`: one row per image: `split, dataset, image, key, shard, width, height, n_objects`
  (`dataset` and `image` are the original folder names).
- `classes.json`: `{class_id: {"name": ..., "excluded": bool}}`. Class ids are shared across datasets.
  The class "Other" is never used for building or scoring (`excluded`).

Splits: `train` (for building models) and `test` (held out, never use it for building).

## Truth files

`{image, width, height, draft: {model}, objects: [{id, class, class_name, bbox: {x, y, w, h},
polygons: [[[x, y], ...]], partial, covered, letter}]}`

Every file has exactly these fields. Coordinates are floats, `partial` and `covered` are booleans (false when
not set), `letter` is an empty string when the object has no letter, and `draft.model` is the model that
drafted the annotation (empty when none did).

All coordinates are in the pixels of the `.png` next to it. Images that were cropped from a larger camera image
had their truths shifted and clipped to the crop. An object the crop cuts at the top or bottom is flagged
`partial` (cut off by the image edge), and an object fully outside the crop was dropped. Boxes cut at the left or
right are clipped but not flagged.

Objects flagged **partial** (cut off by the image edge) or **covered** (partly hidden) should be left out
when building a model (the original tools grey them out in training images). They are part of the ground
truth when testing, and the original results report their recall separately.

## Authors

The images were created by Tobias Nicolaj Fristeen Janum and Claus Amtrup Winther.

## License

[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
You may share and adapt the dataset for any purpose, including commercially, as long as you credit the authors
above, link to the license and say if you made changes.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default="E:/Dataset", help="dataset root (default %(default)s)")
    ap.add_argument("--dst", default="E:/publishedDataset", help="output folder (default %(default)s)")
    ap.add_argument("--shard-size", type=parse_size, default=parse_size("2GB"), help="target shard size (default 2GB)")
    ap.add_argument("--dry-run", action="store_true", help="count images and shards, write nothing")
    args = ap.parse_args()

    src, dst = os.path.abspath(args.src), os.path.abspath(args.dst)
    if not os.path.isdir(src):
        sys.exit(f"source not found: {src}")
    if os.path.normcase(dst) == os.path.normcase(src) or os.path.normcase(dst).startswith(os.path.normcase(src) + os.sep):
        sys.exit("--dst must not be inside --src")

    data_dir = os.path.join(dst, "data")
    manifest_path = os.path.join(dst, "manifest.jsonl")
    classes_path = os.path.join(dst, "classes.json")

    done, first_index, classes = set(), {}, {}
    if not args.dry_run:
        os.makedirs(data_dir, exist_ok=True)
        for f in os.listdir(data_dir):  # leftovers of an interrupted run
            if f.endswith(".tmp"):
                os.remove(os.path.join(data_dir, f))
        if os.path.isfile(manifest_path):
            with open(manifest_path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    done.add((r["split"], r["dataset"], r["image"]))
                    m = re.fullmatch(r"(\w+)-(\d+)\.tar", r["shard"])
                    first_index[m.group(1)] = max(first_index.get(m.group(1), 0), int(m.group(2)) + 1)
        if os.path.isfile(classes_path):
            with open(classes_path, encoding="utf-8") as f:
                classes = {int(k): v["name"] for k, v in json.load(f).items()}
        if done:
            print(f"resuming: {len(done)} images already in finished shards")

    stats = {"images": 0, "skipped_done": 0, "objects": 0, "dropped": 0, "newly_partial": 0, "no_objects": 0}
    split_bytes = {s: 0 for s in SPLITS}
    split_count = {s: 0 for s in SPLITS}
    keys = set()
    manifest = None if args.dry_run else open(manifest_path, "a", encoding="utf-8")
    writer = None if args.dry_run else Writer(data_dir, manifest, args.shard_size, first_index)
    last = None
    try:
        for split, dataset, image, idir, off, image_file in list_images(src):
            if (split, dataset) != last:
                print(f"{split}/{dataset}", flush=True)
                last = (split, dataset)
            key = f"{key_part(dataset)}/{key_part(image)}"
            if (split, key) in keys:
                sys.exit(f"two images map to the same key {key!r} in {split}; rename one of them")
            keys.add((split, key))
            png_path = os.path.join(idir, image_file)

            if (split, dataset, image) in done:
                stats["skipped_done"] += 1
                continue
            with open(os.path.join(idir, TRUTH_FILE), encoding="utf-8") as f:
                truth = json.load(f)
            for o in truth.get("objects", []):
                if o.get("class") is not None:
                    classes[int(o["class"])] = o.get("class_name", classes.get(int(o["class"]), ""))
            new = to_published(truth, off)
            n_old, n_new = len(truth.get("objects", [])), len(new.get("objects", []))
            stats["objects"] += n_new
            stats["dropped"] += n_old - n_new
            if off is not None:  # objects the crop newly cut at the top or bottom
                was = {o.get("id") for o in truth["objects"] if o.get("uncompleted")}
                stats["newly_partial"] += sum(1 for o in new["objects"] if o.get("partial") and o.get("id") not in was)
            if n_new == 0:
                stats["no_objects"] += 1
            stats["images"] += 1
            split_count[split] += 1
            split_bytes[split] += os.path.getsize(png_path)

            if writer is not None:
                truth_bytes = json.dumps(new, ensure_ascii=False).encode("utf-8")
                writer.add(split, key, png_path, truth_bytes,
                           {"split": split, "dataset": dataset, "image": image, "key": key,
                            "width": new.get("width"), "height": new.get("height"), "n_objects": n_new})
        if writer is not None:
            writer.close()
    finally:
        if manifest is not None:
            manifest.close()
        if writer is not None and writer.tar is not None:
            writer.tar.close()  # interrupted: the .tmp shard is removed on the next run

    skipped = getattr(list_images, "skipped", [])
    if args.dry_run:
        for s in SPLITS:
            shards = max(1, -(-split_bytes[s] // args.shard_size)) if split_count[s] else 0
            print(f"{s}: {split_count[s]} images, {split_bytes[s] / 1024 ** 3:.1f} GB of png, about {shards} shards")
    else:
        with open(classes_path, "w", encoding="utf-8") as f:
            json.dump({str(i): {"name": n, "excluded": n.strip().lower() == "other"} for i, n in sorted(classes.items())},
                      f, indent=2, ensure_ascii=False)
        readme = os.path.join(dst, "README.md")
        if not os.path.exists(readme):
            with open(readme, "w", encoding="utf-8") as f:
                f.write(README)

    line = f"\n{'would write' if args.dry_run else 'wrote'} {stats['images']} images"
    if writer is not None:
        line += f" in {writer.shards} shards"
    if stats["skipped_done"]:
        line += f", {stats['skipped_done']} already done"
    print(line)
    print(f"objects kept: {stats['objects']}, dropped by the crop: {stats['dropped']}, "
          f"newly flagged partial: {stats['newly_partial']}, images without objects: {stats['no_objects']}")
    if skipped:
        print(f"skipped {len(skipped)} folders without image + truth.json, e.g. {skipped[0]}")


if __name__ == "__main__":
    main()
