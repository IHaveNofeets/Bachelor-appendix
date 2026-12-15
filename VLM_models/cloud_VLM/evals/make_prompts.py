"""Generates prompt variants of default.txt (bbox + polygons + letter) and default-bbox.txt (bbox only)
from independent components, so every hypothesis is tested alone (relative to v0) and then combined.

    python evals/make_prompts.py     # writes prompts/default-vN.txt and prompts/default-bbox-vN.txt

v0 = the original files, reproduced exactly by this generator (checked in run). A variant only changes the
components it names; every other sentence stays as in the original."""
import sys
from pathlib import Path

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"

SCHEMA_HEAD = '''{
  "image": "{image}",
  "width": {width},
  "height": {height},
  "objects": [
    {
      "id": 1,
      "class": 0,
      "class_name": "<one of the class names above>",
      "partial": false,
      "letter": "",
      "bbox": {"x": 0, "y": 0, "w": 0, "h": 0}%s
    }
  ]
}'''
SCHEMA = {"default": SCHEMA_HEAD % ',\n      "polygons": [[[x1, y1], [x2, y2], [x3, y3]]]', "default-bbox": SCHEMA_HEAD % ""}

# ---- the closing paragraph of the originals, sentence by sentence ----------------------------------------
S_COORD = "Coordinates are integer pixels in the test image ({width}x{height}, origin top-left)."
S_PARTIAL = '"partial" is true if the object is cut off by the image top and buttom border.'
S_EMPTY = 'If there are no objects, return an empty "objects" list.'
S_ROT = "Objects can be rotated in all directions."
S_LETTER = '"letter" is used if the object has a letter on it, leave "letter" black if the object does not have any letters on it.'

INTRO = ('You are an object segmentation model. Detect every "{class_hint}" object as "{class_hint}" and all other '
         'objects as "other" in the image labelled "Test image:" ({width}x{height} px, dataset {dataset}).')

# ---- components (replacements / additions) -------------------------------------------------------------
CTX_INTRO = ('You are an object detection model for a sorting machine. The image labelled "Test image:" ({width}x{height} px, '
             'dataset {dataset}) is a top-down photo of objects lying on a blue-green belt. Detect every "{class_hint}" '
             'object as "{class_hint}" and all other objects as "other".')
COMPLETE = ("Report every object you can see, including small, dark or low-contrast ones and objects that touch or are cut off by "
            "the image border. Do not report the belt itself, its texture, shadows or reflections.")
BBOX = ('"bbox" is the tight axis-aligned rectangle around all visible pixels of the object (for a rotated object the rectangle '
        'that encloses it): x and y are its top-left corner, w and h its width and height. Shadows are not part of the object. '
        "Keep the box inside the image.")
PARTIAL = ('"partial" is true if and only if the object touches the top or the bottom border of the image (y = 0 or y + h = {height}). '
           "An object that only touches the left or right border is NOT partial.")
CLASS = ('Class names: "{class_hint}" is the target; every object that is not a target gets class_name "other" (never invent '
         "other class names). Choose the class of each object by comparing it with the reference examples; where two target "
         "classes differ only in a detail (for example a printed letter), look at that detail.")
LETTER = ('"letter" is the letter printed on the object, or "" if the object has no letter. Bricks lie in any orientation, so a '
          "letter can be rotated or upside down: look at the whole glyph before you decide.")

POSE = ("Objects lie in any pose. An object keeps its class when it lies upside down (showing its hollow underside with round "
        "tubes), on its side or tilted: judge the object itself, not the side that faces the camera.")
ALL_OBJECTS = ('Report every object on the belt, not only the target class: objects of any other kind (other bricks, rocks, '
               'curved slide parts, ...) also get an entry, with class_name "other".')
LETTER_CLASS = ('A class name that says "with letter" is used exactly when the object shows a letter on a visible face; then also '
                'fill "letter".')

POSE2 = ("Look at each object as a whole, whatever its pose. A brick can show its studded top (round bumps), its hollow underside "
         "(a rectangular shell with round tubes inside) or a long side: all of these are the same brick and keep its class name. "
         'Do not call an object "other" just because it looks different from the reference images.')
PARTIAL2 = ('"partial" is true if part of the object is cut off by the top or bottom edge of the image, so that the object continues '
            "beyond the picture. An object at the left or right edge is not partial.")
THINK_RULE = ("First list the objects you see, one short line each (class, rough position, pose, cut by the top or bottom edge or "
              "not), then give the JSON.")
THINK_RULE2 = ("First list every object you see, one short line each: number, class (target or other, and why), rough position, "
               "pose, and whether it is cut by the top or bottom edge. Then check the list once against the image for objects you "
               "missed, and then give the JSON.")
THINK_RULE3 = ("First list the objects you see, one short line each: class, pose, rough extent (left, top, right, bottom in pixels, "
               "covering the whole visible object), and whether it is cut by the top or bottom edge. Then give the JSON.")
POSE3 = ("Objects lie in any pose: their top, underside or a side may face the camera. An object keeps its class in every pose, so "
         "judge it by its overall shape, size and color, not by the side that is visible.")
RET_LAST = "Finish your answer with ONE ```json code block with exactly this schema:"

# ---- variants -------------------------------------------------------------------------------------------
# intro: replaces the first sentence; rules: extra lines before the schema; partial / letter: replace the sentence
VARIANTS = {
    0: dict(why="original"),
    1: dict(why="explicit cut rule: top/bottom border only", partial=PARTIAL),
    2: dict(why="completeness + box definition", rules=[COMPLETE, BBOX]),
    3: dict(why="class rule: target / other / look at details", rules=[CLASS]),
    4: dict(why="scene context in the first sentence", intro=CTX_INTRO),
    5: dict(why="v1-v4 combined", intro=CTX_INTRO, rules=[COMPLETE, BBOX, CLASS], partial=PARTIAL),
    6: dict(why="v5 + letter hint", intro=CTX_INTRO, rules=[COMPLETE, BBOX, CLASS], partial=PARTIAL, letter=LETTER),
    7: dict(why="pose: upside-down / sideways objects keep their class", rules=[POSE]),
    8: dict(why="non-target objects must be reported as other", rules=[ALL_OBJECTS]),
    9: dict(why="letter on a visible face <=> 'with letter' class", rules=[LETTER_CLASS]),
    10: dict(why="concrete pose description (top / underside / side)", rules=[POSE2]),
    11: dict(why="natural-language cut rule", partial=PARTIAL2),
    12: dict(why="short written analysis before the JSON", rules=[THINK_RULE], ret=RET_LAST),
    13: dict(why="v10 pose + v2 completeness/box", rules=[POSE2, COMPLETE, BBOX]),
    14: dict(why="v10 pose + v1 cut rule", rules=[POSE2], partial=PARTIAL),
    16: dict(why="v12 written analysis + v10 pose", rules=[THINK_RULE, POSE2], ret=RET_LAST),
    17: dict(why="stronger written analysis (class + why, final check) + v10 pose", rules=[THINK_RULE2, POSE2], ret=RET_LAST),
    18: dict(why="v12 analysis + v10 pose + v2 completeness/box", rules=[THINK_RULE, POSE2, COMPLETE, BBOX], ret=RET_LAST),
    19: dict(why="v16 with the object's extent (left/top/right/bottom) in the analysis", rules=[THINK_RULE3, POSE2], ret=RET_LAST),
    20: dict(why="v19 + v2 box definition", rules=[THINK_RULE3, POSE2, BBOX], ret=RET_LAST),
    21: dict(why="v12 analysis + class-agnostic pose rule (no brick/stud wording)", rules=[THINK_RULE, POSE3], ret=RET_LAST),
    15: dict(why="v10 pose + v2 completeness/box + v1 cut rule", rules=[POSE2, COMPLETE, BBOX], partial=PARTIAL),
}


def build(family, spec):
    notes = " ".join([S_COORD, spec.get("partial", S_PARTIAL), S_EMPTY, S_ROT, spec.get("letter", S_LETTER)])
    parts = [spec.get("intro", INTRO), "{ref_json}"]
    if spec.get("rules"):
        parts += ["\n".join(spec["rules"]), ""]
    ret = spec.get("ret", "Return ONLY one ```json code block, no other text, with exactly this schema:")
    parts += [ret, SCHEMA[family], notes]
    return "\n".join(parts) + "\n"


def main(variants=None):
    for family in ("default", "default-bbox"):
        orig = (PROMPTS / f"{family}.txt").read_text(encoding="utf-8")
        assert build(family, VARIANTS[0]) == orig, f"{family}.txt changed: v0 is no longer reproduced"
        for n, spec in VARIANTS.items():
            if n and (variants is None or n in variants):
                (PROMPTS / f"{family}-v{n}.txt").write_text(build(family, spec), encoding="utf-8")
    print("ok: v0 reproduced; wrote variants", [n for n in VARIANTS if n and (variants is None or n in variants)])


if __name__ == "__main__":
    sys.exit(main())
