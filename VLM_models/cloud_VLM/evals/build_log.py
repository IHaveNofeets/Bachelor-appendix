"""Rebuilds prompts/optimization_log.md: fixed text + result tables computed from the test folders.
    python evals/build_log.py"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")


def table(base, tests, sets):
    """Markdown table from evals/table.py. Tests whose folder is missing or incomplete are skipped."""
    present = []
    for t in tests:
        label = t.split("=")[0]
        p = Path("E:/Dataset/output/websiteAPI") / label / "progress.jsonl"
        if p.exists() and sum(1 for _ in p.open(encoding="utf-8")) >= sets[1]:
            present.append(t)
    out = subprocess.run([PY, str(ROOT / "evals" / "table.py"), base, *present, "--samples-file", str(ROOT / "evals" / sets[0])],
                         capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    return out.stdout.strip() if out.returncode == 0 else f"(table failed: {out.stderr[-300:]})"


def variants(family, tests_n, base, suffix, extra=()):
    return [f"h_{family}_v{n}_{suffix}={'v' + str(n)}" for n in tests_n] + list(extra)


DEVH_N = [1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
WHY = {
    1: "explicit cut rule (top/bottom border only, y=0 or y+h=H)", 2: "completeness + box definition",
    3: "class rule (target / other / look at details)", 4: "scene context in the first sentence",
    7: "pose rule (short)", 8: "report non-target objects as other", 9: "letter on a visible face => 'with letter' class",
    10: "pose rule (concrete: top / hollow underside / side)", 11: "natural-language cut rule",
    12: "**short written analysis, then the JSON**", 13: "v10 + v2", 14: "v10 + v1", 15: "v10 + v2 + v1",
    16: "v12 analysis + v10 pose", 17: "stronger analysis template + v10 pose", 18: "v16 + v2 box definition",
    19: "v16 with the object's extent in the analysis", 20: "v19 + v2 box definition",
    21: "**v12 analysis + class-agnostic pose rule (final)**",
}

TEXT = f"""# Prompt optimization log

Goal: better **precision**, **recall** and **class ok** for objects that are **not cut** (not `partial`),
for `prompts/default.txt` (bbox + polygons + letter) and `prompts/default-bbox.txt` (bbox only).
Every change is a new file (`default-v1.txt` ... `default-v21.txt`, same for `default-bbox-vN.txt`). The originals are
the baselines. `default-v0.txt` and `default-bbox-v0.txt` are exact copies of them. Nothing in `default.txt` or
`default-bbox.txt` was edited.

## Result

**Use `prompts/default-v21.txt` and `prompts/default-bbox-v21.txt`** (the bbox one together with `--only-bbox`):

```
.venv\\Scripts\\python.exe run.py run --test-name X --prompt-file prompts/default-v21.txt
.venv\\Scripts\\python.exe run.py run --test-name X --prompt-file prompts/default-bbox-v21.txt --only-bbox
```

Compared to the originals, v21 changes two things (diff: `diff prompts/default.txt prompts/default-v21.txt`):
1. **The model first writes a short analysis, then the JSON.** One line per object: class (target or other, and why), rough
   position, pose, and whether it is cut by the top or bottom edge. The answer ends with one ```json block, and the existing
   parser already takes the last block. This is what gives the gain.
2. **One pose sentence:** "Objects lie in any pose: their top, underside or a side may face the camera. An object keeps its
   class in every pose, so judge it by its overall shape, size and color, not by the side that is visible."

| (non-cut objects, %) | model | set | original | v21 | change [95% CI] |
|---|---|---|---|---|---|
| default | haiku | devH, 200 samples | 95.1 | **98.4** | +3.4 [+1.8, +5.2] |
| default-bbox | haiku | devH, 200 samples | 95.9 | **98.3** | +2.4 [+1.0, +3.9] |
| default | haiku | holdH, 200 fresh samples | 95.9 | **98.7** | +2.9 [+1.5, +4.3] |
| default-bbox | haiku | holdH, 200 fresh samples | 96.7 | **98.7** | +2.0 [+0.9, +3.2] |
| default (v16*) | sonnet | hard40 | 92.2 | 95.8 | +3.6 [+0.3, +7.4] |
| default-bbox (v16*) | sonnet | hard40 | 95.3 | 96.6 | +1.3 [0.0, +3.0] |
| default | opus | hard40 | 97.7 | 97.9 | +0.3 [-0.6, +1.3] |
| default | opus | devA (random, 50) | 99.7 | 99.4 (v16*) | -0.3 [-1.1, 0.0] |
| default-bbox | opus | hard40 | 97.1 | 97.4 | +0.3 [0.0, +0.8] |
| default-bbox | opus | devA (random, 50) | 99.7 | 99.7 (v16*) | 0.0 |

(*) v16 = v21 with the brick/stud pose wording, same analysis step. It was measured on sonnet and on opus devA. v21 was
measured on haiku and on opus hard40, see the tables below. devH is the set all variants were compared on (so some selection
bias is possible there); holdH was only used afterwards.

In short: **small models gain about 2 to 3 points** (recall +4 to +9, class ok +1 to +4, precision about the same).
**Opus is already at the ceiling** (about 99.7 on random samples), and no prompt changes that in a measurable way.
The cut-flag accuracy of haiku also rises from 89-94 % to 97-98 %. Cost: the analysis adds about 10-20 % time and 30-120 %
output tokens (haiku `default-bbox`: 359 -> 816 tokens per image, `default`: 1458 -> 2391; opus `default`: 1227 -> 1404).

## Method
- `claude -p` backend, crop.png, refs on (the config defaults). `default-bbox` variants run with `--only-bbox`.
- Models: opus-5-5 (effort medium, the config default), sonnet-5-5, haiku-5-5.
- **Why haiku:** opus is already at 99.7 on random samples, so it cannot rank prompts, and 50 opus samples cost about 8 % of
  the weekly limit. Haiku costs about 30 times less per sample (list price) and still makes enough errors to measure. So prompts were developed on haiku
  and then checked on sonnet and opus for regressions.
- Sample sets (`evals/*.txt`, fixed seeds, all from `testImages`):
  - **devH**: 200 samples (40 per dataset, 448 non-cut objects). All variants were compared here.
  - **holdH**: 200 other samples, disjoint from devH. Only used for confirmation.
  - **devA**: 50 random samples (10 per dataset), used for the opus regression check. `holdB` (50 more) was created but never used.
  - **hard40**: the 40 devH samples with non-cut errors in the most haiku runs of v0 to v12 (used for sonnet and opus,
    where random samples have almost no errors). It is biased towards hard cases, so absolute numbers are lower there.
- Scoring: `evaluate.py` (viewer matching, greedy box IoU >= 0.5). Numbers are percent:
  - recall = found non-cut truth objects / all non-cut truth objects
  - precision = correct predictions / predictions that are not cut (predictions on cut objects are ignored)
  - class ok = matched non-cut objects with the right class (`other` is right for non-target classes)
  - score = mean of the three. Intervals are a paired bootstrap over samples.
- **Noise:** two identical runs of the same prompt differ by +0.7 score on devH (CI [-0.8, +2.3]). So only differences of about
  +2 or more mean something, and one run of a single variant is weak evidence.

## What the baseline gets wrong (haiku, devH)
Looked at the images with the errors, not only the counts.
- **Upside-down bricks are called `other`** (22 of the class errors in `default-bbox`). A brick lying on its hollow underside
  looks different from the studded top in the reference image, but is labelled `2x4 brick`.
- **Non-target objects are not reported.** Curved slide parts in the brick dataset are ignored, because the task reads like
  "find X". 12 to 13 missed non-cut objects were slides.
- **Cut objects are not flagged as `partial`** (47 to 69 of them), although the rule is simple: in the truth, an object is cut
  exactly when it touches the top or bottom border (96 %); touching the left or right border does not count.
- A `2x2 brick with letter` is called a plain `2x2 brick`. Many of these are cut objects whose letter is not visible (the label
  still says "with letter"), which no prompt can fix.
- **Boxes are good** (mean IoU 0.97 to 0.98). After the best prompt, almost all remaining errors are a box at IoU 0.4 to 0.49
  around a curved slide part or an irregular rock (a miss plus a false positive for the same object).

## Variants, haiku, devH (200 samples, the baseline is v0)
Each variant changes only the named part (`evals/make_prompts.py` builds all of them and checks that it reproduces v0 exactly).

| v | change |
|---|---|
""" + "\n".join(f"| {n} | {WHY[n]} |" for n in DEVH_N) + """

### default-bbox.txt family
@@T1@@

### default.txt family
@@T2@@

What the singles show:
- **Written analysis (v12) is the lever**: +1.5 (bbox) and +3.1 (default), recall +3 to +5, class ok +3 to +4, and cut flag
  89-92 % -> 97 %. It is the only change that fixes the cut flag; explicit rules (v1, v11) do not.
- **Pose rules (v7, v10) fix the upside-down confusion** (`other -> 2x4 brick` 22 -> 7) but add only about +1 to the score on devH,
  and nothing on holdH when used alone (+0.1 in both families).
- **Anything that stresses "other" backfires** on class ok: class rule v3 (-4.1 class ok in bbox), "report everything as other" v8
  (-5.7 class ok, 66 `other -> 2x4 brick`), although both raise recall. Haiku then uses "other" for too much.
- **Completeness and box definition (v2, v13, v15, v18)** add recall but also false positives, so the precision drops. No gain
  over the analysis alone.
- **No effect (noise):** scene context (v4), letter hints (v9), stating the object's extent in the analysis (v19, v20),
  a longer analysis template (v17). Combining more rules (v15) is not better than fewer.

## Confirmation on fresh samples (haiku, holdH, 200 samples never used for choosing)
### default-bbox.txt family
@@T3@@

### default.txt family
@@T4@@

A replicate of v21 gives the same result (98.7 and 98.9), so the final prompt is stable from run to run.

v16 and v21 are equal within noise; v21 has no brick or stud wording. I chose it because v16's holdout errors had more rocks called `2x4 brick`
(10 vs 5 for the baseline; the brown rock pieces probably look like hollow brick undersides). The effect is small: v21 still has
6 such errors, so the pose sentence is not the only cause. That was the only reason for choosing v21 over v16. Note that v21 was written after looking at the v16
holdout errors, so it is not a completely untouched test. v21 was then also run on devH (above): +3.4 and +2.4, the same as on holdH.

## Other models
### sonnet, hard40
@@T5@@
@@T6@@

Sonnet in the `default` family stops listing objects in cluttered scenes (a 10-object image returned 3 objects). The analysis
step fixes this: recall 85.4 -> 94.6.

### opus, hard40 and devA
@@T7@@
@@T8@@
@@T9@@
@@T10@@

Opus does not need the analysis (it reasons before answering anyway), and none of the differences is outside the noise
(3 to 6 errors per run). The prompts do not make it worse.

## Not improved: letter reading
The `letter` field is right about 60-75 % of the time with every prompt (haiku) and 74-89 % (opus). Confusions are mostly rotated
glyphs (M/W, L/J/V, O/Q). Letter hints (v9) did not help. This probably needs a data or reference fix, not wording. It is not part
of the score.

## Limits of this study
- Samples: about 100 to 450 non-cut objects per set, so +-1 to 2 points of noise. Sonnet and opus used 40 samples (3 to 8 errors
  per run), so they can only show large effects or big regressions.
- v21 itself was measured on haiku (devH, holdH) and on opus hard40. Sonnet and the opus random set use v16, which differs only in
  the pose sentence.
- Polygon quality (default family) is not scored, only boxes and classes.
- Run-to-run randomness was measured once (a replicate of default-bbox v0). Variants were run once each.
- Haiku was the development model. A different weakness of opus or sonnet would not have been found. The stopping rule was my 80 %
  cap on the subscription windows (autolimit).

## Ideas that were not tested
- Different reference images: none of them shows an upside-down brick; adding one is probably the cleanest fix for the biggest
  class error, and costs no output tokens.
- Zoomed second pass for slide parts and rocks (the remaining box errors).
- Several answers per image and voting (more cost).
- Effort levels, other `max_tokens`, and the other two models on v21.

## Files
- `prompts/default-vN.txt`, `prompts/default-bbox-vN.txt`: all variants. `evals/make_prompts.py` generates them.
- `evals/devH.txt`, `holdH.txt`, `devA.txt`, `holdB.txt`, `hard40.txt`, `hardH.txt`: sample lists.
- `evals/run_variant.sh`, `batch.sh`: how the runs were started. `evals/table.py`, `build_log.py`: the tables in this file.
- Test folders are in `E:/Dataset/output/websiteAPI/`, named `<h|s|o>_<default|bbox>_v<N>_<set>` (h = haiku, s = sonnet, o = opus).
- Score any test: `.venv\\Scripts\\python.exe evaluate.py TEST --baseline TEST --errors`
"""


def main():
    sets_h = ("devH.txt", 200)
    base_b, base_d = "h_bbox_v0_devH", "h_default_v0_devH"
    t1 = table(base_b, ["h_bbox_v0r_devH=v0 (replicate)"] + variants("bbox", DEVH_N, None, "devH"), sets_h)
    t2 = table(base_d, variants("default", DEVH_N, None, "devH"), sets_h)
    hold = lambda f: [f"h_{f}_v{n}_holdH={l}" for n, l in ((10, "v10 pose"), (12, "v12 analysis"), (16, "v16 analysis+pose"), (21, "v21 analysis+agnostic pose"), ("21r", "v21 replicate"))]
    sh = ("holdH.txt", 200)
    t3 = table("h_bbox_v0_holdH", hold("bbox"), sh)
    t4 = table("h_default_v0_holdH", hold("default"), sh)
    s40 = ("hard40.txt", 40)
    t5 = "default:\n\n" + table("s_default_v0_hard40", ["s_default_v10_hard40=v10 pose", "s_default_v16_hard40=v16"], s40)
    t6 = "default-bbox:\n\n" + table("s_bbox_v0_hard40", ["s_bbox_v10_hard40=v10 pose", "s_bbox_v16_hard40=v16"], s40)
    t7 = "default, hard40:\n\n" + table("o_default_v0_hard40", ["o_default_v10_hard40=v10 pose", "o_default_v16_hard40=v16", "o_default_v21_hard40=v21"], s40)
    t8 = "default-bbox, hard40:\n\n" + table("o_bbox_v0_hard40", ["o_bbox_v10_hard40=v10 pose", "o_bbox_v16_hard40=v16", "o_bbox_v21_hard40=v21"], s40)
    sa = ("devA.txt", 50)
    t9 = "default, devA (random):\n\n" + table("p_default_v0_devA", ["o_default_v16_devA=v16"], sa)
    t10 = "default-bbox, devA (random):\n\n" + table("o_bbox_v0_devA", ["o_bbox_v16_devA=v16"], sa)
    text = TEXT
    for i, t in enumerate([t1, t2, t3, t4, t5, t6, t7, t8, t9, t10], 1):
        text = text.replace(f"@@T{i}@@", t)
    (ROOT / "prompts" / "optimization_log.md").write_text(text, encoding="utf-8")
    print("written", len(text), "chars")


if __name__ == "__main__":
    sys.exit(main())
