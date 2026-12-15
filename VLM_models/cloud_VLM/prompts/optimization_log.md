# Prompt optimization log

Goal: better **precision**, **recall** and **class ok** for objects that are **not cut** (not `partial`),
for `prompts/default.txt` (bbox + polygons + letter) and `prompts/default-bbox.txt` (bbox only).
Every change is a new file (`default-v1.txt` ... `default-v21.txt`, same for `default-bbox-vN.txt`). The originals are
the baselines. `default-v0.txt` and `default-bbox-v0.txt` are exact copies of them. Nothing in `default.txt` or
`default-bbox.txt` was edited.

## Result

**Use `prompts/default-v21.txt` and `prompts/default-bbox-v21.txt`** (the bbox one together with `--only-bbox`):

```
.venv\Scripts\python.exe run.py run --test-name X --prompt-file prompts/default-v21.txt
.venv\Scripts\python.exe run.py run --test-name X --prompt-file prompts/default-bbox-v21.txt --only-bbox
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
| 1 | explicit cut rule (top/bottom border only, y=0 or y+h=H) |
| 2 | completeness + box definition |
| 3 | class rule (target / other / look at details) |
| 4 | scene context in the first sentence |
| 7 | pose rule (short) |
| 8 | report non-target objects as other |
| 9 | letter on a visible face => 'with letter' class |
| 10 | pose rule (concrete: top / hollow underside / side) |
| 11 | natural-language cut rule |
| 12 | **short written analysis, then the JSON** |
| 13 | v10 + v2 |
| 14 | v10 + v1 |
| 15 | v10 + v2 + v1 |
| 16 | v12 analysis + v10 pose |
| 17 | stronger analysis template + v10 pose |
| 18 | v16 + v2 box definition |
| 19 | v16 with the object's extent in the analysis |
| 20 | v19 + v2 box definition |
| 21 | **v12 analysis + class-agnostic pose rule (final)** |

### default-bbox.txt family
| variant | n | precision | recall | class ok | score | Δ score vs baseline [95% CI] | all P / R / cls | cut flag | letter |
|---|---|---|---|---|---|---|---|---|---|
| h_bbox_v0_devH | 200 | 99.8 | 93.8 | 94.0 | **95.9** | – | 98.2 / 94.1 / 93.7 | 88.9 | 62.8 |
| v0 (replicate) | 200 | 100.0 | 94.4 | 95.3 | **96.6** | +0.7 [-0.8, +2.3] | 98.3 / 93.1 / 94.4 | 90.1 | 65.5 |
| v1 | 200 | 99.3 | 97.1 | 97.2 | **97.9** | +2.0 [+0.8, +3.3] | 98.3 / 95.8 / 96.0 | 85.6 | 65.6 |
| v2 | 200 | 98.4 | 95.5 | 95.8 | **96.6** | +0.7 [-0.6, +2.2] | 97.8 / 95.6 / 93.3 | 88.6 | 63.2 |
| v3 | 200 | 99.1 | 97.5 | 89.9 | **95.5** | -0.3 [-1.6, +0.9] | 97.9 / 96.6 / 88.2 | 92.2 | 67.4 |
| v4 | 200 | 99.3 | 96.0 | 94.0 | **96.4** | +0.6 [-1.3, +2.2] | 98.1 / 95.2 / 94.2 | 92.4 | 61.8 |
| v7 | 200 | 98.6 | 96.0 | 96.3 | **97.0** | +1.1 [-0.3, +2.7] | 98.0 / 95.5 / 94.4 | 90.0 | 59.1 |
| v8 | 200 | 99.1 | 97.5 | 88.3 | **95.0** | -0.9 [-2.7, +1.0] | 97.7 / 96.9 / 84.5 | 89.3 | 60.7 |
| v9 | 200 | 99.1 | 94.9 | 95.5 | **96.5** | +0.6 [-0.7, +2.1] | 98.0 / 93.7 / 93.8 | 88.4 | 63.5 |
| v10 | 200 | 99.5 | 96.0 | 96.0 | **97.2** | +1.3 [+0.1, +2.7] | 98.6 / 95.4 / 94.8 | 89.2 | 63.2 |
| v11 | 200 | 97.9 | 94.9 | 95.5 | **96.1** | +0.3 [-1.4, +1.9] | 97.4 / 94.2 / 94.4 | 89.7 | 62.9 |
| v12 | 200 | 98.6 | 96.4 | 97.0 | **97.3** | +1.5 [+0.2, +2.9] | 98.0 / 96.6 / 96.6 | 97.7 | 62.5 |
| v13 | 200 | 99.1 | 95.3 | 93.7 | **96.0** | +0.2 [-0.9, +1.2] | 98.0 / 95.4 / 92.8 | 86.6 | 59.8 |
| v14 | 200 | 98.6 | 96.7 | 97.7 | **97.7** | +1.8 [+0.3, +3.3] | 97.9 / 96.1 / 96.0 | 91.3 | 67.4 |
| v15 | 200 | 99.3 | 97.5 | 95.9 | **97.6** | +1.7 [+0.5, +3.0] | 98.4 / 96.6 / 94.4 | 89.1 | 63.3 |
| v16 | 200 | 98.4 | 98.0 | 97.7 | **98.0** | +2.2 [+0.8, +3.7] | 97.9 / 97.7 / 96.7 | 97.5 | 63.6 |
| v17 | 200 | 98.6 | 97.8 | 97.7 | **98.0** | +2.2 [+0.9, +3.6] | 97.3 / 97.1 / 96.8 | 98.0 | 65.6 |
| v18 | 200 | 98.9 | 98.4 | 96.6 | **98.0** | +2.1 [+0.7, +3.6] | 97.6 / 97.5 / 95.5 | 96.8 | 64.4 |
| v19 | 200 | 98.4 | 98.4 | 97.5 | **98.1** | +2.3 [+0.8, +3.7] | 97.3 / 97.2 / 96.4 | 98.1 | 61.1 |
| v20 | 200 | 98.9 | 96.7 | 98.4 | **98.0** | +2.1 [+0.7, +3.6] | 98.2 / 96.5 / 96.7 | 97.2 | 65.1 |
| v21 | 200 | 98.9 | 97.5 | 98.4 | **98.3** | +2.4 [+1.0, +3.9] | 97.9 / 97.0 / 98.1 | 97.6 | 68.2 |

### default.txt family
| variant | n | precision | recall | class ok | score | Δ score vs baseline [95% CI] | all P / R / cls | cut flag | letter |
|---|---|---|---|---|---|---|---|---|---|
| h_default_v0_devH | 200 | 98.3 | 92.6 | 94.2 | **95.1** | – | 97.9 / 91.2 / 94.7 | 92.4 | 59.3 |
| v1 | 200 | 98.8 | 94.2 | 93.8 | **95.6** | +0.6 [-1.2, +2.4] | 97.9 / 91.2 / 93.9 | 92.4 | 65.6 |
| v2 | 200 | 99.3 | 96.4 | 96.5 | **97.4** | +2.4 [+0.7, +4.1] | 98.0 / 94.8 / 95.0 | 90.6 | 66.7 |
| v3 | 200 | 98.2 | 96.7 | 95.4 | **96.7** | +1.7 [+0.2, +3.3] | 97.8 / 94.8 / 94.9 | 93.0 | 67.4 |
| v4 | 200 | 98.3 | 90.2 | 96.5 | **95.0** | -0.1 [-1.8, +1.9] | 97.8 / 88.0 / 94.8 | 93.8 | 69.5 |
| v7 | 200 | 98.9 | 96.0 | 96.0 | **97.0** | +1.9 [+0.2, +3.7] | 98.2 / 93.5 / 95.0 | 93.7 | 66.3 |
| v8 | 200 | 97.7 | 96.7 | 93.8 | **96.1** | +1.0 [-0.9, +3.2] | 97.5 / 95.9 / 90.9 | 92.2 | 62.2 |
| v9 | 200 | 99.0 | 90.6 | 95.3 | **95.0** | -0.1 [-1.7, +1.8] | 98.0 / 89.5 / 95.7 | 92.0 | 60.0 |
| v10 | 200 | 98.8 | 95.5 | 95.3 | **96.6** | +1.5 [-0.3, +3.4] | 98.2 / 93.2 / 94.9 | 93.1 | 63.3 |
| v11 | 200 | 99.3 | 94.2 | 96.7 | **96.7** | +1.7 [+0.2, +3.3] | 98.6 / 92.7 / 96.3 | 93.9 | 60.7 |
| v12 | 200 | 99.1 | 97.3 | 97.9 | **98.1** | +3.1 [+1.5, +4.8] | 97.6 / 96.5 / 97.2 | 96.9 | 64.4 |
| v13 | 200 | 98.2 | 97.1 | 95.4 | **96.9** | +1.8 [+0.1, +3.7] | 97.6 / 94.8 / 94.8 | 89.0 | 58.4 |
| v14 | 200 | 98.8 | 95.3 | 97.0 | **97.0** | +2.0 [+0.4, +3.6] | 98.1 / 93.0 / 96.2 | 94.8 | 64.8 |
| v15 | 200 | 96.8 | 95.8 | 95.8 | **96.1** | +1.1 [-0.3, +2.5] | 97.1 / 94.8 / 95.0 | 92.0 | 62.2 |
| v16 | 200 | 98.9 | 98.2 | 98.0 | **98.3** | +3.3 [+1.7, +5.1] | 97.6 / 97.7 / 96.4 | 97.6 | 65.6 |
| v17 | 200 | 97.7 | 96.4 | 98.4 | **97.5** | +2.5 [+0.7, +4.3] | 97.2 / 96.5 / 96.9 | 97.7 | 67.4 |
| v18 | 200 | 99.1 | 98.4 | 96.6 | **98.0** | +3.0 [+1.3, +4.6] | 97.8 / 98.2 / 96.1 | 97.4 | 64.4 |
| v19 | 200 | 99.1 | 98.0 | 98.4 | **98.5** | +3.4 [+1.8, +5.1] | 97.8 / 97.2 / 97.3 | 97.4 | 63.6 |
| v20 | 200 | 99.1 | 98.4 | 97.3 | **98.3** | +3.2 [+1.7, +4.9] | 97.9 / 97.8 / 96.8 | 97.9 | 63.3 |
| v21 | 200 | 98.7 | 98.0 | 98.6 | **98.4** | +3.4 [+1.8, +5.2] | 97.6 / 97.3 / 97.8 | 98.3 | 66.7 |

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
| variant | n | precision | recall | class ok | score | Δ score vs baseline [95% CI] | all P / R / cls | cut flag | letter |
|---|---|---|---|---|---|---|---|---|---|
| h_bbox_v0_holdH | 200 | 99.5 | 94.2 | 96.2 | **96.7** | – | 97.7 / 93.4 / 93.4 | 92.6 | 69.6 |
| v10 pose | 200 | 98.8 | 94.9 | 96.5 | **96.7** | +0.1 [-1.4, +1.5] | 97.2 / 94.2 / 94.5 | 94.1 | 72.2 |
| v12 analysis | 200 | 100.0 | 98.0 | 97.7 | **98.6** | +1.9 [+0.9, +3.2] | 98.1 / 97.0 / 96.6 | 97.2 | 73.1 |
| v16 analysis+pose | 200 | 100.0 | 98.7 | 97.3 | **98.7** | +2.0 [+0.8, +3.2] | 98.3 / 97.9 / 95.7 | 98.1 | 72.0 |
| v21 analysis+agnostic pose | 200 | 100.0 | 98.2 | 97.7 | **98.7** | +2.0 [+0.9, +3.2] | 97.3 / 96.8 / 97.2 | 98.3 | 69.9 |
| v21 replicate | 200 | 100.0 | 98.0 | 98.6 | **98.9** | +2.2 [+1.3, +3.4] | 97.6 / 96.7 / 97.8 | 97.6 | 71.0 |

### default.txt family
| variant | n | precision | recall | class ok | score | Δ score vs baseline [95% CI] | all P / R / cls | cut flag | letter |
|---|---|---|---|---|---|---|---|---|---|
| h_default_v0_holdH | 200 | 99.3 | 92.9 | 95.5 | **95.9** | – | 98.2 / 89.5 / 94.1 | 94.1 | 74.4 |
| v10 pose | 200 | 99.3 | 93.6 | 95.0 | **96.0** | +0.1 [-1.7, +1.7] | 97.9 / 91.3 / 93.8 | 95.8 | 69.6 |
| v12 analysis | 200 | 100.0 | 97.1 | 96.1 | **97.7** | +1.9 [+0.2, +3.6] | 98.6 / 96.6 / 95.2 | 98.2 | 71.0 |
| v16 analysis+pose | 200 | 100.0 | 98.0 | 96.6 | **98.2** | +2.3 [+0.9, +3.8] | 97.8 / 97.0 / 95.2 | 97.7 | 67.7 |
| v21 analysis+agnostic pose | 200 | 100.0 | 98.7 | 97.5 | **98.7** | +2.9 [+1.5, +4.3] | 98.0 / 97.9 / 96.2 | 98.0 | 69.9 |
| v21 replicate | 200 | 99.8 | 98.4 | 97.7 | **98.7** | +2.8 [+1.4, +4.2] | 97.8 / 97.2 / 96.6 | 98.5 | 75.3 |

A replicate of v21 gives the same result (98.7 and 98.9), so the final prompt is stable from run to run.

v16 and v21 are equal within noise; v21 has no brick or stud wording. I chose it because v16's holdout errors had more rocks called `2x4 brick`
(10 vs 5 for the baseline; the brown rock pieces probably look like hollow brick undersides). The effect is small: v21 still has
6 such errors, so the pose sentence is not the only cause. That was the only reason for choosing v21 over v16. Note that v21 was written after looking at the v16
holdout errors, so it is not a completely untouched test. v21 was then also run on devH (above): +3.4 and +2.4, the same as on holdH.

## Other models
### sonnet, hard40
default:

| variant | n | precision | recall | class ok | score | Δ score vs baseline [95% CI] | all P / R / cls | cut flag | letter |
|---|---|---|---|---|---|---|---|---|---|
| s_default_v0_hard40 | 40 | 96.5 | 85.4 | 94.6 | **92.2** | – | 96.4 / 87.3 / 94.6 | 94.1 | 70.0 |
| v10 pose | 40 | 96.5 | 85.4 | 94.6 | **92.2** | +0.0 [-2.6, +2.4] | 95.8 / 86.3 / 95.6 | 91.8 | 74.2 |
| v16 | 40 | 97.6 | 94.6 | 95.1 | **95.8** | +3.6 [+0.3, +7.4] | 95.2 / 94.3 / 95.0 | 94.5 | 74.2 |
default-bbox:

| variant | n | precision | recall | class ok | score | Δ score vs baseline [95% CI] | all P / R / cls | cut flag | letter |
|---|---|---|---|---|---|---|---|---|---|
| s_bbox_v0_hard40 | 40 | 96.8 | 93.8 | 95.1 | **95.3** | – | 95.7 / 94.3 / 96.0 | 96.0 | 77.4 |
| v10 pose | 40 | 96.9 | 94.6 | 95.9 | **95.8** | +0.5 [-0.9, +2.2] | 94.8 / 93.9 / 96.0 | 94.0 | 74.2 |
| v16 | 40 | 97.6 | 95.4 | 96.8 | **96.6** | +1.3 [+0.0, +3.0] | 95.3 / 94.8 / 96.5 | 98.5 | 74.2 |

Sonnet in the `default` family stops listing objects in cluttered scenes (a 10-object image returned 3 objects). The analysis
step fixes this: recall 85.4 -> 94.6.

### opus, hard40 and devA
default, hard40:

| variant | n | precision | recall | class ok | score | Δ score vs baseline [95% CI] | all P / R / cls | cut flag | letter |
|---|---|---|---|---|---|---|---|---|---|
| o_default_v0_hard40 | 40 | 99.2 | 96.9 | 96.8 | **97.7** | – | 98.1 / 97.2 / 96.1 | 97.6 | 74.2 |
| v10 pose | 40 | 99.2 | 96.9 | 95.2 | **97.1** | -0.5 [-1.3, +0.0] | 98.1 / 97.2 / 95.6 | 96.6 | 71.0 |
| v16 | 40 | 98.4 | 95.4 | 96.0 | **96.6** | -1.1 [-3.1, +0.0] | 97.6 / 96.2 / 96.6 | 97.5 | 74.2 |
| v21 | 40 | 99.2 | 96.9 | 97.6 | **97.9** | +0.3 [-0.6, +1.3] | 98.1 / 97.6 / 97.6 | 97.6 | 74.2 |
default-bbox, hard40:

| variant | n | precision | recall | class ok | score | Δ score vs baseline [95% CI] | all P / R / cls | cut flag | letter |
|---|---|---|---|---|---|---|---|---|---|
| o_bbox_v0_hard40 | 40 | 99.2 | 96.2 | 96.0 | **97.1** | – | 98.1 / 97.2 / 96.6 | 97.6 | 77.4 |
| v10 pose | 40 | 99.2 | 96.9 | 97.6 | **97.9** | +0.8 [+0.0, +2.2] | 97.6 / 97.6 / 97.1 | 97.6 | 71.0 |
| v16 | 40 | 99.2 | 96.9 | 98.4 | **98.2** | +1.1 [+0.0, +2.5] | 98.1 / 97.2 / 98.1 | 97.1 | 74.2 |
| v21 | 40 | 99.2 | 96.2 | 96.8 | **97.4** | +0.3 [+0.0, +0.8] | 98.1 / 97.2 / 96.6 | 96.6 | 74.2 |
default, devA (random):

| variant | n | precision | recall | class ok | score | Δ score vs baseline [95% CI] | all P / R / cls | cut flag | letter |
|---|---|---|---|---|---|---|---|---|---|
| p_default_v0_devA | 50 | 100.0 | 100.0 | 99.1 | **99.7** | – | 96.3 / 99.4 / 98.3 | 97.8 | 78.6 |
| v16 | 50 | 100.0 | 99.1 | 99.0 | **99.4** | -0.3 [-1.1, +0.0] | 97.3 / 99.4 / 98.3 | 98.3 | 89.3 |
default-bbox, devA (random):

| variant | n | precision | recall | class ok | score | Δ score vs baseline [95% CI] | all P / R / cls | cut flag | letter |
|---|---|---|---|---|---|---|---|---|---|
| o_bbox_v0_devA | 50 | 100.0 | 100.0 | 99.1 | **99.7** | – | 96.8 / 98.9 / 98.3 | 98.9 | 85.7 |
| v16 | 50 | 100.0 | 100.0 | 99.1 | **99.7** | +0.0 [+0.0, +0.0] | 98.4 / 100.0 / 98.3 | 97.8 | 82.1 |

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
- Score any test: `.venv\Scripts\python.exe evaluate.py TEST --baseline TEST --errors`
