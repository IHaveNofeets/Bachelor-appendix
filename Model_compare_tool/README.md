# masterCompare

One local site to compare test runs from different sources (YOLOE, YOLO26, SAM 3, Claude/websiteAPI, and whatever comes next) on the same ground truth.

```
start.bat               # or: python server.py   -> opens http://localhost:8800
```
Python 3.9+ with numpy; nothing else to install. Runs load in the background (cached in `.cache/`, so only new or changed runs are re-read). Press **Refresh** after new runs finish.

## Sharing with other people
```
python server.py --host 0.0.0.0              # reachable at http://<this PC's IP>:8800  (or set "host" in config.json)
```
Everybody sees the same runs and the same ground truth; each browser keeps its own selection and settings. Scoring runs in parallel for several users; changes (Refresh, adding/removing result folders, ground-truth edits) wait for running requests and are applied one at a time. Ground-truth edits record the **Your name** field (sidebar) and the IP in `gt_edits.jsonl`. There is **no login**: only share on a trusted network (the first start may need a Windows Firewall "allow" for Python). Without `--host` the server only listens on this PC.

## Docker
```
docker compose up -d --build          # then open http://localhost:8800  (or http://<host>:8800 from other PCs)
```
The Dataset folder of the Docker host is set in a `.env` file next to `docker-compose.yml` (copy `.env.example`): `DATASET_DIR=/srv/Dataset`. It is mounted at `/data`, and `config.docker.json` points the sources at `/data/...`. Result folders added in the page, the score cache and the ground-truth edit log live in the `mc-state` volume.

## The page
- **Sidebar:** pick runs/models (Claude runs are one line each: `run · model effort · N img`; **Aa** = has letter data). Scoring settings, dataset filter, result folders. Every section collapses. Every setting and every column has a **(?)** that explains what it does and how it is calculated.
- **Subset** (top right): *All*, *Pure* (not partial, not covered), *Partial*, *Covered* (decided by the flags in truth.json), or *Side by side*.
- **Leaderboard:** bars + sortable table (GT, precision, recall, F1, AP, TP/FP/FN, images, detections, confidence, ms, cost).
- **Charts:** P/R/F1 per model, subsets compared, datasets compared, scatter (any metric vs any metric), metric vs confidence, precision–recall curve.
- **Letters:** for models whose results contain a `letter`: found / answered / accuracy / false letters, a verdict, accuracy per letter, a confusion matrix, the most common mix-ups, whether the same letters are confused every time, and a letter × model table.
- **Images:** every test image with ground truth (green dashed) and each model's boxes (letters drawn in the corner). Wheel = zoom, drag = pan, `←/→` = next, `f` = fit, `t` = toggle truth.
- **Export CSV** (top right): stats (models × datasets × subsets), curves, per-image counts, letters (summary / per letter / confusions / matrix). Settings are repeated in every row.

## Scoring (one scorer for all sources)
Greedy matching by descending confidence at the chosen IoU (same rule as the YOLOE/SAM3 `evaluate.py`). Ground truth excludes class "Other" and is restricted to each entry's scope. All boxes are compared in `org.png` pixels; boxes from `crop.png` are shifted back with `testImages/<ds>/crop_offsets.json`.

For a subset, the ground truth is restricted to it; a detection that matched an object outside the subset is ignored, and a detection that matched nothing is a false positive everywhere. So recall is the clean subset measure; precision/F1 in a subset are pessimistic.

Letters are judged only on ground-truth letter objects the model found (box matched); missed ones count in "accuracy overall".

## Adding a source
1. Copy `sources/_template.py` to `sources/<name>.py` (no leading underscore).
2. Implement `discover(root, ctx)` and `load(run, ctx)` (return entries via `make_entry`; add `signature(run)` returning file sizes/mtimes to enable the disk cache). Interface: `sources/base.py`.
3. Add the folder in the sidebar ("Result folders") or `"<name>": {"roots": [...]}` in `config.json`, then press Refresh.

A plugin that fails is shown as a warning and does not affect the others. Same format as an existing source = just add its folder.

## Files
`server.py` (HTTP, API, loading/cache), `scoring.py` (matching, metrics, letters), `sources/` (plugins), `static/` (page; `help.js` holds all (?) texts), `config.json`, `.cache/` (safe to delete).
