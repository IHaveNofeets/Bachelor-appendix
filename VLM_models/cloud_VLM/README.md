# websiteAPI

Benchmarks Claude models on the dataset. It uses the same images, references, prompt and JSON schema as the local models (SAM3, YOLOE). Results go to the layout the existing evaluator already reads.

There are two backends, and both send the same request:

| backend | how it calls Claude | needs |
|---|---|---|
| `cli` (default) | `claude -p` (Claude Code headless mode) | Claude Code logged in with your Claude subscription |
| `api` | Anthropic Messages API via the `anthropic` SDK | `ANTHROPIC_API_KEY` from Claude Console |
| `tools` | the `api` backend plus the tools in `--tools-path`, see [Tools backend](#tools-backend) | `ANTHROPIC_API_KEY` |

The `cli` backend runs `claude -p` isolated from Claude Code's own setup. Its system prompt is replaced with ours, all tools and MCP servers are off, no settings are loaded, and it runs in an empty temp folder so no CLAUDE.md is picked up. Runs count against your subscription's usage limits. When a limit is hit, the run stops and prints the reset time. Rerun the same command afterwards to continue. The `cost_usd` it records is the API list-price equivalent reported by `claude -p`. A subscription is not billed per token.

`--cli-tools "WebSearch,WebFetch,Read"` (or `default` for all) lets the `cli` backend use those Claude Code tools. Every call goes into `meta.json` and `tool_calls.json` like the `tools` backend, and the viewer and summary list them. They still run in the empty temp folder, but `Bash`, `Write` and `Edit` can change your machine, so only enable what you trust. Not run against the live CLI here: parsing was tested on a sample stream, and the flags were checked against `claude --help`.

## Setup (once)
```
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
- **`cli` backend:** Claude Code must be installed and logged in (`claude` on PATH, or `~/.local/bin/claude.exe`, or set `claude_cmd` in `config.yaml`).
- **`api` backend:** set `$env:ANTHROPIC_API_KEY = "sk-ant-..."` and a spend cap in the Console.

## Run (verification order)
```
.venv\Scripts\python.exe run.py run --test-name opus_refs --dry-run --max-tests 3   # no API calls
.venv\Scripts\python.exe run.py run --test-name opus_refs --max-tests 1
.venv\Scripts\python.exe run.py run --test-name opus_refs --max-tests 5 --refs        # pilot
.venv\Scripts\python.exe run.py summary --test-name opus_refs                         # parse rate, tokens, cost
.venv\Scripts\python.exe run.py run --test-name opus_refs --datasets dataset1_lightAqua_2x4Brick --max-tests 300
```
Each finished sample prints an estimated finish time, e.g. `| ETA ~Wed 14:32 (1h 12m left)`. It uses the average request time of the current run divided by `--concurrency`. With `--autolimit` it adds the expected pauses until the 5 hour window resets, or says that the weekly limit stops the run first.

A flag overrides the matching `config.yaml` key for one run. The defaults below are the values in `config.yaml` as shipped. If you edit the file, its values become the defaults.

| flag | default | meaning |
|---|---|---|
| `--test-name NAME` | `<timestamp>_<model>` | output folder name; reuse it to resume |
| `--backend` | `cli` | `cli` (claude -p, subscription) \| `api` (API key) |
| `--model` | `claude-opus-5-5` | `claude-opus-5-5` \| `claude-sonnet-5-5` \| `claude-haiku-5-5` |
| `--effort` | `medium` | `low` \| `medium` \| `high` \| `xhigh` \| `max` (thinking depth) |
| `--combine-classes` | off | merge the class names and the refs of all selected datasets and use them for every sample, see [Combine classes](#combine-classes) |
| `--only-bbox` | off | leave the polygons out of the ref truth JSON, so the refs show bboxes only. The output schema in the prompt file is not changed. |
| `--crop` / `--no-crop` | crop | send `crop.png` (default) or `org.png`, see [Crop](#crop) |
| `--tools-path PATH` | none | `tools` backend: a tools `.json`/`.yaml` file or a folder of them |
| `--max-tool-rounds N` | `25` | `tools` backend: most tool rounds per sample |
| `--refs` / `--no-refs` | refs on | send `refImages/<same dataset>` (image + truth.json) before the test image |
| `--max-tests N` | `50` | tests per run; `all` runs every selected sample that isn't finished yet |
| `--start-index N` | `0` | global index into the sorted sample list where the run starts |
| `--start-at ds/sample` | none | start at this sample; overrides `--start-index` |
| `--datasets a,b` | all datasets | limit the run to some datasets |
| `--max-time S` | `600` | wall-clock limit per request, in seconds |
| `--max-tokens N` | `64000` | output ceiling, including thinking |
| `--concurrency N` | `1` | parallel requests; raise only after rate-limit headroom is confirmed |
| `--autolimit` | off | `cli` backend only: stay inside the 5 hour and weekly usage windows, see [Autolimit](#autolimit) |
| `--autolimit-safety X` | `0.1` | share of each window left unused (`0.1` = plan up to 90 %) |
| `--autolimit-recalc N` | `100` | re-measure the usage per test at least every N tests |
| `--autolimit-max-wait H` | `6` | longest pause in hours; a longer wait (weekly window full) stops the run |
| `--prompt-file PATH` | `prompts/default.txt` | system prompt template |
| `--overwrite` | off | rerun samples that are already finished |
| `--dry-run` | off | print the full request for the last selected sample; makes no calls |
| `--show` | off | when the run ends, build `viewer.html` for this test and open it (same as `show` below). The `show` flags `--sample`, `--index`, `--no-truth`, `--no-open` and `--min-iou` work here too. |

Some settings exist only in `config.yaml`:
- `dataset_root` (`E:/Dataset`) and `output_root` (`E:/Dataset/output/websiteAPI`)
- `claude_cmd`
- `ref_rename` (`uncompleted: partial`): renames object fields in the ref truth JSON before it goes into the prompt
- `max_retries` (`6`), `backoff_base_s` (`5`) and `backoff_max_s` (`120`)
- image limits and `prices`

When you rerun the same `--test-name`, finished samples are skipped. Finished means status `ok`, `parse_error`, `refusal` or `truncated`. Samples with `error` or `timeout` are retried. 429, 5xx and connection errors are retried with exponential backoff within a run, and each retry is logged in `meta.json`.

## Crop
By default the test image and all refs are sent as `crop.png`. Each `<split>/<dataset>/` folder has a `crop_offsets.json`:
```
{"OrgToCrop": {"x1": 191, "x2": 114, "y1": 0, "y2": 0}}
```
`x1`/`x2` are the pixels removed from the left/right of `org.png`, `y1`/`y2` from the top/bottom, so `crop = org[y1 : H-y2, x1 : W-x2]`. Truth coordinates are in the `org.png` frame, so the offsets are used in two places:
- **Refs:** the truth JSON of every ref is shifted by `(x1, y1)` into the crop frame before it goes into the prompt. It gets `"image": "crop.png"` and the crop's width and height. Boxes and polygon points are clipped to the crop, and objects completely outside it are left out.
- **Compare:** `show` shifts the truth the same way and displays `crop.png`, so predictions and truth are compared in the crop frame. Truth objects outside the crop do not count as missed.

Results are in the crop frame too, because that is the image the model saw. To get `org.png` coordinates, add `x1` to every `x` and `y1` to every `y`. The offsets used are stored as `crop` in each `meta.json`. Runs made before this change have no `crop` entry, and `show` still displays them on `org.png`. Use `--no-crop` to send `org.png` as before.

## Tools backend
`--backend tools --tools-path PATH` gives the model a set of tools, so you can compare your own tool with others (or with no tool). It uses the Messages API like the `api` backend. The model may call tools before it answers, each call is executed here, and its result goes back to the model until the model gives its final answer. `--tools-path` is one `.json`/`.yaml` file or a folder of them; a file holds one tool, a list, or `{"tools": [...]}`.

```
.venv\Scripts\python.exe run.py run --test-name zoom --backend tools --tools-path tools/example_tools.json --max-tests 5
```
**Your own tool** (see `tools/example_tools.json` and `tools/zoom_tool.py`, a zoom that crops and enlarges a region):
```json
{"name": "zoom", "description": "...", "input_schema": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
 "command": ["{python}", "zoom_tool.py"], "timeout_s": 30}
```
- The `command` runs with the call's input as JSON on **stdin**, in the folder of the tools file (`{python}` is this Python). Its **stdout** is the result: plain text, `{"content": [...]}` with API content blocks, or `{"image_path": "...", "text": "..."}` to return an image. A non-zero exit code or a timeout is reported to the model as a tool error.
- The command gets the sample in environment variables: `WEBSITEAPI_IMAGE` (the image that was sent, crop.png or org.png), `WEBSITEAPI_SAMPLE` and `WEBSITEAPI_DATASET`. Coordinates the model passes are in the frame of that image.
- Only `name`, `description` and `input_schema` are sent to the API. `command`, `timeout_s` and `cwd` stay local.
- **Anthropic's own tools** (server tools such as web search or code execution): add an entry with a `type`, e.g. `{"type": "web_search_20250305", "name": "web_search"}`. It is passed to the API unchanged and run by Anthropic, with the type names from the API documentation.
- The prompt file does not mention tools. Tell the model in the prompt when it should use them (the tool descriptions are always sent).

Every call is printed in the run output right under its sample line (`tool zoom {...} -> '...' (0.9s)`, `ERROR` for failures). It is stored in `meta.json` as `tool_calls` (name, input and output shortened to 500 / 1000 characters, duration, `is_error`), and the complete calls are in `<dataset>/<sampleId>/tool_calls.json`. `show` lists them for each sample, and `summary` prints how often each tool was used and how many calls failed. Token usage and cost add up over all rounds of a sample. To compare tools, run the same samples with different `--tools-path` and `--test-name`, then use `evaluate.py A B --baseline A`. `--autolimit` does not work with this backend (no subscription windows).

Not verified against the live API in this environment (no API key): the loop was tested against a scripted stand-in for the SDK client (tool call, image result, unknown tool, final answer, trace, viewer).

## Combine classes
Normally each dataset gets its own class names and only its own refs. With `--combine-classes` the class names of all **selected** datasets (`--datasets`, or all) are merged into one list, the refs of all of them are sent with every sample, and the prompt says `dataset mixed` instead of naming the dataset. This tests whether the model can tell the object types apart without being told which dataset it is looking at.
```
.venv\Scripts\python.exe run.py run --test-name mixed --datasets dataset2_lightAqua_playgroundSlide,dataset5_multiColored_2x2Brick_wLetters --combine-classes
```
- The class list is built in dataset order from each dataset's own refs, e.g. `Slide`, `2x2 brick with letter`, `2x2 brick`.
- The set of datasets is fixed from the selection (also with `--samples-file`) before resuming, so a resumed run uses the same prompt.
- The refs are the same for every sample, so the prompt cache is shared across datasets. A sample that is itself a ref gets the other refs only.
- All refs go into one request. The run prints their size and stops above 28 MB (API limit 32 MB); select fewer datasets then. All 5 datasets (13 refs) are about 23 MB.
- Each sample's `meta.json` stores `class_names` and `combine_classes`. `show` and `evaluate.py` use `class_names` for the "other" rule, so a combined run is scored against the combined list.

## Autolimit
`--autolimit` keeps a long `cli` run inside your subscription limits instead of running into the usage limit. Every `claude -p` answer reports the utilization (0-100 %) and reset time of the 5 hour and the weekly window, so it needs no extra request. The readings are also stored per sample as `limits` in `meta.json`.

1. After 5 tests it takes the first reading. The first calls are skipped because they fill the prompt cache and cost more.
2. After 10 tests it takes the second one. Usage per test = difference / 5 tests, for both windows.
3. It calculates how many tests still fit into the tighter window while `--autolimit-safety` of each window stays free, and runs only that many (at most `--autolimit-recalc` at a time).
4. After every chunk (and so at least every 100 tests) it re-measures and recalculates. The rate uses the most recent 100 tests, so it follows changes such as another dataset.
5. When nothing fits, it sleeps until the limiting window resets (plus one minute) and continues. `Ctrl+C` stops, and the same command resumes.

```
.venv\Scripts\python.exe run.py run --test-name opus_refs --max-tests all --autolimit
[autolimit] 5h 52% (resets 17:46); 7d 29% -> calibrating
[autolimit] 5h 60% (resets 17:46), 1.60%/test; 7d 30%, 0.20%/test -> room for ~18 more tests (keeping 10% of each window free)
[autolimit] 5h window is full - waiting until 17:47 (151 min). ...
```

Notes:
- Utilization is reported in whole percent. A rate measured over few tests is rounded up to at least 1 percentage point, so early estimates are conservative. Cheap models therefore show about `0.2 %/test` at first.
- Readings are only compared inside one window. A reset between two readings never counts as usage.
- If the weekly window is the limit, the wait would be days. That is longer than `--autolimit-max-wait`, so the run stops with the reset time. Rerun the same command then.
- If a request is still rejected, the sample is kept for later, the limiter waits for the reset and continues.
- The calibration starts again on every run, because the rate is not saved. It adds about 10 tests of conservative planning.
- Not available with `--backend api`, which has no usage windows.

## Prompt tuning and scoring
`evaluate.py` scores finished tests with the viewer's matching (greedy box IoU >= 0.5, truth shifted into the crop frame). The headline numbers use only objects that are **not cut**:
- recall = found non-cut truth objects / all non-cut truth objects
- precision = correct predictions / predictions that are not cut. A prediction that matches a cut truth object, or is flagged `partial` and unmatched, is ignored.
- class ok = matched non-cut objects with the right class (`other` counts as right for every non-target class)
- score = mean of the three

```
.venv\Scripts\python.exe evaluate.py TEST [TEST ...] [--baseline TEST] [--samples-file FILE] [--errors] [--per-dataset] [--json OUT]
```
With `--baseline` it adds the difference to the baseline with a paired bootstrap 95 % interval over the shared samples. `--errors` lists class confusions, false positives, misses, cut-flag and letter errors. All-object numbers, cut-flag accuracy and letter accuracy are printed next to it.

`run.py run --samples-file FILE` runs only the samples listed in FILE (`<dataset>/<sampleId>` per line). The sample lists, the prompt generator and the batch scripts are in `evals/`. `prompts/optimization_log.md` has the full prompt comparison. The best prompts are `prompts/default-v21.txt` and `prompts/default-bbox-v21.txt` (use the second with `--only-bbox`); they add a short written analysis before the JSON, which raised the score of haiku and sonnet by about 2 to 3 points and left opus unchanged.

## Show a result
```
.venv\Scripts\python.exe run.py show --test-name opus_refs                       # opens at the last finished sample
.venv\Scripts\python.exe run.py show --test-name opus_refs --sample dataset1_lightAqua_2x4Brick/image_..._000029
.venv\Scripts\python.exe run.py show --test-name opus_refs --index 26
.venv\Scripts\python.exe run.py run --test-name opus_refs --max-tests 5 --show   # run, then show
```
This writes `viewer.html` into the test folder and opens it in your browser. Rerun the command after more samples finish to refresh it. The page works offline: the data is embedded, and images load from `E:/Dataset/testImages`.

- **Left:** every sample of the test. Filter by name or index, dataset and status. The dot colour shows the status.
- **Centre:** the test image with predicted boxes and polygons (orange-red) and ground truth (green, dashed boxes). A label shows the class, the letter in quotes (when the object has one) and `(cut)`.
  - Mouse wheel zooms and dragging pans.
  - Toolbar buttons or keys toggle Prediction `P`, Truth `T`, Boxes `B`, Polygons `G` and Labels `L`.
  - `F` fits the image and `1` shows it at 100 %. `←`/`→` move between samples.
- **Hover** an object on the image or in a table to highlight it and its matched partner. The tooltip shows bbox, polygon points, letter and IoU.
- **Overview** (toolbar button or `O`): replaces the image with data for all samples that pass the left filters.
  - totals: predicted, truth, matched, extra, missed, precision, recall, F1, mean IoU, class ok, cost, average time and total time
  - **class ok** is shown as `83.8% (35.8%)` when the two differ. The first number counts the class names the prompt took from the dataset folder name (a run without refs says `playground slide` or `rock panel`) as the truth class (`Slide`, `Brown rock`), because the model was only following the prompt. The number in brackets is strict (exact names only). A name that is already a truth name (e.g. `2x2 brick` in dataset5) is never aliased, so a missing class like `2x2 brick with letter` stays an error. Runs with refs show one number. (the sum of all request durations, without pauses)
  - the same numbers per dataset
  - a table with one row per sample. Click a header to sort, or a row to open that sample.
- **Right:**
  - a quick check: predicted, truth, matched, extra and missed counts, precision, recall and mean IoU. It uses greedy box IoU ≥ 0.5 and is only a quick look, not the evaluator.
  - the match table: each prediction next to the truth object it matched, with IoU, class (same or `pred ≠ truth`), cut flags and the letter (pred / truth, orange when they differ), followed by unmatched predictions (extra) and truth objects (missed)
  - both object tables, with a `letter` column
  - all `meta.json` data
  - the raw response

| flag | default | meaning |
|---|---|---|
| `--test-name NAME` | required | test folder to show |
| `--sample ds/sample` | last finished sample | sample to open first |
| `--index N` | last finished sample | sample to open first, by global index |
| `--no-truth` | truth shown | start with the ground truth hidden |
| `--no-open` | opens the browser | only write `viewer.html` |
| `--min-iou X` | `0.5` | box IoU needed for a match; can also be changed in the viewer's toolbar |

`summary` takes only `--test-name`, which is required.

## Request
- **System:** `prompts/default.txt` rendered with `{dataset}`, `{image}`, `{width}`, `{height}`, `{class_hint}` and `{ref_json}`, where `{ref_json}` is the reference intro and is empty without refs.
- **User content:** for each ref, its image followed by its truth.json as text, then `Test image:` and the test image.
- **Prompt caching:** the ref blocks carry a cache breakpoint, so every sample in a dataset after the first reads them from cache.
- **Reference leakage:** refs come only from the same dataset, and a sample is never its own reference. Three ref samples also exist in `testImages/`, and they get the other refs only.
- **Image encoding:** images are sent at full resolution (the 2112x1664 original and its crop fit the 2576 px / 3.75 MP limit). The PNGs are re-encoded as lossless WebP, which keeps the pixels identical and brings each image from about 5 MB to 2 MB, under the 5 MB per-image limit. Only an image that cannot fit is downscaled. The scale is recorded, and boxes are mapped back to the original frame.

## Output: `E:/Dataset/output/websiteAPI/<testName>/`
- `test.json`: effective config, model, start and end time, counts and cost of each run
- `progress.jsonl`: one line per finished attempt, used for resume and `summary`
- `<dataset>/<sampleId>/result.json`: parsed JSON in the frame of the image that was sent (`crop.png`, or `org.png` with `--no-crop`). Written only if parsing succeeds.
- `<dataset>/<sampleId>/raw_response.txt`: the model's text answer
- `<dataset>/<sampleId>/prompt.txt`: the request as sent
  - the system prompt with all placeholders filled in
  - every user content block in order, with ref texts and truth JSON verbatim
  - each image as one line: dataset path, sent size, scale, encoding and size (no base64)
  - `[cache breakpoint]` where the prompt cache marker sits

  `--dry-run` prints the same text for the last selected sample.
- `<dataset>/<sampleId>/meta.json`: the following fields
  - `status`: `ok|parse_error|truncated|refusal|timeout|error|limit` (`limit` = subscription usage limit, retried on the next run)
  - `usage`: input, output and cache tokens
  - `cost_usd`, `duration_s`, `request_id`, `retries`, `refs`
  - `image`: sizes, scale and encoding
  - `image_file` (`crop.png` or `org.png`) and `crop` (the OrgToCrop offsets, `null` for `org.png`)
  - `n_objects`, `n_boxes_outside_frame`

Costs use the `prices` table in `config.yaml`. Check it against current pricing.
