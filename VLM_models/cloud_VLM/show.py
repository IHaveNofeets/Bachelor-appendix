"""Interactive result viewer: one self-contained HTML page per test (opens in the browser).

Shows each sample's test image with predicted and ground-truth boxes/polygons (zoom, pan, toggles,
hover details), a pred <-> truth match table, the meta.json data and the raw response, plus an
overview of all samples (totals, per dataset, sortable sample table). Images are loaded from the dataset folder
by file:// URL; everything else is embedded, so no server is needed."""
import json
from pathlib import Path

from dataset import class_names, name_aliases, refs_for, truth_to_crop

RAW_LIMIT = 50_000  # chars of raw_response.txt embedded per sample


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def build_viewer(out_root: Path, dataset_root, progress: dict, start_key: str = "", show_truth=True,
                 min_iou=0.5) -> Path:
    """progress: last progress.jsonl entry per sample key (run.read_progress). Writes viewer.html."""
    samples = []
    for key, entry in sorted(progress.items(), key=lambda kv: kv[1].get("index", 0)):
        ds, sid = key.split("/", 1)
        out_dir, src = out_root / ds / sid, Path(dataset_root) / "testImages" / ds / sid
        raw = ""
        if (out_dir / "raw_response.txt").exists():
            raw = (out_dir / "raw_response.txt").read_text(encoding="utf-8", errors="replace")[:RAW_LIMIT]
        prompt = ""
        if (out_dir / "prompt.txt").exists():
            prompt = (out_dir / "prompt.txt").read_text(encoding="utf-8", errors="replace")[:RAW_LIMIT]
        truth = _load(src / "truth.json")
        meta = _load(out_dir / "meta.json") or entry
        off = meta.get("crop")  # OrgToCrop offsets: the run used crop.png, so the truth is shifted to match
        if truth and off:
            truth = truth_to_crop(truth, off)
        samples.append({
            "key": key, "dataset": ds, "id": sid, "index": entry.get("index"),
            "image": (src / ("crop.png" if off else "org.png")).as_uri(),
            "meta": meta,
            "pred": ((_load(out_dir / "result.json") or {}).get("objects")) or [],
            "truth": (truth or {}).get("objects") if truth else None,
            "raw": raw,
            "prompt": prompt,
        })
    # The class_hint names of each dataset, as the prompt had them (from the refs if any were sent).
    # A prediction named "other" counts as the right class for every truth class not in this list.
    targets = {}
    for s in samples:
        if s["meta"].get("class_names"):  # recorded by the run (also covers --combine-classes)
            targets[s["dataset"]] = s["meta"]["class_names"]
        elif s["dataset"] not in targets or s["meta"].get("refs"):
            refs = refs_for(dataset_root, s["dataset"], crop=bool(s["meta"].get("crop"))) if s["meta"].get("refs") else []
            targets[s["dataset"]] = class_names(s["dataset"], refs)
    aliases = {ds: name_aliases(dataset_root, ds, names) for ds, names in targets.items()}
    data = {"test": out_root.name, "samples": samples, "start": start_key, "showTruth": show_truth,
            "targets": targets, "aliases": aliases, "minIou": min_iou}
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    out = out_root / "viewer.html"
    out.write_text(TEMPLATE.replace("__TITLE__", out_root.name).replace("/*DATA*/null", blob), encoding="utf-8")
    return out


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ viewer</title>
<style>
:root{--bg:#16161a;--panel:#1f1f25;--panel2:#27272f;--line:#34343d;--fg:#e8e8ec;--mute:#9b9ba8;
  --pred:#ff5a32;--truth:#2fd866;--hl:#ffd23f;--ok:#2fd866;--warn:#ffb020;--err:#ff5f5f}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.45 "Segoe UI",system-ui,sans-serif;
  display:grid;grid-template-columns:270px 1fr 390px;height:100vh;overflow:hidden}
aside,section{min-height:0;display:flex;flex-direction:column}
#left,#right{background:var(--panel);border-color:var(--line);border-style:solid;border-width:0}
#left{border-right-width:1px} #right{border-left-width:1px;overflow:auto}
h2{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--mute);margin:14px 14px 6px;font-weight:600}
.filters{padding:10px;display:grid;gap:6px;border-bottom:1px solid var(--line)}
input,select,button{background:var(--panel2);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:5px 8px;font:inherit}
button{cursor:pointer} button:hover{border-color:#55555f}
button.on{background:#3a3a46;border-color:#6a6a78}
#count{color:var(--mute);font-size:12px;padding:0 2px}
#samples{overflow:auto;flex:1}
.item{display:flex;gap:8px;align-items:center;padding:5px 12px;cursor:pointer;border-left:3px solid transparent;white-space:nowrap}
.item:hover{background:var(--panel2)} .item.cur{background:#30303a;border-left-color:var(--hl)}
.item .idx{color:var(--mute);width:38px;text-align:right;font-variant-numeric:tabular-nums}
.item .nm{overflow:hidden;text-overflow:ellipsis}
.dot{width:8px;height:8px;border-radius:50%;flex:none}
.s-ok{background:var(--ok)} .s-parse_error,.s-truncated{background:var(--warn)} .s-refusal,.s-error,.s-timeout,.s-limit{background:var(--err)}
#center{position:relative}
#toolbar{display:flex;gap:6px;align-items:center;padding:8px 10px;background:var(--panel);border-bottom:1px solid var(--line);flex-wrap:wrap}
#toolbar .sep{width:1px;height:20px;background:var(--line);margin:0 4px}
#title{margin-left:auto;color:var(--mute);overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:40%}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
#stage{flex:1;position:relative;overflow:hidden;cursor:grab;background:#0e0e11}
#stage.drag{cursor:grabbing}
#world{position:absolute;left:0;top:0;transform-origin:0 0}
#world img{display:block;user-select:none;-webkit-user-drag:none}
#world svg{position:absolute;left:0;top:0;overflow:visible}
svg .obj polygon{fill-opacity:.22;stroke-width:2;vector-effect:non-scaling-stroke}
svg .obj rect.box{fill:none;stroke-width:2;vector-effect:non-scaling-stroke;pointer-events:all}
svg .pred polygon,svg .pred rect.box{stroke:var(--pred)} svg .pred polygon{fill:var(--pred)}
svg .truth polygon,svg .truth rect.box{stroke:var(--truth)} svg .truth polygon{fill:var(--truth)}
svg .truth rect.box{stroke-dasharray:6 4}
svg .obj.unmatched rect.box{stroke-width:3}
svg .obj text{font-weight:600;paint-order:stroke;stroke:#000;stroke-opacity:.75;pointer-events:none}
svg .pred text{fill:var(--pred)} svg .truth text{fill:var(--truth)}
svg .obj.hl polygon{fill-opacity:.45;stroke:var(--hl)} svg .obj.hl rect.box{stroke:var(--hl);stroke-width:3}
svg .obj.hl text{fill:var(--hl)}
svg .obj{cursor:pointer}
body.no-pred svg .pred,body.no-truth svg .truth,body.no-boxes svg rect.box,body.no-polys svg polygon,body.no-labels svg text{display:none}
#tip{position:fixed;pointer-events:none;background:#000d;border:1px solid var(--line);border-radius:6px;padding:6px 8px;font-size:12px;display:none;z-index:5;max-width:320px}
#hint{position:absolute;bottom:8px;left:10px;color:var(--mute);font-size:11px;pointer-events:none}
#zoom{position:absolute;bottom:8px;right:10px;color:var(--mute);font-size:11px}
table{width:100%;border-collapse:collapse}
.kv td{padding:2px 14px;vertical-align:top} .kv td:first-child{color:var(--mute);width:110px;white-space:nowrap;padding-right:6px}
.kv td:last-child{word-break:break-all}
.objs{margin:0 0 4px} .objs td,.objs th{padding:3px 6px;text-align:left;white-space:nowrap;font-variant-numeric:tabular-nums}
.objs th{color:var(--mute);font-weight:500;font-size:11px;border-bottom:1px solid var(--line)}
.objs tr.row{cursor:pointer} .objs tr.row:hover,.objs tr.row.hl{background:#3a3520}
.objs td:first-child{padding-left:14px}
.tag{font-size:11px;border-radius:4px;padding:0 5px;border:1px solid var(--line);color:var(--mute)}
.tag.m{color:var(--ok);border-color:#2a5a3a} .tag.u{color:var(--warn);border-color:#5a4a20}
.stats{display:flex;gap:8px;padding:0 14px;flex-wrap:wrap}
.stat{background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:6px 8px;flex:1;min-width:0}
.stat b{display:block;font-size:18px;font-variant-numeric:tabular-nums} .stat span{color:var(--mute);font-size:11px}
.note{color:var(--mute);font-size:11px;padding:4px 14px 0}
.err{color:var(--err);padding:4px 14px;word-break:break-word}
details{margin:8px 14px 16px} summary{cursor:pointer;color:var(--mute)}
pre{white-space:pre-wrap;word-break:break-all;background:#111115;border:1px solid var(--line);border-radius:6px;padding:8px;max-height:420px;overflow:auto;font-size:11.5px}
kbd{background:var(--panel2);border:1px solid var(--line);border-radius:3px;padding:0 4px;font-size:10.5px}
.empty{color:var(--mute);padding:20px 14px}
#overview{display:none;flex:1;overflow:auto;padding-bottom:24px}
body.ov #overview{display:block} body.ov #stage{display:none}
#overview .stats{padding:0 14px}
.ovt th{cursor:pointer;user-select:none} .ovt th:hover,.ovt th.sorted{color:var(--fg)}
.ovt tr.all td{border-top:1px solid var(--line);font-weight:600}
.dim{color:var(--mute)}
</style></head><body>
<aside id="left">
  <div class="filters">
    <input id="q" placeholder="Filter by name or index...">
    <select id="fds"><option value="">All datasets</option></select>
    <select id="fst"><option value="">All statuses</option></select>
    <div id="count"></div>
  </div>
  <div id="samples"></div>
</aside>
<section id="center">
  <div id="toolbar">
    <button id="ovbtn" title="All samples (O)">Overview</button>
    <span class="sep"></span>
    <button id="prev" title="Previous (←)">◀</button><button id="next" title="Next (→)">▶</button>
    <span class="sep"></span>
    <button data-t="pred" title="P"><span class="sw" style="background:var(--pred)"></span>Prediction</button>
    <button data-t="truth" title="T"><span class="sw" style="background:var(--truth)"></span>Truth</button>
    <span class="sep"></span>
    <button data-t="boxes" title="B">Boxes</button><button data-t="polys" title="G">Polygons</button><button data-t="labels" title="L">Labels</button>
    <span class="sep"></span>
    <button id="fit" title="Fit (F)">Fit</button><button id="one" title="100% (1)">1:1</button>
    <span class="sep"></span>
    <label class="dim" title="Minimum box IoU for a prediction and a truth object to match">IoU ≥
      <input id="miniou" type="number" min="0.05" max="0.95" step="0.05" style="width:64px"></label>
    <span id="title"></span>
  </div>
  <div id="stage"><div id="world"><img id="img" alt=""><svg id="svg"></svg></div>
    <div id="hint">wheel = zoom · drag = pan · <kbd>←</kbd><kbd>→</kbd> sample · <kbd>P</kbd><kbd>T</kbd><kbd>B</kbd><kbd>G</kbd><kbd>L</kbd> toggles · <kbd>F</kbd> fit · <kbd>O</kbd> overview</div>
    <div id="zoom"></div>
  </div>
  <div id="overview"></div>
</section>
<aside id="right"><div id="info"></div></aside>
<div id="tip"></div>
<script>
const DATA = /*DATA*/null;
const S = DATA.samples;
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const toggles = {pred:true, truth:DATA.showTruth, boxes:true, polys:true, labels:true};
let list = [], cur = -1, W = 0, H = 0, view = {s:1, x:0, y:0}, match = null, minIou = DATA.minIou ?? 0.5;

// ---- matching: greedy box IoU >= 0.5 (quick visual check, not the evaluator) ----
function iou(a, b) {
  if (!a || !b) return 0;
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const u = a.w * a.h + b.w * b.h - i;
  return u > 0 ? i / u : 0;
}
function computeMatch(pred, truth) {
  const pairs = [];
  pred.forEach((p, i) => (truth || []).forEach((t, j) => { const v = iou(p.bbox, t.bbox); if (v >= minIou) pairs.push([v, i, j]); }));
  pairs.sort((a, b) => b[0] - a[0]);
  const pm = {}, tm = {};
  for (const [v, i, j] of pairs) if (!(i in pm) && !(j in tm)) { pm[i] = [j, v]; tm[j] = [i, v]; }
  return {pm, tm};
}

// ---- per-sample and aggregate stats (overview + sample panel) ----
const letter = o => String(o.letter ?? "").trim();  // letter on the object, "" = none
const cut = o => !!(o.uncompleted || o.partial);  // truth uses "uncompleted", the prompt may say "partial"
// Same class name, or the model said "other" and the truth class is not one of the class_hint targets.
const lc = v => String(v ?? "").trim().toLowerCase();
const TARGETS = Object.fromEntries(Object.entries(DATA.targets || {}).map(([d, ns]) => [d, ns.map(lc)]));
// ALIAS: names the prompt took from the folder name when no refs were sent ("playground slide") count as the truth class (Slide).
// strict = exact names only (plus the "other" rule).
const ALIAS = DATA.aliases || {};
const HAS_ALIAS = Object.values(ALIAS).some(m => Object.keys(m).length);
function sameClass(p, t, ds, strict) {
  const pn = lc(p.class_name), tn = lc(t.class_name);
  if (pn && tn) return pn === tn || (pn === "other" && !(TARGETS[ds] || []).includes(tn))
    || (!strict && ((ALIAS[ds] || {})[pn] || []).includes(tn));
  return typeof p.class === "number" && p.class === t.class;  // no names: fall back to class ids
}
function sampleStats(s) {
  const m = computeMatch(s.pred, s.truth), pairs = Object.entries(m.pm);
  const tp = pairs.length, np = s.pred.length, nt = s.truth ? s.truth.length : null;
  return {m, np, nt, tp, fp: np - tp, fn: nt == null ? null : nt - tp,
    iouSum: pairs.reduce((a, [, [, v]]) => a + v, 0),
    cls: pairs.filter(([i, [j]]) => sameClass(s.pred[i], s.truth[j], s.dataset)).length,
    clsS: pairs.filter(([i, [j]]) => sameClass(s.pred[i], s.truth[j], s.dataset, true)).length};
}
const ratio = (a, b) => b ? a / b : null;
function agg(ss) {
  const a = {n: ss.length, ok: 0, np: 0, nt: 0, tp: 0, fp: 0, fn: 0, iouSum: 0, cls: 0, clsS: 0, cost: 0, dur: 0, out: 0};
  for (const s of ss) { const t = s.st, m = s.meta || {};
    if (m.status === "ok") a.ok++;
    a.cost += m.cost_usd || 0; a.dur += m.duration_s || 0; a.out += (m.usage || {}).output_tokens || 0;
    if (t.nt == null) continue;  // no truth.json: counted as a sample, left out of the scores
    a.np += t.np; a.nt += t.nt; a.tp += t.tp; a.fp += t.fp; a.fn += t.fn; a.iouSum += t.iouSum; a.cls += t.cls; a.clsS += t.clsS; }
  a.P = ratio(a.tp, a.tp + a.fp); a.R = ratio(a.tp, a.nt);
  a.F1 = a.P == null || a.R == null ? null : a.P + a.R ? 2 * a.P * a.R / (a.P + a.R) : 0;
  a.mIoU = ratio(a.iouSum, a.tp); a.clsAcc = ratio(a.cls, a.tp); a.clsAccS = ratio(a.clsS, a.tp);
  return a;
}
S.forEach(s => { s.st = sampleStats(s); s.a = agg([s]); });

// ---- overview of all (filtered) samples ----
const pct = v => v == null ? "–" : (100 * v).toFixed(1) + "%";
const f2 = v => v == null ? "–" : v.toFixed(2);
const usd = v => v == null ? "–" : "$" + v.toFixed(4);
const hms = s => { s = Math.round(s || 0); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60);  // summed request time
  return h ? `${h}h ${String(m).padStart(2, "0")}m` : m ? `${m}m ${String(s % 60).padStart(2, "0")}s` : `${s}s`; };
// class ok as "aliased% (strict%)" when the two differ
const clsFmt = a => a.cls === a.clsS ? pct(a.clsAcc) : `${pct(a.clsAcc)} (${pct(a.clsAccS)})`;
const dot = v => `<span class="dot s-${esc(v)}" style="display:inline-block"></span> ${esc(v)}`;
const COLS = [  // [header, value (sort key), format]
  ["#", s => s.index], ["dataset", s => s.dataset], ["sample", s => s.id.replace(/^image_/, "")], ["status", s => s.meta.status, dot],
  ["pred", s => s.st.np], ["truth", s => s.st.nt], ["matched", s => s.st.tp], ["extra", s => s.st.fp], ["missed", s => s.st.fn],
  ["precision", s => s.a.P, pct], ["recall", s => s.a.R, pct], ["F1", s => s.a.F1, pct],
  ["mean IoU", s => s.a.mIoU, f2], ["class ok", s => s.a.clsAcc, (v, s) => clsFmt(s.a)],
  ["out tokens", s => (s.meta.usage || {}).output_tokens], ["cost", s => s.meta.cost_usd, usd], ["time s", s => s.meta.duration_s],
];
let sortCol = 0, sortDir = 1;
$("miniou").value = minIou;
$("miniou").addEventListener("change", e => {  // re-match every sample with the new threshold
  const v = parseFloat(e.target.value);
  if (!(v > 0 && v <= 1)) { e.target.value = minIou; return; }
  minIou = v;
  S.forEach(s => { s.st = sampleStats(s); s.a = agg([s]); });
  if (S[cur]) { match = S[cur].st.m; if (W) drawOverlay(); renderInfo(); }
  renderOverview();
});
function setOverview(on) {
  document.body.classList.toggle("ov", on);
  $("ovbtn").classList.toggle("on", on);
  if (on) renderOverview(); else fit();
}
function renderOverview() {
  if (!document.body.classList.contains("ov")) return;
  const ss = list.map(i => S[i]), all = agg(ss), groups = {};
  ss.forEach(s => (groups[s.dataset] ||= []).push(s));
  const ds = Object.entries(groups).map(([d, g]) => [d, agg(g), ""]);
  if (ds.length > 1) ds.push(["all", all, "all"]);
  const key = COLS[sortCol][1];
  const idx = [...list].sort((a, b) => { const x = key(S[a]), y = key(S[b]);
    if (x == null) return y == null ? 0 : 1; if (y == null) return -1;  // empty values last
    return (x < y ? -1 : x > y ? 1 : 0) * sortDir; });
  const stat = (v, l, c) => `<div class="stat"><b${c ? ` style="color:var(--${c})"` : ""}>${v}</b><span>${l}</span></div>`;
  $("overview").innerHTML = `
    <h2>All samples${list.length < S.length ? ` (filtered: ${list.length} of ${S.length})` : ""}</h2>
    <div class="stats">${stat(all.n, "samples")}${stat(all.ok, "status ok")}${stat(all.np, "predicted", "pred")}${stat(all.nt, "truth", "truth")}
      ${stat(all.tp, "matched")}${stat(all.fp, "extra")}${stat(all.fn, "missed")}</div>
    <div class="stats" style="margin-top:8px">${stat(pct(all.P), "precision")}${stat(pct(all.R), "recall")}${stat(pct(all.F1), "F1")}
      ${stat(f2(all.mIoU), "mean IoU")}${stat(clsFmt(all), "class ok")}${stat(usd(all.cost), "cost")}${stat(all.n ? (all.dur / all.n).toFixed(1) + " s" : "–", "avg time")}${stat(hms(all.dur), "total time")}</div>
    <div class="note">Greedy box IoU ≥ ${minIou}, summed over all objects (micro average). "class ok" = matched pairs with the same class; "other" matches every class not in the class hint.${HAS_ALIAS ? ` <b>class ok</b> is shown as "a% (b%)": a counts the class names the prompt took from the folder name (e.g. "playground slide") as the truth class (Slide), b is strict (exact names only).` : ""} Use the evaluator for scores.</div>
    <h2>Per dataset</h2>
    <table class="objs ovt"><tr><th>dataset</th><th>samples</th><th>ok</th><th>pred</th><th>truth</th><th>matched</th><th>extra</th><th>missed</th>
      <th>precision</th><th>recall</th><th>F1</th><th>mean IoU</th><th>class ok</th><th>cost</th><th>avg time</th><th>total time</th></tr>
      ${ds.map(([d, a, cls]) => `<tr class="${cls}"><td>${esc(d)}</td><td>${a.n}</td><td>${a.ok}</td><td>${a.np}</td><td>${a.nt}</td>
        <td>${a.tp}</td><td>${a.fp}</td><td>${a.fn}</td><td>${pct(a.P)}</td><td>${pct(a.R)}</td><td>${pct(a.F1)}</td>
        <td>${f2(a.mIoU)}</td><td>${clsFmt(a)}</td><td>${usd(a.cost)}</td><td>${a.n ? (a.dur / a.n).toFixed(1) : "–"} s</td><td>${hms(a.dur)}</td></tr>`).join("")}</table>
    <h2>Samples <span class="dim" style="text-transform:none;letter-spacing:0">· click a header to sort, a row to open</span></h2>
    <table class="objs ovt"><tr>${COLS.map(([h], c) => `<th data-c="${c}"${c === sortCol ? ` class="sorted"` : ""}>${h}${c === sortCol ? (sortDir > 0 ? " ▲" : " ▼") : ""}</th>`).join("")}</tr>
      ${idx.map(i => `<tr class="row${i === cur ? " hl" : ""}" data-i="${i}">${COLS.map(([, f, fmt]) => { const v = f(S[i]);
        return `<td>${fmt ? fmt(v, S[i]) : v == null ? "–" : esc(v)}</td>`; }).join("")}</tr>`).join("")}</table>`;
}
$("overview").addEventListener("click", e => {
  const th = e.target.closest("th[data-c]");
  if (th) { const c = +th.dataset.c; sortDir = c === sortCol ? -sortDir : 1; sortCol = c; return renderOverview(); }
  const tr = e.target.closest("tr[data-i]");
  if (tr) { setOverview(false); open(+tr.dataset.i); }
});
$("ovbtn").onclick = () => setOverview(!document.body.classList.contains("ov"));

// ---- sample list ----
function initFilters() {
  const ds = [...new Set(S.map(s => s.dataset))], st = [...new Set(S.map(s => s.meta.status))];
  ds.forEach(d => $("fds").insertAdjacentHTML("beforeend", `<option>${esc(d)}</option>`));
  st.forEach(d => $("fst").insertAdjacentHTML("beforeend", `<option>${esc(d)}</option>`));
  ["q", "fds", "fst"].forEach(id => $(id).addEventListener("input", () => renderList()));
}
function renderList() {
  const q = $("q").value.trim().toLowerCase(), d = $("fds").value, st = $("fst").value;
  list = S.map((s, i) => i).filter(i => { const s = S[i];
    return (!d || s.dataset === d) && (!st || s.meta.status === st) &&
      (!q || s.key.toLowerCase().includes(q) || String(s.index) === q); });
  $("count").textContent = `${list.length} of ${S.length} samples`;
  $("samples").innerHTML = list.map(i => { const s = S[i];
    return `<div class="item${i === cur ? " cur" : ""}" data-i="${i}" title="${esc(s.key)}">
      <span class="dot s-${esc(s.meta.status)}"></span><span class="idx">${s.index}</span>
      <span class="nm">${esc(s.id.replace(/^image_/, ""))}</span></div>`; }).join("") ||
    `<div class="empty">No samples match.</div>`;
  renderOverview();
}
$("samples").addEventListener("click", e => { const it = e.target.closest(".item"); if (it) open(+it.dataset.i); });
function step(d) {
  if (!list.length) return;
  const p = list.indexOf(cur);
  open(list[p < 0 ? 0 : Math.min(list.length - 1, Math.max(0, p + d))]);
}

// ---- open a sample ----
function open(i) {
  if (i == null || !S[i]) return;
  cur = i;
  const s = S[i];
  match = s.st.m;
  document.querySelectorAll(".item").forEach(el => el.classList.toggle("cur", +el.dataset.i === i));
  document.querySelectorAll("#overview tr[data-i]").forEach(el => el.classList.toggle("hl", +el.dataset.i === i));
  document.querySelector(".item.cur")?.scrollIntoView({block: "nearest"});
  $("title").textContent = s.key;
  const img = $("img");
  img.onload = () => { W = img.naturalWidth; H = img.naturalHeight; drawOverlay(); fit(); };
  img.onerror = () => { $("info").insertAdjacentHTML("afterbegin", `<div class="err">Image not found: ${esc(s.image)}</div>`); };
  img.src = s.image;
  renderInfo();
}

// ---- overlay ----
function objSvg(o, kind, i) {
  const k = kind[0] + i, matched = kind === "pred" ? i in match.pm : i in match.tm;
  let g = `<g class="obj ${kind}${matched ? "" : " unmatched"}" data-k="${k}">`;
  for (const poly of o.polygons || []) {
    const pts = (poly || []).filter(p => Array.isArray(p) && p.length >= 2).map(p => p[0] + "," + p[1]).join(" ");
    if (pts) g += `<polygon points="${pts}"/>`;
  }
  const b = o.bbox;
  if (b && [b.x, b.y, b.w, b.h].every(v => typeof v === "number")) {
    g += `<rect class="box" x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}"/>`;
    const ty = kind === "pred" ? b.y - 6 : b.y + b.h + 4;
    g += `<text x="${b.x + 2}" y="${ty}" dominant-baseline="${kind === "pred" ? "auto" : "hanging"}">${kind === "pred" ? "P" : "T"}${esc(o.id ?? i + 1)} ${esc(o.class_name || "")}${letter(o) ? ` "${esc(letter(o))}"` : ""}${cut(o) ? " (cut)" : ""}</text>`;
  }
  return g + "</g>";
}
function drawOverlay() {
  const s = S[cur], svg = $("svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("width", W); svg.setAttribute("height", H);
  $("img").width = W; $("img").height = H;
  svg.innerHTML = (s.truth || []).map((o, i) => objSvg(o, "truth", i)).join("") +
                  s.pred.map((o, i) => objSvg(o, "pred", i)).join("");
  applyView();
}

// ---- zoom / pan ----
function applyView() {
  $("world").style.transform = `translate(${view.x}px,${view.y}px) scale(${view.s})`;
  $("svg").style.fontSize = (14 / view.s) + "px";
  $("zoom").textContent = Math.round(view.s * 100) + "%";
}
function fit() {
  const r = $("stage").getBoundingClientRect();
  if (!W) return;
  view.s = Math.min(r.width / W, r.height / H) * 0.98;
  view.x = (r.width - W * view.s) / 2; view.y = (r.height - H * view.s) / 2;
  applyView();
}
function zoomAt(f, cx, cy) {
  const s = Math.min(16, Math.max(0.05, view.s * f));
  view.x = cx - (cx - view.x) * s / view.s; view.y = cy - (cy - view.y) * s / view.s; view.s = s;
  applyView();
}
const stage = $("stage");
stage.addEventListener("wheel", e => { e.preventDefault(); const r = stage.getBoundingClientRect();
  zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top); }, {passive: false});
let drag = null;
stage.addEventListener("mousedown", e => { if (e.button) return; drag = {x: e.clientX - view.x, y: e.clientY - view.y, moved: false}; stage.classList.add("drag"); });
addEventListener("mousemove", e => { if (!drag) return; view.x = e.clientX - drag.x; view.y = e.clientY - drag.y; drag.moved = true; applyView(); });
addEventListener("mouseup", () => { drag = null; stage.classList.remove("drag"); });
addEventListener("resize", fit);
$("fit").onclick = fit;
$("one").onclick = () => { const r = stage.getBoundingClientRect(); zoomAt(1 / view.s, r.width / 2, r.height / 2); };

// ---- hover sync between image, tables and tooltip ----
function pid(kind, j) { const o = (kind === "pred" ? S[cur].pred : S[cur].truth || [])[j]; return (o && o.id != null) ? o.id : j + 1; }
function objByKey(k) { const s = S[cur]; return k[0] === "p" ? s.pred[+k.slice(1)] : (s.truth || [])[+k.slice(1)]; }
function highlight(k) {
  document.querySelectorAll(".hl").forEach(el => el.classList.remove("hl"));
  if (!k) return;
  document.querySelectorAll(`[data-k="${k}"]`).forEach(el => el.classList.add("hl"));
  // also the matched partner
  const i = +k.slice(1), m = k[0] === "p" ? match.pm[i] : match.tm[i];
  if (m) document.querySelectorAll(`[data-k="${k[0] === "p" ? "t" : "p"}${m[0]}"]`).forEach(el => el.classList.add("hl"));
}
function tipHtml(k) {
  const o = objByKey(k), b = o.bbox || {}, i = +k.slice(1);
  const m = k[0] === "p" ? match.pm[i] : match.tm[i];
  const npts = (o.polygons || []).reduce((n, p) => n + (p ? p.length : 0), 0);
  return `<b style="color:var(--${k[0] === "p" ? "pred" : "truth"})">${k[0] === "p" ? "Prediction" : "Truth"} ${esc(o.id ?? i + 1)}</b> · ${esc(o.class_name || "")}<br>
    bbox x${b.x} y${b.y} w${b.w} h${b.h}<br>${npts} polygon points${letter(o) ? ` · letter "${esc(letter(o))}"` : ""}${cut(o) ? " · cut by border" : ""}<br>
    ${m ? `matched ${k[0] === "p" ? "T" + pid("truth", m[0]) : "P" + pid("pred", m[0])} · IoU ${m[1].toFixed(3)}` : `<span style="color:var(--warn)">${k[0] === "p" ? "no truth match (false positive?)" : "not found by the model"}</span>`}`;
}
document.addEventListener("mouseover", e => {
  const el = e.target.closest("[data-k]");
  highlight(el ? el.dataset.k : null);
  const tip = $("tip");
  if (el && el.closest("svg")) { tip.innerHTML = tipHtml(el.dataset.k); tip.style.display = "block"; }
  else tip.style.display = "none";
});
document.addEventListener("mousemove", e => { const t = $("tip"); t.style.left = (e.clientX + 14) + "px"; t.style.top = (e.clientY + 14) + "px"; });

// ---- info panel ----
function objTable(objs, kind) {
  if (!objs) return `<div class="note">No truth.json for this sample.</div>`;
  if (!objs.length) return `<div class="note">No objects.</div>`;
  const mm = kind === "pred" ? match.pm : match.tm, other = kind === "pred" ? "T" : "P";
  return `<table class="objs"><tr><th>#</th><th>class</th><th>x</th><th>y</th><th>w</th><th>h</th><th>pts</th><th>letter</th><th>match</th></tr>` +
    objs.map((o, i) => { const b = o.bbox || {}, m = mm[i];
      const npts = (o.polygons || []).reduce((n, p) => n + (p ? p.length : 0), 0);
      return `<tr class="row" data-k="${kind[0]}${i}"><td style="color:var(--${kind})">${kind === "pred" ? "P" : "T"}${esc(o.id ?? i + 1)}</td>
        <td>${esc(o.class_name || "")}${cut(o) ? ` <span class="tag">cut</span>` : ""}</td>
        <td>${b.x ?? "?"}</td><td>${b.y ?? "?"}</td><td>${b.w ?? "?"}</td><td>${b.h ?? "?"}</td><td>${npts}</td><td>${esc(letter(o)) || "–"}</td>
        <td>${m ? `<span class="tag m">${other}${pid(kind === "pred" ? "truth" : "pred", m[0])} ${m[1].toFixed(2)}</span>` : `<span class="tag u">none</span>`}</td></tr>`; }).join("") + `</table>`;
}
function matchTable(s) {
  if (!s.truth) return `<div class="note">No truth.json for this sample.</div>`;
  if (!s.pred.length && !s.truth.length) return `<div class="note">No objects.</div>`;
  const yn = o => cut(o) ? "cut" : "–";
  const lt = o => letter(o) || "–";
  const rows = s.pred.map((p, i) => {
    const m = match.pm[i];
    if (!m) return `<tr class="row" data-k="p${i}"><td style="color:var(--pred)">P${esc(pid("pred", i))}</td><td>–</td><td><span class="tag u">extra</span></td>
      <td>${esc(p.class_name || "")}</td><td>${yn(p)} / –</td><td>${esc(lt(p))} / –</td></tr>`;
    const [j, v] = m, t = s.truth[j], same = sameClass(p, t, s.dataset), strictSame = sameClass(p, t, s.dataset, true), cutSame = cut(p) === cut(t);
    const exact = lc(p.class_name) === lc(t.class_name);
    return `<tr class="row" data-k="p${i}"><td style="color:var(--pred)">P${esc(pid("pred", i))}</td><td style="color:var(--truth)">T${esc(pid("truth", j))}</td>
      <td>${v.toFixed(3)}</td>
      <td>${!same ? `<span class="tag u">${esc(p.class_name || "?")} ≠ ${esc(t.class_name || "?")}</span>`
        : `<span class="tag m">${esc(exact ? t.class_name || "" : strictSame ? `other = ${t.class_name}` : `${p.class_name} ≈ ${t.class_name}`)}</span>`}</td>
      <td${cutSame ? "" : ` style="color:var(--warn)"`}>${yn(p)} / ${yn(t)}</td>
      <td${lc(letter(p)) === lc(letter(t)) ? "" : ` style="color:var(--warn)"`}>${esc(lt(p))} / ${esc(lt(t))}</td></tr>`; });
  s.truth.forEach((t, j) => { if (!(j in match.tm)) rows.push(
    `<tr class="row" data-k="t${j}"><td>–</td><td style="color:var(--truth)">T${esc(pid("truth", j))}</td><td><span class="tag u">missed</span></td>
     <td>${esc(t.class_name || "")}</td><td>– / ${yn(t)}</td><td>– / ${esc(lt(t))}</td></tr>`); });
  return `<table class="objs"><tr><th>pred</th><th>truth</th><th>IoU</th><th>class</th><th>cut (pred / truth)</th><th>letter (pred / truth)</th></tr>${rows.join("")}</table>`;
}
function renderInfo() {
  const s = S[cur], m = s.meta || {}, u = m.usage || {}, im = m.image || {};
  const tp = s.st.tp, fp = s.st.fp, fn = s.st.fn;
  const rows = [
    ["status", `<span class="dot s-${esc(m.status)}" style="display:inline-block"></span> ${esc(m.status)}`],
    ["dataset", esc(s.dataset)], ["sample", esc(s.id)], ["index", s.index],
    ["backend", esc(m.backend)], ["model", esc(m.model)], ["effort", esc(m.effort)],
    ["refs", (m.refs || []).map(r => esc(r.split("/").pop())).join("<br>") || "none"],
    ["duration", m.duration_s != null ? m.duration_s + " s" : ""], ["finished", esc(m.finished)],
    ["stop reason", esc(m.stop_reason)],
    ["tokens in", `${u.input_tokens ?? 0} + cache read ${u.cache_read_input_tokens ?? 0} / write ${u.cache_creation_input_tokens ?? 0}`],
    ["tokens out", u.output_tokens ?? 0], ["cost", m.cost_usd != null ? "$" + m.cost_usd.toFixed(4) : ""],
    ["image", `${esc(JSON.stringify(im.sent_size))} · scale ${esc(JSON.stringify(im.scale))} · ${esc(im.encoding)}`],
    ["retries", (m.retries || []).length], ["request", esc(m.request_id)],
    ...(m.tool_calls ? [["tool calls", m.tool_calls.map(c => `<b>${esc(c.name)}</b>${c.is_error ? ' <span class="tag u">error</span>' : ""} ${c.duration_s != null ? "· " + c.duration_s + " s" : ""}<br>
      <span class="dim">in: ${esc(c.input)}<br>out: ${esc(c.output)}</span>`).join("<hr>")]] : []),
    ["outside frame", m.n_boxes_outside_frame ?? ""],
  ];
  $("info").innerHTML = `
    <h2>Quick check</h2>
    <div class="stats">
      <div class="stat"><b style="color:var(--pred)">${s.pred.length}</b><span>predicted</span></div>
      <div class="stat"><b style="color:var(--truth)">${s.truth ? s.truth.length : "–"}</b><span>truth</span></div>
      <div class="stat"><b>${tp}</b><span>matched</span></div>
      <div class="stat"><b>${fp}</b><span>extra</span></div>
      <div class="stat"><b>${fn ?? "–"}</b><span>missed</span></div>
    </div>
    <div class="note">Precision ${pct(s.a.P)} · recall ${pct(s.a.R)} · mean IoU ${f2(s.a.mIoU)} · class ok ${s.st.cls}/${tp}${s.st.cls !== s.st.clsS ? ` (strict ${s.st.clsS})` : ""}.
      Greedy box IoU ≥ ${minIou} for a quick look; use the evaluator for scores.</div>
    ${m.error ? `<div class="err">${esc(m.error)}</div>` : ""}
    <h2>Matches</h2>${matchTable(s)}
    <h2>Predicted objects</h2>${objTable(s.pred, "pred")}
    <h2>Ground truth</h2>${objTable(s.truth, "truth")}
    <h2>Run data</h2><table class="kv">${rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("")}</table>
    <details><summary>Raw response (${s.raw.length} chars)</summary><pre>${esc(s.raw) || "(empty)"}</pre></details>
    <details><summary>Prompt sent (${(s.prompt || "").length} chars)</summary><pre>${esc(s.prompt) || "(no prompt.txt: this sample ran before prompts were saved)"}</pre></details>`;
}

// ---- toggles / keys ----
function setToggle(t, v) {
  toggles[t] = v;
  document.body.classList.toggle("no-" + t, !v);
  document.querySelector(`[data-t="${t}"]`).classList.toggle("on", v);
}
Object.keys(toggles).forEach(t => { setToggle(t, toggles[t]);
  document.querySelector(`[data-t="${t}"]`).onclick = () => setToggle(t, !toggles[t]); });
$("prev").onclick = () => step(-1); $("next").onclick = () => step(1);
addEventListener("keydown", e => {
  if (e.target.matches("input,select")) return;
  const map = {p: "pred", t: "truth", b: "boxes", g: "polys", l: "labels"};
  if (e.key === "ArrowRight" || e.key === "j") step(1);
  else if (e.key === "ArrowLeft" || e.key === "k") step(-1);
  else if (e.key === "o") $("ovbtn").click();
  else if (e.key === "f") fit();
  else if (e.key === "1") $("one").click();
  else if (map[e.key]) setToggle(map[e.key], !toggles[map[e.key]]);
});

initFilters(); renderList();
if (!S.length) $("info").innerHTML = `<div class="empty">No samples in this test yet.</div>`;
else open(Math.max(0, S.findIndex(s => s.key === DATA.start)) );
</script></body></html>
"""
