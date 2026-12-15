const $ = s => document.querySelector(s);
const PAL = ['#e6194b','#3b82f6','#f59e0b','#10b981','#a855f7','#06b6d4','#ec4899','#84cc16','#f97316','#6366f1','#14b8a6','#eab308'];
const SUBS = ['all', 'pure', 'notcut', 'partial', 'covered'];
const SUBN = {all: 'All', pure: 'Pure', notcut: 'Not cut', partial: 'Partial', covered: 'Covered'};
const SUBC = {all: '#3b82f6', pure: '#10b981', notcut: '#8b5cf6', partial: '#f59e0b', covered: '#e6194b'};
const S = {runs: [], datasets: [], sel: new Set(), dsSel: new Set(), colors: {}, sort: {k: 'f1', d: -1}, lb: null, imgs: null,
           cur: null, hidden: new Set(), subset: 'all', tab: 'lb', lt: null, ltPick: null, ltSub: 'all', poly: false, hover: null, shapes: [], draft: null, viewsOn: new Set(), viewNames: ['all'], tlOff: new Set()};
try { (JSON.parse(localStorage.mc_sel || '[]')).forEach(x => S.sel.add(x)); } catch (e) {}

const userName = () => { try { return localStorage.mc_user || ''; } catch (e) { return ''; } };
const post = (u, b) => fetch(u, {method: 'POST', body: JSON.stringify(b), headers: {'X-User': encodeURIComponent(userName())}}).then(r => r.json());
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const pct = v => v == null ? '–' : (100 * v).toFixed(1) + ' %';
let timer;
const later = f => { clearTimeout(timer); timer = setTimeout(f, 250); };
const helpI = k => `<span class="help" data-help="${k}">?</span>`;
const oneSub = () => S.subset === 'side' ? 'all' : S.subset;

function params() {
  return {entries: [...S.sel], iou: +$('#iou').value, conf: $('#autoConf').checked ? null : +$('#conf').value,
          view: [...S.viewsOn], agnostic: $('#agn').checked, one_to_one: $('#o2o').checked, crop: $('#crop').checked, same: $('#same').checked, img_from: $('#imgFrom').value.trim() || null, img_to: $('#imgTo').value.trim() || null, datasets: [...S.dsSel]};
}
function colorOf(id) { if (!S.colors[id]) S.colors[id] = PAL[Object.keys(S.colors).length % PAL.length]; return S.colors[id]; }
const entryOf = id => S.runs.flatMap(r => r.entries).find(e => e.id === id);
const shortOf = id => { const e = entryOf(id); return e ? e.label : id; };

// ---- help popups ---------------------------------------------------------------------------------
const pop = $('#pop');
document.addEventListener('click', e => {
  const h = e.target.closest('.help');
  if (h) {
    e.preventDefault(); e.stopPropagation();
    const [t, body] = HELP[h.dataset.help] || ['?', 'No explanation written yet.'];
    if (!pop.hidden && pop.dataset.for === h.dataset.help + (h.dataset.n || '') && pop._el === h) { pop.hidden = true; return; }
    pop.innerHTML = `<b>${esc(t)}</b><div>${esc(body).replace(/\n/g, '<br>')}</div>`;
    pop.hidden = false; pop._el = h; pop.dataset.for = h.dataset.help + (h.dataset.n || '');
    const r = h.getBoundingClientRect(), w = pop.offsetWidth, hh = pop.offsetHeight;
    pop.style.left = Math.max(8, Math.min(innerWidth - w - 8, r.left - 20)) + 'px';
    pop.style.top = (r.bottom + hh + 12 > innerHeight ? Math.max(8, r.top - hh - 6) : r.bottom + 6) + 'px';
    return;
  }
  if (!e.target.closest('#pop')) pop.hidden = true;
}, true);
document.addEventListener('keydown', e => { if (e.key === 'Escape') pop.hidden = true; });

// ---- data loading --------------------------------------------------------------------------------
let poll;
async function load(refresh) {
  clearTimeout(poll);
  $('#status').textContent = refresh ? 'rescanning…' : 'loading…';
  const d = refresh ? await post('/api/refresh', {}) : await fetch('/api/runs').then(r => r.json());
  S.runs = d.runs; S.datasets = d.datasets; S.localCost = d.local_cost; drawRoots(d.sources);
  $('#warn').innerHTML = d.warnings.map(w => `<div class="w">${esc(w)}</div>`).join('');
  if (!d.pending) {
    const all = new Set(S.runs.flatMap(r => r.entries.map(e => e.id)));
    S.sel = new Set([...S.sel].filter(x => all.has(x)));
  }
  $('#dsList').innerHTML = S.datasets.map(ds => `<label><input type="checkbox" data-ds="${ds}" ${S.dsSel.has(ds) ? 'checked' : ''}> ${ds.replace(/^dataset/, 'd')}</label>`).join('') +
    '<div class="muted">none ticked = all datasets</div>';
  $('#status').textContent = d.pending ? `loading runs ${d.total - d.pending}/${d.total}…` : `${S.runs.length} runs`;
  renderRuns();
  if (d.pending) poll = setTimeout(() => { load(false); }, 2500);
  update(!d.pending);
}

function drawRoots(srcs) {
  const cur = $('#newSrc').value;
  $('#newSrc').innerHTML = srcs.map(s => `<option value="${esc(s.name)}" ${s.name === cur ? 'selected' : ''}>${esc(s.title)}</option>`).join('');
  $('#roots').innerHTML = srcs.flatMap(s => s.roots.map(r => `<div class="rt"><button data-rm="${esc(s.name)}" data-root="${esc(r)}" title="remove">×</button><span><b>${esc(s.title)}</b> ${esc(r)}</span></div>`)).join('');
}
async function rootCall(url, source, root) {
  $('#addMsg').textContent = '…';
  const d = await post(url, {source, root});
  if (d.error) { $('#addMsg').textContent = d.error; return; }
  $('#addMsg').textContent = ''; $('#newPath').value = '';
  load(false);
}

let selReg = [];
let opened = new Set(); try { opened = new Set(JSON.parse(localStorage.mc_open || '[]')); } catch (e) {}  // folders the user opened: everything else starts collapsed
function renderRuns() {
  const q = $('#filter').value.toLowerCase(), groups = new Map();
  const isShut = k => !q && !opened.has(k);   // a filter opens everything that matches
  const row = e => `<label class="ent"><input type="checkbox" data-e="${esc(e.id)}" ${S.sel.has(e.id) ? 'checked' : ''}>
      <span>${S.sel.has(e.id) ? `<i class="sw" style="background:${colorOf(e.id)}"></i>` : ''}${esc(e.short)} <span class="n">· ${e.n_images} img${e.has_letters ? ' · <b title="has letter data">Aa</b>' : ''}</span></span></label>`;
  // result folders form a tree (subfolders of the roots): a folder collapses together with everything below it
  const sele = es => es.filter(e => S.sel.has(e.id)).length;
  selReg = [];   // ids behind each folder's tick box (select / deselect every run in the folder)
  const allBox = ids => { selReg.push(ids); const k = ids.filter(i => S.sel.has(i)).length; return `<input type="checkbox" class="all" data-all="${selReg.length - 1}" ${k && k === ids.length ? 'checked' : ''} ${k && k < ids.length ? 'data-part="1"' : ''} title="tick / untick every run in this folder"> `; };
  const dirNode = (name, key) => ({name, key, items: [], dirs: new Map(), n: 0, sel: 0, ids: []});
  const runHtml = (it, depth) => {
    const {r, ents, segs} = it, rk = 'r:' + r.source + '/' + r.run_id;
    const one = r.entries.length === 1, folder = r.entries[0].folder || r.label;   // a folder with a single run still shows its folder
    const rowOf = e => one && e.short.startsWith(folder) ? row({...e, short: e.short.slice(folder.length).replace(/^[\s·]+/, '') || e.short}) : row(e);
    return `<div class="run sub ${isShut(rk) ? 'closed' : ''}"><div class="rl tg" data-tg="${esc(rk)}">${allBox(ents.map(e => e.id))}${esc(segs.length > 1 ? segs[segs.length - 1] : one ? folder : r.label)} <span class="n">(${sele(ents)}/${ents.length})</span></div><div class="gbody">${ents.map(rowOf).join('')}</div></div>`;
  };
  const nodeHtml = (node, depth) => {
    let inner = '';
    for (const it of node.items) inner += it.run ? runHtml(it, depth + 1) : nodeHtml(it, depth + 1);
    return depth === 0 ? inner : `<div class="run sub ${isShut(node.key) ? 'closed' : ''}"><div class="rl tg" data-tg="${esc(node.key)}">${allBox(node.ids)}${esc(node.name)} <span class="n">(${node.sel}/${node.n})</span></div><div class="gbody">${inner}</div></div>`;
  };
  const roots = new Map();
  for (const r of S.runs) {
    const ents = r.entries.filter(e => (r.label + ' ' + e.label + ' ' + e.short).toLowerCase().includes(q));
    if (!ents.length) continue;
    if (!groups.has(r.title)) { groups.set(r.title, {n: 0, sel: 0, html: '', ids: []}); roots.set(r.title, dirNode('', '')); }
    const g = groups.get(r.title); g.n += ents.length; g.sel += sele(ents); g.ids.push(...ents.map(e => e.id));
    const segs = (r.entries[0].folder || r.run_id).split('/');
    let node = roots.get(r.title); node.n += ents.length; node.sel += sele(ents); node.ids.push(...ents.map(e => e.id));
    for (let i = 0; i < segs.length - 1; i++) {
      const k = segs.slice(0, i + 1).join('/');
      if (!node.dirs.has(k)) { const d = dirNode(segs[i], 'd:' + r.source + '/' + k); node.dirs.set(k, d); node.items.push(d); }
      node = node.dirs.get(k); node.n += ents.length; node.sel += sele(ents); node.ids.push(...ents.map(e => e.id));
    }
    node.items.push({run: true, r, ents, segs});
  }
  for (const [title, g] of groups) g.html = nodeHtml(roots.get(title), 0);
  let html = '';
  for (const [title, g] of groups) { const gk = 'g:' + title;
    html += `<div class="grp ${isShut(gk) ? 'closed' : ''}"><div class="src tg" data-tg="${esc(gk)}">${allBox(g.ids)}${esc(title)} <span class="n">(${g.sel ? g.sel + ' selected / ' : ''}${g.n})</span></div><div class="gbody">${g.html}</div></div>`; }
  $('#runs').innerHTML = html || '<div class="muted">no runs</div>';
  document.querySelectorAll('#runs input[data-part]').forEach(x => { x.indeterminate = true; });
  $('#selCount').textContent = `(${S.sel.size} selected)`;
}

function update(fetchNow = true) {
  try { localStorage.mc_sel = JSON.stringify([...S.sel]); } catch (e) {}
  later(() => { renderRuns(); if (fetchNow !== false) refreshTab(true); });
}
async function refreshTab(refetch) {
  if (S.tab === 'lb' || S.tab === 'ch') { if (refetch || !S.lb) await leaderboard(); S.tab === 'lb' ? drawLb() : drawChart(); }
  else if (S.tab === 'lt') letters();
  else if (S.tab === 'im') images();
}

// ---- leaderboard ---------------------------------------------------------------------------------
async function leaderboard() {
  if (!S.sel.size) { S.lb = null; S.tl = null; $('#tlChart').innerHTML = ''; $('#bars').innerHTML = $('#tbl').innerHTML = '<p class="muted">Tick runs on the left to compare them.</p>'; $('#chBox').innerHTML = '<p class="muted">Tick runs on the left to compare them.</p>'; return; }
  $('#note').textContent = 'scoring…';
  [S.lb, S.tl] = await Promise.all([post('/api/leaderboard', params()), post('/api/timeline', params())]);
  $('#note').textContent = $('#same').checked ? `${S.lb.n_common} images in common` : '';
  S.viewNames = ['all', ...new Set(S.lb.rows.flatMap(r => Object.keys(r.stats.all.ds)))];
  drawViewMenu();
}
// leaderboard "View": tick datasets to combine them into one result set (d1 + d2 + d3); none or all ticked = overall
const dshort = v => v.replace(/^dataset/, 'd').split('_')[0];
const vname = v => v === 'all' ? 'overall' : v === 'sel' ? [...S.viewsOn].filter(d => S.viewNames.includes(d)).map(dshort).join('+') : dshort(v);
function curViews() { const on = S.viewNames.filter(v => v !== 'all' && S.viewsOn.has(v)); return [on.length && on.length < S.viewNames.length - 1 ? 'sel' : 'all']; }
function drawViewMenu() {
  $('#viewList').innerHTML = S.viewNames.filter(v => v !== 'all').map(v => `<label><input type="checkbox" data-view="${esc(v)}" ${S.viewsOn.has(v) ? 'checked' : ''}> ${esc(v)}</label>`).join('') + '<div class="muted">none (or all) ticked = overall</div>';
  const v = curViews()[0]; $('#viewSum').textContent = 'View: ' + (v === 'all' ? 'overall' : vname('sel'));
}
const stat = (row, sub, view) => { const d = row.stats[sub]; return view === 'all' ? d.all : view === 'sel' ? (d.view || d.all) : d.ds[view]; };

const COL_DEFAULT = ['p', 'r', "f1", 'tp', 'fp', 'fn', 'n_det', 'conf', 'ms', 'cost'];   // shown until the user picks others
let hideCols = null; try { hideCols = localStorage.mc_hide2 ? new Set(JSON.parse(localStorage.mc_hide2)) : null; } catch (e) {}
const COLS_ALL = [['n_gt', 'GT'], ['p', 'Precision'], ['r', 'Recall'], ['f1', 'F1'], ['cls_ok', 'Class reg.'], ['letter_acc', 'Letter acc.'], ['ap', 'AP'], ['tp', 'TP'], ['fp', 'FP'], ['fn', 'FN'], ['n_img', 'Images'], ['n_det', 'Detections'], ['conf', 'Conf'], ['ms', 'Avg. ms'], ['cost', 'Cost $'], ['cost_per_img', '$/img'], ['f1_per_cost', 'F1 / cost'], ['p_per_cost', 'Precision / cost'], ['r_per_cost', 'Recall / cost'], ['f1_per_cost_img', 'F1 / cost / img'], ['p_per_cost_img', 'Precision / cost / img'], ['r_per_cost_img', 'Recall / cost / img'], ['time_per_cost', 'Time / cost'], ['time_per_cost_img', 'Time / cost / img']];
if (!hideCols) hideCols = new Set(COLS_ALL.map(c => c[0]).filter(k => !COL_DEFAULT.includes(k)));
const colsShown = () => COLS_ALL.filter(c => !hideCols.has(c[0]));
const SIDE_COLS = [['n_gt', 'GT'], ['p', 'P'], ['r', 'R'], ['f1', 'F1']];
function fv(k, q) {
  if (q == null) return '–';
  if (k === 'ms') return q.toFixed(2);
  if (k === 'cost' || k === 'cost_per_img') return q === 0 || q >= (k === 'cost' ? 0.01 : 0.0001) ? q.toFixed(k === 'cost' ? 2 : 4) : q.toPrecision(2);
  if (k === 'cls_ok' || k === 'letter_acc') return (100 * q).toFixed(1) + '%';
  if (k === 'cost') return q.toFixed(2);
  if (k === 'cost_per_img') return q.toFixed(4);
  if (/_per_cost/.test(k)) return Math.abs(q) >= 100 ? Math.round(q).toLocaleString('en') : Math.abs(q) >= 10 ? q.toFixed(1) : q.toFixed(2);
  return Number.isInteger(q) ? q : q.toFixed(3);
}
function gtStat(view, sub) {   // the human labelling as a model that is always right
  const g = S.lb.gt && S.lb.gt[sub], c = S.lb.gt_cfg; if (!g || !c) return null;
  const src = view === 'all' ? g.all : view === 'sel' ? [...S.viewsOn].reduce((a, d) => { const x = g.ds[d]; if (x) { a.n_gt += x.n_gt; a.n_img += x.n_img; } return a; }, {n_gt: 0, n_img: 0}) : g.ds[view]; if (!src) return null;
  const per = c.cost_per_image * c.usd_per_unit, ms = c.sec_per_image * 1000, n = src.n_gt, cost = per * src.n_img, one = n ? 1 : null;
  return {p: one, r: one, f1: one, cls_ok: one, ap: null, tp: n, fp: 0, fn: 0, n_gt: n, n_img: src.n_img, n_det: n, conf: null, ms, cost, cost_per_img: per,
    f1_per_cost: one && cost ? 1 / cost : null, p_per_cost: one && cost ? 1 / cost : null, r_per_cost: one && cost ? 1 / cost : null,
    f1_per_cost_img: one && per ? 1 / per : null, p_per_cost_img: one && per ? 1 / per : null, r_per_cost_img: one && per ? 1 / per : null,
    time_per_cost: cost ? ms / cost : null, time_per_cost_img: per ? ms / per : null};
}
function gtRowHtml(view, sub, multi) {
  const s = gtStat(view, sub), c = S.lb.gt_cfg; if (!s) return '';
  const tip = `${c.label}: the human labelling of the dataset, shown as a model that is always right. ${c.taking_sec_per_image ? c.taking_sec_per_image + ' s taking + ' + c.classifying_sec_per_image + ' s classifying' : c.sec_per_image + ' s'} per image, ${c.cost_per_image} ${c.currency} per image${c.setup_cost ? ' (+ ' + c.setup_cost.toLocaleString('en') + ' ' + c.currency + ' setup, not included)' : ''}; 1 ${c.currency} = ${c.usd_per_unit} USD. Edit "ground_truth" in config.json.`;
  return `<tr class="gtrow" title="${esc(tip)}"><td>${esc(c.label)}${multi ? ' · ' + esc(vname(view)) : ''}</td>${colsShown().map(([k]) => `<td>${fv(k, s[k])}</td>`).join('')}</tr>`;
}
function drawLb() {
  if (!S.lb) return;
  const vws = curViews(), multi = vws.length > 1, m = $('#metric').value, side = S.subset === 'side', subs = side ? SUBS : [S.subset];
  const lab = x => multi ? `${x.r.label} · ${vname(x.view)}` : x.r.label;
  const rows = vws.flatMap(view => S.lb.rows.map(r => ({r, view, s: Object.fromEntries(subs.map(sb => [sb, stat(r, sb, view)]))})).filter(x => subs.some(sb => x.s[sb])));
  const sortVal = x => {
    if (S.sort.k === 'label') return x.r.label;
    const [sb, k] = S.sort.k.includes('.') ? S.sort.k.split('.') : [subs[0], S.sort.k];
    const v = (x.s[sb] || x.s[subs[0]] || {})[k]; return v == null ? -Infinity : v;
  };
  rows.sort((a, b) => { const vd = vws.indexOf(a.view) - vws.indexOf(b.view); if (vd) return vd; const x = sortVal(a), y = sortVal(b); return S.sort.d * (typeof x === 'string' ? x.localeCompare(y) : x - y); });
  const unit01 = ['f1', 'p', 'r', 'ap'].includes(m);
  const vals = rows.flatMap(x => subs.map(sb => x.s[sb] && x.s[sb][m]).filter(v => v != null));
  const top = unit01 ? 1 : Math.max(...vals, 1e-9);
  const fm = v => v == null ? '–' : fv(m, v);
  const bar = (v, c, thin) => `<span class="tr ${thin ? 'thin' : ''}"><span class="fl" style="width:${100 * (v || 0) / top}%;background:${c}"></span></span>`;
  const hint = ['f1', 'p'].includes(m) && (side || S.subset !== 'all') ? `<p class="muted">Why is “All” higher? Every false positive is charged to every subset, but each subset has fewer real objects, so precision and F1 drop in subsets. Switch Metric to <b>Recall</b> for a fair subset comparison. ${helpI('subset')}</p>` : '';
  $('#bars').innerHTML = hint + (side ? `<div class="legend">${SUBS.map(sb => `<span><i class="sw" style="background:${SUBC[sb]}"></i>${SUBN[sb]}</span>`).join('')}</div>` : '') +
    [...rows].sort((a, b) => (vws.indexOf(a.view) - vws.indexOf(b.view)) || (((b.s[subs[0]] || {})[m] ?? -1) - ((a.s[subs[0]] || {})[m] ?? -1))).map(x => side
      ? `<div class="bar multi"><span class="nm" title="${esc(lab(x))}"><i class="sw" style="background:${colorOf(x.r.id)}"></i>${esc(lab(x))}</span><span class="stk">${SUBS.map(sb => `<span class="bar sm">${bar(x.s[sb] && x.s[sb][m], SUBC[sb], true)}<span class="vl">${fm(x.s[sb] && x.s[sb][m])}</span></span>`).join('')}</span></div>`
      : `<div class="bar"><span class="nm" title="${esc(lab(x))}"><i class="sw" style="background:${colorOf(x.r.id)}"></i>${esc(lab(x))}</span>${bar(x.s[subs[0]][m], colorOf(x.r.id))}<span class="vl">${fm(x.s[subs[0]][m])}</span></div>`).join('');
  const arrow = k => S.sort.k === k ? (S.sort.d < 0 ? ' ▼' : ' ▲') : '';
  let head, body;
  if (side) {
    head = `<tr><th rowspan="2" data-k="label">Run / model</th>${SUBS.map(sb => `<th colspan="4" class="grp" style="border-bottom:3px solid ${SUBC[sb]}">${SUBN[sb]}</th>`).join('')}<th rowspan="2">Conf ${helpI('m_conf')}</th></tr><tr>` +
      SUBS.map(sb => SIDE_COLS.map(([k, n]) => `<th data-k="${sb}.${k}">${n}${arrow(sb + '.' + k)} ${helpI('m_' + (k === 'n_gt' ? 'n_gt' : k))}</th>`).join('')).join('') + '</tr>';
    body = rows.map(x => `<tr><td><i class="sw" style="background:${colorOf(x.r.id)}"></i>${esc(lab(x))}</td>` +
      SUBS.map(sb => SIDE_COLS.map(([k]) => `<td>${fv(k, x.s[sb] && x.s[sb][k])}</td>`).join('')).join('') + `<td>${fv('conf', x.s.all && x.s.all.conf)}</td></tr>`).join('');
  } else {
    head = `<tr><th data-k="label">Run / model${arrow('label')}</th>${colsShown().map(([k, n]) => `<th data-k="${k}">${n}${arrow(k)} ${helpI('m_' + k)}</th>`).join('')}</tr>`;
    body = vws.map(view => gtRowHtml(view, subs[0], multi) + rows.filter(x => x.view === view).map(x => `<tr><td><i class="sw" style="background:${colorOf(x.r.id)}"></i>${esc(lab(x))}</td>${colsShown().map(([k]) => `<td>${fv(k, x.s[subs[0]][k])}</td>`).join('')}</tr>`).join('')).join('');
  }
  $('#colsList').innerHTML = COLS_ALL.map(([k, n]) => `<label><input type="checkbox" data-col="${k}" ${hideCols.has(k) ? '' : 'checked'}> ${n}</label>`).join('');
  $('#colsBox').hidden = side;
  $('#tbl').innerHTML = `<div class="tbl-scroll"><table><thead>${head}</thead><tbody>${body}</tbody></table></div>
    <p class="muted">Subset: <b>${side ? 'all subsets' : SUBN[S.subset]}</b> ${helpI('subset')} · confidence sources use one cut-off per model; Claude has a single fixed result and no AP. In subsets, recall is the clean number (see ?).</p>
    ${S.localCost ? `<p class="muted">Cost of local runs (YOLOE / SAM 3) = measured time × ${S.localCost.gpu_watts} W (GPU runs) or ${S.localCost.cpu_watts} W (CPU runs) × ${S.localCost.price_per_kwh} ${esc(S.localCost.price_currency)}/kWh${S.localCost.usd_per_unit !== 1 ? ' × ' + S.localCost.usd_per_unit + ' USD per ' + esc(S.localCost.price_currency) : ''}; Claude costs are the API list-price equivalent. Edit "local_cost" in config.json.</p>` : ''}`;
  drawTimeline();
}

// ---- running average over the test run -----------------------------------------------------------
function runningSeries(r, sub, win, restart, metric, dsStarts, skip = true) {
  const [tp, fp, fn, fd] = r.counts[sub], n = r.idx.length, pts = [];
  const dsOf = new Array(n); let di = 0;
  for (let i = 0; i < n; i++) { while (di + 1 < dsStarts.length && r.idx[i] >= dsStarts[di + 1]) di++; dsOf[i] = di; }
  const cT = [0], cP = [0], cN = [0], cD = [0];
  for (let i = 0; i < n; i++) { cT.push(cT[i] + tp[i]); cP.push(cP[i] + fp[i]); cN.push(cN[i] + fn[i]); cD.push(cD[i] + fd[i]); }
  const dsCount = new Array(dsStarts.length).fill(0); for (let i = 0; i < n; i++) dsCount[dsOf[i]]++;
  const seg = Math.min(...dsCount.filter(c => c > 0)), warm = skip ? Math.min(25, Math.max(5, Math.round(seg / 4))) : 1;   // small runs: shorter warm-up (same with and without restart)
  let segStart = 0;
  for (let i = 0; i < n; i++) {
    if (i && dsOf[i] !== dsOf[i - 1]) segStart = restart ? i : segStart;
    let from = restart ? segStart : 0;
    if (win) from = Math.max(from, i - win + 1);
    if (i - from + 1 < Math.min(warm, win || warm)) continue;   // too few images behind the average: it only jumps around
    const T = cT[i + 1] - cT[from], F = cP[i + 1] - cP[from], N = cN[i + 1] - cN[from], D = cD[i + 1] - cD[from];
    // nothing right so far (no detections, or only wrong ones) counts as 0, not as "undefined": otherwise the line has gaps
    const some = T + F + D + N > 0;
    const p = T + F ? T / (T + F) : some ? 0 : null, rc = D + N ? D / (D + N) : some ? 0 : null;
    const v = metric === 'tp' ? T : metric === 'fp' ? F : metric === 'fn' ? N : metric === 'p' ? p : metric === 'r' ? rc : (p != null && rc != null ? (p + rc ? 2 * p * rc / (p + rc) : 0) : null);
    if (v != null) pts.push([r.idx[i], v]);
  }
  return pts;
}
function drawTimeline() {
  const box = $('#tlChart'), tl = S.tl; if (!tl || !tl.rows.length) { box.innerHTML = ''; return; }
  const sub = oneSub(), metric = $('#tlMetric').value, win = +$('#tlWin').value, restart = $('#tlRestart').checked, skip = $('#tlWarm').checked;
  // View: only the ticked datasets are tested, one after another (x positions are re-packed without the hidden ones)
  $('#tlViewList').innerHTML = S.tl.datasets.map(d => `<label><input type="checkbox" data-tl="${esc(d.name)}" ${S.tlOff.has(d.name) ? '' : 'checked'}> ${esc(d.name)}</label>`).join('');
  const keep = S.tl.datasets.filter(d => !S.tlOff.has(d.name));
  $('#tlViewSum').textContent = 'View: ' + (keep.length === S.tl.datasets.length ? 'all datasets' : keep.length ? keep.map(d => vname(d.name)).join(' + ') : 'none');
  if (!keep.length) { box.innerHTML = '<p class="muted">No dataset ticked in the View menu.</p>'; return; }
  const dsEnd = i => i + 1 < S.tl.datasets.length ? S.tl.datasets[i + 1].start : S.tl.n;
  const remap = []; let off = 0;   // global index range of each kept dataset -> packed position
  S.tl.datasets.forEach((d, i) => { if (!S.tlOff.has(d.name)) { remap.push({lo: d.start, hi: dsEnd(i), off}); off += dsEnd(i) - d.start; } });
  const mapIdx = ix => { for (const q of remap) if (ix >= q.lo && ix < q.hi) return ix - q.lo + q.off; return -1; };
  const tl2 = {n: off, datasets: keep.map(d => { const q = remap[keep.indexOf(d)]; return {...d, start: q.off, first_other: d.first_other == null ? null : d.first_other - q.lo + q.off}; }),
    rows: S.tl.rows.map(r => { const sel = r.idx.map((ix, j) => [mapIdx(ix), j]).filter(a => a[0] >= 0), cs = {};
      for (const sb of Object.keys(r.counts)) cs[sb] = r.counts[sb].map(arr => sel.map(a => arr[a[1]]));
      return {...r, idx: sel.map(a => a[0]), counts: cs, full: r.idx.length}; })};
  const starts = tl2.datasets.map(d => d.start);
  let series;
  if (metric === 'ap' || metric === 'cls_ok') {   // these need the scorer: calculated by the server for the images behind each point
    const key = JSON.stringify([params(), sub, win, restart, [...S.tlOff]]);
    if (!S.tlg || S.tlg.key !== key) {
      box.innerHTML = '<p class="muted">Calculating ' + (metric === 'ap' ? 'AP' : 'class recognition') + '…</p>';
      if (S.tlgKey !== key) { S.tlgKey = key; post('/api/graph', {...params(), subset: sub, tl_win: win, tl_restart: restart, tl_off: [...S.tlOff]}).then(d => { S.tlg = {key, d}; drawTimeline(); }).catch(() => { S.tlgKey = null; }); }
      return;
    }
    const dsOfPos = x => { let k = 0; while (k + 1 < starts.length && x >= starts[k + 1]) k++; return k; };
    series = S.tlg.d.rows.map(r => {
      const pos = r.idx.map(mapIdx), cnt = new Array(starts.length).fill(0); pos.forEach(x => { if (x >= 0) cnt[dsOfPos(x)]++; });
      const seg = Math.min(...cnt.filter(c => c > 0)), warm = skip ? Math.min(25, Math.max(5, Math.round(seg / 4))) : 1, pts = [];
      let c = 0, prevD = -1;
      pos.forEach((x, j) => { if (x < 0) return; const d = dsOfPos(x); if (d !== prevD) { if (restart) c = 0; prevD = d; } c++;
        if (c < Math.min(warm, win || warm)) return; const v = r[metric][j]; if (v != null) pts.push([x, v]); });
      return {r, pts};
    }).filter(s => s.pts.length);
  } else series = tl2.rows.map(r => ({r, pts: runningSeries(r, sub, win, restart, metric, starts, skip)})).filter(s => s.pts.length);
  if (!series.length) { box.innerHTML = '<p class="muted">No data.</p>'; return; }
  const vals = series.flatMap(s => s.pts.map(p => p[1]));
  const cnt = ['tp', 'fp', 'fn'].includes(metric);   // counts: 0 .. largest value; the rest are 0..1 scores
  const ymin = cnt ? 0 : Math.max(0, Math.floor((Math.min(...(vals.length ? vals : [0])) - 0.02) * 20) / 20);
  const mname = {f1: 'F1', p: 'Precision', r: 'Recall', ap: 'AP', cls_ok: 'Class reg.', tp: 'TP', fp: 'FP', fn: 'FN'}[metric];
  const f = frame({xmin: 0, xmax: tl2.n, ymin, ymax: cnt ? niceMax(Math.max(...vals, 1)) : 1, xl: 'images tested, in test order (datasets one after another)', yl: (win ? `${mname}, last ${win} images` : cnt ? `${mname}, running total` : `${mname}, running average`) + (restart ? ' (restarts per dataset)' : '')});
  let g = '';
  tl2.datasets.forEach((d, i) => {
    const x = f.X(d.start), x2 = f.X(i + 1 < tl2.datasets.length ? tl2.datasets[i + 1].start : tl2.n);
    if (i) g += `<line x1="${x}" y1="14" x2="${x}" y2="${f.H - 50}" stroke="var(--mut)" stroke-dasharray="5 4" stroke-width="1.2"/>`;
    g += `<text x="${(x + x2) / 2}" y="28" text-anchor="middle" class="tick" style="font-weight:600" stroke="var(--panel)" stroke-width="5" paint-order="stroke">${esc(d.name.replace(/^dataset/, 'd').split('_')[0])}</text>`;
  });
  tl2.datasets.forEach(d => {   // first image with a non-primary object
    if (d.first_other == null) return;
    const x = f.X(d.first_other + 1);
    g += `<line x1="${x}" y1="38" x2="${x}" y2="${f.H - 50}" stroke="#f59e0b" stroke-width="1.4" stroke-dasharray="2 3"><title>First non-primary object in ${esc(d.name)}: ${esc(d.first_other_class)} (image ${d.first_other + 1})</title></line><polygon points="${x - 5},36 ${x + 5},36 ${x},44" fill="#f59e0b"><title>First non-primary object in ${esc(d.name)}: ${esc(d.first_other_class)} (image ${d.first_other + 1})</title></polygon>`;
  });
  g += `<clipPath id="tlclip"><rect x="62" y="14" width="776" height="396"/></clipPath><g clip-path="url(#tlclip)">`;
  for (const s of series) {
    const c = colorOf(s.r.id), last = s.pts[s.pts.length - 1];
    const dsOfIdx = ix => { let k = 0; while (k + 1 < starts.length && ix >= starts[k + 1]) k++; return k; };
    const segs = [];   // restart on: one line per dataset, so nothing connects across a dataset border
    for (const p of s.pts) { const d = restart ? dsOfIdx(p[0]) : 0, sg = segs[segs.length - 1]; if (sg && sg.d === d) sg.p.push(p); else segs.push({d, p: [p]}); }
    g += segs.map(sg => `<polyline fill="none" stroke="${c}" stroke-width="2" stroke-linejoin="round" points="${sg.p.map(p => f.X(p[0] + 1).toFixed(1) + ',' + f.Y(p[1]).toFixed(1)).join(' ')}"><title>${esc(s.r.label)}</title></polyline>`).join('') +
         `<circle cx="${f.X(last[0] + 1)}" cy="${f.Y(last[1])}" r="3.5" fill="${c}"><title>${esc(s.r.label)}: ${last[1].toFixed(3)} at the end</title></circle>`;
  }
  g += '</g>';
  box.innerHTML = `<p class="muted">Subset: ${SUBN[sub]} · each model at its own operating point · the grey dashed lines mark where the dataset switches · orange ▼ = first image with a non-primary object${tl2.rows.some(r => r.idx.length < tl2.n) ? ' · runs covering fewer images end early' : ''}</p>` + wrapSvg(f, g) +
    legend(series.map(s => [colorOf(s.r.id), `${s.r.label} (${fv(metric, s.pts[s.pts.length - 1][1])})`]));
}

// ---- charts --------------------------------------------------------------------------------------
const CH_METRICS = [['f1', 'F1'], ['p', 'Precision'], ['r', 'Recall'], ['cls_ok', 'Class reg.'], ['letter_acc', 'Letter acc.'], ['ap', 'AP'], ['ms', 'Time / img (ms)'], ['cost_per_img', 'Cost / img ($)'], ['n_det', 'Detections'], ['fp', 'FP'], ['fn', 'FN'], ['tp', 'TP'], ['f1_per_cost', 'F1 / cost'], ['p_per_cost', 'Prec / cost'], ['r_per_cost', 'Recall / cost'], ['f1_per_cost_img', 'F1 / cost / img'], ['p_per_cost_img', 'Prec / cost / img'], ['r_per_cost_img', 'Recall / cost / img'], ['time_per_cost', 'Time / cost'], ['time_per_cost_img', 'Time / cost / img']];
function frame(o) {
  const W = 860, H = 460, L = 62, R = 22, T = 14, B = 50;
  const X = v => L + (v - o.xmin) / (o.xmax - o.xmin || 1) * (W - L - R), Y = v => H - B - (v - o.ymin) / (o.ymax - o.ymin || 1) * (H - T - B);
  const tk = (a, b, n) => Array.from({length: n + 1}, (_, i) => a + (b - a) * i / n);
  const nf = v => Math.abs(v) >= 100 ? Math.round(v) : Math.abs(v) >= 10 ? v.toFixed(1) : +v.toFixed(2);
  let g = '';
  tk(o.xmin, o.xmax, 5).forEach(v => { g += `<line class="grid" x1="${X(v)}" y1="${T}" x2="${X(v)}" y2="${H - B}"/><text class="tick" x="${X(v)}" y="${H - B + 16}" text-anchor="middle">${nf(v)}</text>`; });
  tk(o.ymin, o.ymax, 5).forEach(v => { g += `<line class="grid" x1="${L}" y1="${Y(v)}" x2="${W - R}" y2="${Y(v)}"/><text class="tick" x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${nf(v)}</text>`; });
  g += `<text class="axl" x="${(L + W - R) / 2}" y="${H - 8}" text-anchor="middle">${esc(o.xl)}</text><text class="axl" transform="translate(14 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">${esc(o.yl)}</text>`;
  return {X, Y, g, W, H};
}
const wrapSvg = (f, inner) => `<svg class="chart" viewBox="0 0 ${f.W} ${f.H}">${f.g}${inner}</svg>`;
const legend = items => `<div class="legend">${items.map(([c, t]) => `<span><i class="sw" style="background:${c}"></i>${esc(t)}</span>`).join('')}</div>`;
const niceMax = v => { if (v <= 0) return 1; const p = Math.pow(10, Math.floor(Math.log10(v))); const f = v / p; return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p; };

function groupedBars(rows, series, metricName, unit01, getv) {
  const mx = unit01 ? 1 : Math.max(1e-9, ...rows.flatMap(r => series.map(s => getv(r, s.key) || 0)));
  const fm = v => v == null ? '–' : fv(metricName, v);
  return legend(series.map(s => [s.color, s.name])) + rows.map(r => `<div class="bar multi"><span class="nm" title="${esc(r.label)}"><i class="sw" style="background:${colorOf(r.id)}"></i>${esc(r.label)}</span><span class="stk">` +
    series.map(s => { const v = getv(r, s.key); return `<span class="bar sm"><span class="tr thin"><span class="fl" style="width:${100 * (v || 0) / mx}%;background:${s.color}"></span></span><span class="vl">${fm(v)}</span></span>`; }).join('') + '</span></div>').join('');
}

// box plot of the per-image values (server: /api/boxplot, the same numbers as the "Box plot" CSV export)
function drawBox(box, sub) {
  const key = JSON.stringify([params(), sub]);
  if (!S.bx || S.bx.key !== key) {
    box.innerHTML = '<p class="muted">Calculating…</p>';
    if (S.bxKey !== key) { S.bxKey = key; post('/api/boxplot', {...params(), subset: sub}).then(d => { S.bx = {key, d}; drawChart(); }).catch(() => { S.bxKey = null; }); }
    return;
  }
  const H = S.bx.d.head, ix = n => H.indexOf(n), rows = S.bx.d.rows;
  const grps = [...new Set(rows.map(r => r[ix('group')]))];
  const gsel = $('#chGrp'), want = gsel.value || 'ALL';
  if (gsel.dataset.have !== grps.join('|')) { gsel.innerHTML = grps.map(g => `<option value="${esc(g)}">${g === 'ALL' ? 'all datasets' : esc(g.replace(/^dataset/, 'd'))}</option>`).join(''); gsel.dataset.have = grps.join('|'); }
  gsel.value = grps.includes(want) ? want : 'ALL';
  const met = $('#chBxM').value, grp = gsel.value;
  const data = rows.filter(r => r[ix('metric')] === met && r[ix('group')] === grp && r[ix('n_images')] > 0)
    .map(r => ({id: r[ix('entry_id')], label: r[ix('label')], n: r[ix('n_images')], mn: r[ix('min')], wl: r[ix('whisker_low')], q1: r[ix('q1')], md: r[ix('median')], q3: r[ix('q3')], wh: r[ix('whisker_high')], mx: r[ix('max')], mean: r[ix('mean')], out: r[ix('n_outliers')]}));
  if (!data.length) { box.innerHTML = '<p class="muted">No values for this metric.</p>'; return; }
  const isT = met === 'time_ms', fmt = v => isT ? fv('ms', v) : v.toFixed(3);
  const xmax = isT ? niceMax(Math.max(...data.map(d => d.mx)) * 1.03) : 1, W = 860, L = 20, R = 22, rowH = 44, T = 10, B = 40, Hh = T + data.length * rowH + B;
  const X = v => L + v / xmax * (W - L - R);
  let g = '';
  for (let i = 0; i <= 5; i++) { const v = xmax * i / 5; g += `<line class="grid" x1="${X(v)}" y1="${T}" x2="${X(v)}" y2="${Hh - B}"/><text class="tick" x="${X(v)}" y="${Hh - B + 16}" text-anchor="middle">${isT ? Math.round(v) : +v.toFixed(2)}</text>`; }
  g += `<text class="axl" x="${(L + W - R) / 2}" y="${Hh - 6}" text-anchor="middle">${isT ? 'time per image (ms)' : $('#chBxM').selectedOptions[0].text + ' per image'}</text>`;
  data.forEach((d, i) => {
    const c = colorOf(d.id), y = T + i * rowH, cy = y + 28, h = 14;
    const tip = `${d.label}
${d.n} images
min ${fmt(d.mn)} · whisker ${fmt(d.wl)}–${fmt(d.wh)} · max ${fmt(d.mx)}
Q1 ${fmt(d.q1)} · median ${fmt(d.md)} · Q3 ${fmt(d.q3)}
mean ${fmt(d.mean)} · outliers ${d.out}`;
    g += `<g><title>${esc(tip)}</title><text class="tick" x="${L}" y="${y + 12}" style="font-size:11px">${esc(d.label)}  (median ${fmt(d.md)})</text>` +
      `<line x1="${X(d.wl)}" y1="${cy}" x2="${X(d.wh)}" y2="${cy}" stroke="${c}" stroke-width="2"/><line x1="${X(d.wl)}" y1="${cy - 6}" x2="${X(d.wl)}" y2="${cy + 6}" stroke="${c}" stroke-width="2"/><line x1="${X(d.wh)}" y1="${cy - 6}" x2="${X(d.wh)}" y2="${cy + 6}" stroke="${c}" stroke-width="2"/>` +
      `<rect x="${X(d.q1)}" y="${cy - h / 2}" width="${Math.max(1, X(d.q3) - X(d.q1))}" height="${h}" fill="${c}" fill-opacity=".35" stroke="${c}" stroke-width="2"/>` +
      `<line x1="${X(d.md)}" y1="${cy - h / 2}" x2="${X(d.md)}" y2="${cy + h / 2}" stroke="${c}" stroke-width="3.5"/>` +
      `<polygon points="${X(d.mean)},${cy - 5} ${X(d.mean) + 5},${cy} ${X(d.mean)},${cy + 5} ${X(d.mean) - 5},${cy}" fill="#fff" stroke="${c}" stroke-width="1.5"/>` +
      (d.mn < d.wl ? `<circle cx="${X(d.mn)}" cy="${cy}" r="3" fill="none" stroke="${c}"/>` : '') + (d.mx > d.wh ? `<circle cx="${X(d.mx)}" cy="${cy}" r="3" fill="none" stroke="${c}"/>` : '') + '</g>';
  });
  box.innerHTML = `<p class="muted">Subset: ${SUBN[sub]} · box = Q1–Q3, thick line = median, diamond = mean, whiskers = furthest value within 1.5 × IQR, circles = min / max beyond the whiskers · every image is one value (precision, recall and F1 skip images where they are undefined)</p>` +
    `<svg class="chart" viewBox="0 0 ${W} ${Hh}">${g}</svg>`;
}

// histogram of the same per-image values (server: /api/hist = the "Histogram" CSV export)
function drawHist(box, sub) {
  const bins = $('#chBins').value === '1s' ? '1s' : +$('#chBins').value, key = JSON.stringify([params(), sub, bins]);
  if (!S.hs || S.hs.key !== key) {
    box.innerHTML = '<p class="muted">Calculating…</p>';
    if (S.hsKey !== key) { S.hsKey = key; post('/api/hist', {...params(), subset: sub, bins}).then(d => { S.hs = {key, d}; drawChart(); }).catch(() => { S.hsKey = null; }); }
    return;
  }
  const H = S.hs.d.head, ix = n => H.indexOf(n), rows = S.hs.d.rows;
  const grps = [...new Set(rows.map(r => r[ix('group')]))];
  const gsel = $('#chGrp'), want = gsel.value || 'ALL';
  if (gsel.dataset.have !== grps.join('|')) { gsel.innerHTML = grps.map(g => `<option value="${esc(g)}">${g === 'ALL' ? 'all datasets' : esc(g.replace(/^dataset/, 'd'))}</option>`).join(''); gsel.dataset.have = grps.join('|'); }
  gsel.value = grps.includes(want) ? want : 'ALL';
  const met = $('#chBxM').value, grp = gsel.value, isT = met === 'time_ms';
  const sel = rows.filter(r => r[ix('metric')] === met && r[ix('group')] === grp && r[ix('n_images')] > 0);
  if (!sel.length) { box.innerHTML = '<p class="muted">No values for this metric.</p>'; return; }
  const by = new Map();
  for (const r of sel) { if (!by.has(r[ix('entry_id')])) by.set(r[ix('entry_id')], {id: r[ix('entry_id')], label: r[ix('label')], n: r[ix('n_images')], b: []}); by.get(r[ix('entry_id')]).b.push({lo: r[ix('bin_from')], hi: r[ix('bin_to')], c: r[ix('count')], s: r[ix('share')]}); }
  const ms = [...by.values()], top = ms[0].b[ms[0].b.length - 1].hi, ymax = niceMax(Math.max(...ms.flatMap(m => m.b.map(x => x.s))) * 1.05 * 100) / 100;
  const f = frame({xmin: 0, xmax: top, ymin: 0, ymax, xl: isT ? 'time per image (ms)' : $('#chBxM').selectedOptions[0].text + ' per image', yl: 'share of images'});
  let g = '';
  for (const m of ms) {
    const c = colorOf(m.id), pts = [];
    for (const x of m.b) pts.push([f.X(x.lo), f.Y(x.s)], [f.X(x.hi), f.Y(x.s)]);
    g += `<polygon points="${f.X(0)},${f.Y(0)} ${pts.map(p => p.join(',')).join(' ')} ${f.X(top)},${f.Y(0)}" fill="${c}" fill-opacity=".12" stroke="none"/>` +
      `<polyline fill="none" stroke="${c}" stroke-width="2" stroke-linejoin="round" points="${pts.map(p => p.join(',')).join(' ')}"><title>${esc(m.label)} (${m.n} images)</title></polyline>`;
    g += m.b.map(x => `<rect x="${f.X(x.lo)}" y="${f.Y(ymax)}" width="${Math.max(1, f.X(x.hi) - f.X(x.lo))}" height="${f.Y(0) - f.Y(ymax)}" fill="transparent"><title>${esc(m.label)}
${isT ? Math.round(x.lo) + '–' + Math.round(x.hi) + ' ms' : x.lo.toFixed(2) + '–' + x.hi.toFixed(2)}: ${x.c} images (${(100 * x.s).toFixed(1)} %)</title></rect>`).join('');
  }
  box.innerHTML = `<p class="muted">Subset: ${SUBN[sub]} · ${bins === '1s' ? (isT ? '1 second bins' : '20 equal bins (1 second bins apply to time only)') : bins + ' equal bins'}, the same for every model · height = share of the model's images in the bin (hover for the count) · precision, recall and F1 skip images where they are undefined</p>` +
    wrapSvg(f, g) + legend(ms.map(m => [colorOf(m.id), `${m.label} (${m.n} images)`]));
}

function drawChart() {
  const box = $('#chBox'); if (!S.lb) return;
  const type = $('#chType').value, m = $('#chMetric').value, sub = oneSub();
  $('#chHelp').dataset.help = 'ch_' + (type === 'curve' ? 'curve' : type);
  for (const [id, show] of [['chMetricBox', ['bars_sub', 'bars_ds'].includes(type)], ['chXBox', type === 'scatter'], ['chYBox', type === 'scatter' || type === 'curve'], ['chBxBox', type === 'box' || type === 'hist'], ['chGrpBox', type === 'box' || type === 'hist'], ['chBinBox', type === 'hist']]) $('#' + id).hidden = !show;
  if (type === 'box') { drawBox(box, sub); return; }
  if (type === 'hist') { drawHist(box, sub); return; }
  const rows = S.lb.rows, st = (r, s = sub) => stat(r, s, 'all');
  if (type === 'bars_pr') {
    box.innerHTML = `<p class="muted">Subset: ${SUBN[sub]} · all datasets</p>` + groupedBars(rows, [{key: 'p', name: 'Precision', color: '#3b82f6'}, {key: 'r', name: 'Recall', color: '#10b981'}, {key: 'f1', name: 'F1', color: '#f59e0b'}], 'f1', true, (r, k) => st(r)[k]);
  } else if (type === 'bars_sub') {
    box.innerHTML = groupedBars(rows, SUBS.map(s => ({key: s, name: SUBN[s], color: SUBC[s]})), m, ['f1', 'p', 'r', 'ap'].includes(m), (r, k) => st(r, k)[m]);
  } else if (type === 'bars_ds') {
    const dss = [...new Set(rows.flatMap(r => Object.keys(r.stats[sub].ds)))];
    box.innerHTML = `<p class="muted">Subset: ${SUBN[sub]}</p>` + groupedBars(rows, dss.map((d, i) => ({key: d, name: d.replace(/^dataset/, 'd'), color: PAL[(i * 2 + 1) % PAL.length]})), m, ['f1', 'p', 'r', 'ap'].includes(m), (r, k) => (r.stats[sub].ds[k] || {})[m]);
  } else if (type === 'scatter') {
    const xk = $('#chX').value, yk = $('#chY').value;
    const pts = rows.map(r => ({r, x: st(r)[xk], y: st(r)[yk]})).filter(p => p.x != null && p.y != null);
    if (!pts.length) { box.innerHTML = '<p class="muted">No model has both values (e.g. AP and cost are missing for some).</p>'; return; }
    const f = frame({xmin: 0, xmax: niceMax(Math.max(...pts.map(p => p.x)) * 1.05), ymin: 0, ymax: ['f1', 'p', 'r', 'ap'].includes(yk) ? 1 : niceMax(Math.max(...pts.map(p => p.y)) * 1.05), xl: CH_METRICS.find(a => a[0] === xk)[1], yl: CH_METRICS.find(a => a[0] === yk)[1]});
    box.innerHTML = `<p class="muted">Subset: ${SUBN[sub]} · each point is one model</p>` + wrapSvg(f, pts.map(p => `<circle cx="${f.X(p.x)}" cy="${f.Y(p.y)}" r="7" fill="${colorOf(p.r.id)}" stroke="#fff" stroke-width="1.5"><title>${esc(p.r.label)}\n${xk}: ${fv(xk, p.x)}\n${yk}: ${fv(yk, p.y)}</title></circle>`).join('')) + legend(pts.map(p => [colorOf(p.r.id), p.r.label]));
  } else { // curve / pr
    const rc = rows.filter(r => r.has_conf && st(r).curve);
    const yk = type === 'curve' ? $('#chY').value : 'p', yi = {p: 1, r: 2, f1: 3}[['p', 'r', 'f1'].includes(yk) ? yk : 'f1'];
    const f = type === 'curve' ? frame({xmin: 0, xmax: 1, ymin: 0, ymax: 1, xl: 'confidence cut-off', yl: {1: 'Precision', 2: 'Recall', 3: 'F1'}[yi]})
      : frame({xmin: 0, xmax: 1, ymin: 0, ymax: 1, xl: 'Recall', yl: 'Precision'});
    let g = '';
    for (const r of rc) {
      const c = colorOf(r.id), cur = st(r).curve, s = st(r);
      const pts = cur.map(a => type === 'curve' ? [f.X(a[0]), f.Y(a[yi])] : [f.X(a[2]), f.Y(a[1])]);
      g += `<polyline fill="none" stroke="${c}" stroke-width="2.2" points="${pts.map(p => p.join(',')).join(' ')}"><title>${esc(r.label)}</title></polyline>`;
      const a = cur.find(x => x[0] === s.conf);
      if (a) g += `<circle cx="${type === 'curve' ? f.X(a[0]) : f.X(a[2])}" cy="${type === 'curve' ? f.Y(a[yi]) : f.Y(a[1])}" r="5" fill="${c}" stroke="#fff" stroke-width="1.5"/>`;
    }
    if (type === 'pr') for (const r of rows.filter(r => !r.has_conf)) { const s = st(r); if (s.p != null) g += `<rect x="${f.X(s.r) - 6}" y="${f.Y(s.p) - 6}" width="12" height="12" fill="${colorOf(r.id)}" stroke="#fff" stroke-width="1.5"><title>${esc(r.label)}\nP ${fv('p', s.p)}  R ${fv('r', s.r)}</title></rect>`; }
    box.innerHTML = `<p class="muted">Subset: ${SUBN[sub]} · dot = cut-off in use${type === 'pr' ? ' · square = model without confidence' : ''}${rc.length || type === 'pr' ? '' : ' · no selected model has confidence scores'}</p>` + wrapSvg(f, g) +
      legend(rows.filter(r => r.has_conf || type === 'pr').map(r => [colorOf(r.id), r.label]));
  }
}

// ---- letters -------------------------------------------------------------------------------------
const letterRange = Array.from({length: 26}, (_, i) => String.fromCharCode(65 + i));
async function letters() {
  if (!S.sel.size) { $('#ltSum').innerHTML = '<p class="muted">Tick runs on the left.</p>'; $('#ltDetail').innerHTML = $('#ltCross').innerHTML = ''; return; }
  $('#note').textContent = 'scoring letters…';
  S.lt = await post('/api/letters', {...params(), subset: S.subset});
  $('#note').textContent = '';
  drawLetters();
}
function verdict(a) { return a == null ? ['–', ''] : a >= .9 ? ['good', 'good'] : a >= .7 ? ['fair', 'fair'] : ['weak', 'weak']; }
function drawLetters() {
  const d = S.lt; if (!d) return;
  const side = d.subset === 'side';
  const detSub = side ? S.ltSub : d.subset;
  const rowsD = side ? d.rows_by_sub[detSub] : d.rows;   // rows used for the detail views
  $('#ltNote').textContent = ` subset: ${side ? 'all subsets' : SUBN[d.subset]}`;
  if (!d.rows.length) {
    $('#ltSum').innerHTML = '<p class="muted">None of the selected runs has letter data. Tick runs marked <b>Aa</b> (results that contain a "letter" field, e.g. Claude runs with a letter prompt). YOLOE/SAM 3 only detect classes, so they have no letters.</p>' + (d.skipped.length ? `<p class="muted">Without letters: ${d.skipped.map(esc).join(', ')}</p>` : '');
    $('#ltPickRow').hidden = true; $('#ltDetail').innerHTML = $('#ltCross').innerHTML = ''; return;
  }
  const pcts = ['answer_rate', 'acc_detected', 'acc_overall', 'false_letter_rate', 'top1_share'];
  const fmt = (k, v) => v == null ? '–' : pcts.includes(k) ? pct(v) : v;
  if (side) {
    const sc = [['n_gt_letter', 'Objects'], ['detected', 'Found'], ['acc_detected', 'Acc. of found'], ['acc_overall', 'Acc. overall']];
    $('#ltSum').innerHTML = `<table><thead><tr><th rowspan="2">Model</th>${SUBS.map(sb => `<th colspan="4" class="grp" style="border-bottom:3px solid ${SUBC[sb]}">${SUBN[sb]}</th>`).join('')}</tr><tr>` +
      SUBS.map(() => sc.map(([k, n]) => `<th>${n}</th>`).join('')).join('') + '</tr></thead><tbody>' +
      d.rows.map((r, i) => `<tr><td><i class="sw" style="background:${colorOf(r.id)}"></i>${esc(r.label)}</td>` + SUBS.map(sb => { const x = d.rows_by_sub[sb][i]; return sc.map(([k]) => `<td>${fmt(k, x[k])}</td>`).join(''); }).join('') + '</tr>').join('') + '</tbody></table>' +
      `<p class="muted">Objects = letter bricks in the subset; Found = detected (box matched); the two accuracies are explained under <b>?</b> in the single-subset view. ${helpI('l_acc_found')} ${helpI('l_acc_all')}</p>`;
  } else {
    const cols = [['n_gt_letter', 'Letter objects', 'l_n'], ['detected', 'Found', 'l_found'], ['answer_rate', 'Answered', 'l_answered'], ['correct', 'Correct', null], ['acc_detected', 'Accuracy of found', 'l_acc_found'], ['acc_overall', 'Accuracy overall', 'l_acc_all'], ['false_letter_rate', 'False letters', 'l_false'], ['top1_share', 'Error concentration', 'l_top1']];
    $('#ltSum').innerHTML = `<table><thead><tr><th>Model</th>${cols.map(([k, n, h]) => `<th>${n} ${h ? helpI(h) : ''}</th>`).join('')}<th>Verdict ${helpI('l_verdict')}</th></tr></thead><tbody>` +
      d.rows.map(r => { const [vt, vc] = verdict(r.acc_detected); return `<tr><td><i class="sw" style="background:${colorOf(r.id)}"></i>${esc(r.label)}</td>${cols.map(([k]) => `<td>${fmt(k, r[k])}</td>`).join('')}<td><span class="vd ${vc}">${vt}</span></td></tr>`; }).join('') + '</tbody></table>';
  }
  $('#ltSum').innerHTML += (d.skipped.length ? `<p class="muted">No letter data (not shown): ${d.skipped.map(esc).join(', ')}</p>` : '') +
    '<p class="muted">Letters are judged on bricks the model found, matched by box only (the class name is ignored), so a model that calls a lettered brick “2x2 brick” still gets credit for the letter.</p>';
  $('#ltPickRow').hidden = false;
  $('#ltSubBox').hidden = !side; $('#ltSub').value = S.ltSub;
  if (!rowsD.find(r => r.id === S.ltPick)) S.ltPick = rowsD[0].id;
  $('#ltPick').innerHTML = rowsD.map(r => `<option value="${esc(r.id)}" ${r.id === S.ltPick ? 'selected' : ''}>${esc(r.label)}</option>`).join('');
  S.ltRows = rowsD;
  drawLetterDetail();
  // letter × model accuracy table
  const present = letterRange.filter(L => rowsD.some(r => r.per_letter[L]));
  $('#ltCross').innerHTML = `<h4>Accuracy per letter and model${side ? ' (' + SUBN[detSub] + ')' : ''} ${helpI('l_cross')}</h4><div class="scroll"><table class="cross"><thead><tr><th>Letter</th>${rowsD.map(r => `<th title="${esc(r.label)}">${esc(r.short.length > 22 ? r.short.slice(0, 21) + '…' : r.short)}</th>`).join('')}</tr></thead><tbody>` +
    present.map(L => `<tr><td><b>${L}</b></td>${rowsD.map(r => { const p = r.per_letter[L]; return p ? `<td style="background:${heat(p.acc)}" title="${p.correct}/${p.n}">${Math.round(100 * p.acc)}% <span class="muted">(${p.n})</span></td>` : '<td class="muted">–</td>'; }).join('')}</tr>`).join('') + '</tbody></table></div>';
}
const heat = a => `rgba(${a < .5 ? '230,25,75' : '31,168,79'},${a < .5 ? (0.55 - a) * 1.1 : (a - 0.3) * .7})`;
function drawLetterDetail() {
  const r = (S.ltRows || S.lt.rows).find(x => x.id === S.ltPick); if (!r) return;
  const per = r.per_letter, Ls = letterRange.filter(L => per[L]);
  const bars = Ls.map(L => { const p = per[L]; return `<div class="lrow" title="${p.correct}/${p.n} correct${p.top_wrong ? '; most often read as ' + p.top_wrong + ' (' + p.top_wrong_n + '×)' : ''}"><b>${L}</b><span class="tr thin"><span class="fl" style="width:${100 * p.acc}%;background:${p.acc >= .9 ? '#1fa84f' : p.acc >= .7 ? '#f59e0b' : '#e6194b'}"></span></span><span class="vl">${p.correct}/${p.n}</span></div>`; }).join('');
  const cols = [...letterRange, ''];
  const matrix = `<table class="mx"><thead><tr><th></th>${cols.map(c => `<th>${c || '∅'}</th>`).join('')}</tr></thead><tbody>` + Ls.map(L => {
    const row = r.confusion[L] || {}, tot = Object.values(row).reduce((a, b) => a + b, 0);
    return `<tr><th>${L}</th>${cols.map(c => { const n = row[c] || 0, sh = n / (tot || 1); return `<td style="background:${n ? (c === L ? `rgba(31,168,79,${.15 + .8 * sh})` : `rgba(230,25,75,${.25 + .75 * Math.min(1, sh * 1.5)})`) : 'transparent'}" title="truth ${L} → ${c || 'no letter'}: ${n}">${n || ''}</td>`; }).join('')}</tr>`;
  }).join('') + '</tbody></table>';
  const conf = []; for (const L of Ls) for (const [p, c] of Object.entries(r.confusion[L])) if (p !== L) conf.push([L, p, c, c / per[L].n]);
  conf.sort((a, b) => b[2] - a[2]);
  const top = conf.slice(0, 12).map(([L, p, c, sh]) => `<tr><td><b>${L}</b> → <b>${p || '∅'}</b></td><td>${c}×</td><td>${pct(sh)} of ${L}</td></tr>`).join('');
  const pairs = r.pairs.slice(0, 8).map(([a, b, c]) => `<b>${a}↔${b}</b> ${c}×`).join(' · ');
  const t1 = r.top1_share, errs = r.errors;
  const read = !errs ? 'No letter errors on the detected objects.' : `${pct(t1)} of the ${errs} wrong readings are the single most common wrong letter of their truth letter → ` +
    (t1 >= .6 ? '<b>the same letters are mixed up again and again</b> (systematic).' : t1 >= .4 ? 'a <b>partly systematic</b> pattern: some letters are repeatedly mixed up, others vary.' : 'errors are <b>spread out</b>; there is no single recurring confusion.');
  $('#ltDetail').innerHTML = `<div class="ltgrid"><div><h4>Accuracy per letter ${helpI('l_perletter')}</h4>${bars}</div>
    <div><h4>Confusion matrix ${helpI('l_matrix')}</h4><div class="scroll">${matrix}</div><p class="muted">rows = real letter, columns = what the model wrote (∅ = nothing)</p></div></div>
    <h4>Is it always the same letters? ${helpI('l_pairs')}</h4><p>${read}</p>
    <div class="ltgrid"><div><table><thead><tr><th>Mix-up</th><th>Count</th><th>Share</th></tr></thead><tbody>${top || '<tr><td colspan="3" class="muted">no errors</td></tr>'}</tbody></table></div>
    <div><p class="muted">Mixed up with each other (either direction):</p><p>${pairs || '–'}</p></div></div>`;
}

// ---- images tab ----------------------------------------------------------------------------------
async function images() {
  if (!S.sel.size) { $('#imItems').innerHTML = ''; return; }
  S.imgs = await post('/api/images', params());
  drawList();
  if (!S.cur && S.list && S.list[0]) openImage(S.list[0]);
  else if (S.cur) openImage(S.cur, true);  // settings changed: re-score the image on screen, keep zoom/pan
}
function drawList() {
  const f = $('#imFilter').value, ids = [...S.sel];
  const list = S.imgs.images.filter(im => {
    const p = ids.map(i => im.per[i]).filter(Boolean);
    if (f === 'miss') return p.some(x => x[2] > 0);
    if (f === 'fp') return p.some(x => x[1] > 0);
    if (f === 'dis') return new Set(p.map(x => x.join())).size > 1;
    return true;
  });
  $('#imCount').textContent = `${list.length} images`;
  $('#imItems').innerHTML = list.slice(0, 1500).map(im => `<div class="it ${S.cur === im.key ? 'on' : ''}" data-k="${esc(im.key)}">
    <span>${esc(im.key.split('/')[0].replace(/^dataset/, 'd').split('_')[0])} …${esc(im.key.split('_').pop())}</span>
    <span class="dots">${ids.map(i => { const x = im.per[i]; if (!x) return ''; const c = x[1] || x[2] ? (x[2] && x[1] ? '#e6194b' : '#f59e0b') : '#1fa84f'; return `<i style="background:${c}" title="${esc(i)}: TP ${x[0]} FP ${x[1]} FN ${x[2]}"></i>`; }).join('')}</span></div>`).join('');
  S.list = list.map(x => x.key);
}

const V = {s: 1, x: 0, y: 0, w: 1, h: 1};
function applyView() { $('#inner').style.transform = `translate(${V.x}px,${V.y}px) scale(${V.s})`; }
function fit() { const r = $('#stage').getBoundingClientRect(); V.s = Math.min(r.width / V.w, r.height / V.h); V.x = (r.width - V.w * V.s) / 2; V.y = (r.height - V.h * V.s) / 2; applyView(); }

async function openImage(key, keepView) {
  S.cur = key; document.querySelectorAll('.it').forEach(e => e.classList.toggle('on', e.dataset.k === key));
  const d = await post('/api/image', {...params(), key, bconf: S.imgs.conf});
  S.img = d; S.hover = null; $('#tip').hidden = true;
  if ($('#dlBox') && $('#dlBox').open) renderDl();
  if (keepView) { drawOverlay(); return; }
  $('#pic').onload = () => { V.w = d.w; V.h = d.h; $('#pic').width = d.w; $('#pic').height = d.h; $('#ov').setAttribute('width', d.w); $('#ov').setAttribute('height', d.h); $('#ov').setAttribute('viewBox', `0 0 ${d.w} ${d.h}`); fit(); };
  $('#pic').src = '/img/' + key;
  drawOverlay();
}
// Image viewer: shapes (box or polygon), hover hit-testing, per-object stats ---------------------------
const FLAGN = f => f === 0 ? 'pure' : [f & 1 ? 'partial' : '', f & 2 ? 'covered' : ''].filter(Boolean).join(' + ');
const bw = b => Math.round(b[2] - b[0]), bh = b => Math.round(b[3] - b[1]);
const iouOf = (a, b) => { const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]); if (w <= 0 || h <= 0) return 0; const i = w * h; return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i); };
const ringsPath = rs => rs.map(r => 'M' + r.map(q => q[0] + ' ' + q[1]).join('L') + 'Z').join('');
function inRings(x, y, rs) {  // even-odd rule over all rings
  let inside = false;
  for (const r of rs) for (let i = 0, k = r.length - 1; i < r.length; k = i++) {
    const [xi, yi] = r[i], [xk, yk] = r[k];
    if ((yi > y) !== (yk > y) && x < (xk - xi) * (y - yi) / (yk - yi) + xi) inside = !inside;
  }
  return inside;
}
function shapeSvg(o, usePoly, attrs) {
  return usePoly && o.poly ? `<path d="${ringsPath(o.poly)}" fill-rule="evenodd" ${attrs}/>` : `<rect x="${o.b[0]}" y="${o.b[1]}" width="${o.b[2] - o.b[0]}" height="${o.b[3] - o.b[1]}" ${attrs}/>`;
}
function drawOverlay() {
  const d = S.img; if (!d) return; let svg = '';
  const sw = Math.max(2, V.w / 700), P = S.poly;
  S.shapes = [];
  const c = d.crop;  // crop.png area inside org.png
  if (c && (c[0] > 0 || c[1] > 0 || c[2] < d.w || c[3] < d.h)) svg += `<rect x="${c[0]}" y="${c[1]}" width="${c[2] - c[0]}" height="${c[3] - c[1]}" fill="none" stroke="#9aa3b5" stroke-width="${sw}" stroke-dasharray="${sw * 8} ${sw * 4}"/>`;
  if (!S.hidden.has('__gt')) for (const g of d.truth) {
    svg += shapeSvg(g, P, `fill="none" stroke="#1fa84f" stroke-width="${sw}" stroke-dasharray="${sw * 4} ${sw * 3}"`);
    S.shapes.push({kind: 'gt', g, o: g, poly: P && g.poly ? g.poly : null});
    if (g.letter) svg += `<text x="${g.b[2] - sw * 12}" y="${g.b[3] - sw * 3}" font-size="${sw * 12}" font-weight="700" fill="#1fa84f" stroke="#000" stroke-width="${sw * .4}" paint-order="stroke">${esc(g.letter)}</text>`;
  }
  if (!S.hidden.has('__oth')) for (const g of (d.ground_other || [])) {
    svg += shapeSvg(g, P, `fill="rgba(160,160,160,.16)" stroke="#c9c9c9" stroke-width="${sw}" stroke-dasharray="${sw} ${sw * 2.5}"`);
    svg += `<text x="${g.b[0] + 4}" y="${g.b[1] + sw * 9}" font-size="${sw * 9}" fill="#d6d6d6" stroke="#000" stroke-width="${sw * .3}" paint-order="stroke">Other</text>`;
    S.shapes.push({kind: 'ogt', g, o: g, poly: P && g.poly ? g.poly : null});
  }
  for (const [id, m] of Object.entries(d.models)) {
    if (S.hidden.has(id)) continue; const col = colorOf(id);
    m.dets.forEach((x, di) => {
      const b = x.b;
      svg += shapeSvg(x, P, `fill="${x.tp || x.ignored ? 'none' : col}" fill-opacity=".12" stroke="${col}" stroke-width="${sw * (x.tp ? 1 : 1.6)}" ${x.tp ? '' : `stroke-dasharray="${sw} ${sw * 2}"`} ${x.ignored ? 'opacity=".4"' : ''}`);
      S.shapes.push({kind: 'det', id, di, x, o: x, poly: P && x.poly ? x.poly : null});
      if (x.conf != null) svg += `<text x="${b[0] + 4}" y="${b[1] + sw * 8}" font-size="${sw * 8}" fill="${col}" stroke="#000" stroke-width="${sw * .3}" paint-order="stroke">${x.conf.toFixed(2)}${x.tp ? '' : x.ignored ? ' ign.' : ' FP'}</text>`;
      if (x.letter) svg += `<text x="${b[0] + sw * 3}" y="${b[3] - sw * 3}" font-size="${sw * 12}" font-weight="700" fill="${col}" stroke="#000" stroke-width="${sw * .4}" paint-order="stroke">${esc(x.letter)}</text>`;
    });
  }
  for (const [id, m] of Object.entries(d.models)) {
    if (S.hidden.has(id)) continue; const col = colorOf(id);
    (m.others || []).forEach((x, oi) => {
      svg += shapeSvg(x, P, `fill="none" stroke="${col}" stroke-width="${sw}" stroke-dasharray="${sw * 1.5} ${sw * 3}" opacity=".75"`);
      svg += `<text x="${x.b[0] + 4}" y="${x.b[1] + sw * 8}" font-size="${sw * 8}" fill="${col}" stroke="#000" stroke-width="${sw * .3}" paint-order="stroke" opacity=".85">other</text>`;
      S.shapes.push({kind: 'other', id, x, o: x, poly: P && x.poly ? x.poly : null});
    });
  }
  if (S.draft) {  // the object being added to the ground truth
    const dr = S.draft, o = {b: dr.b, poly: dr.polyMode === 'keep' ? dr.poly : null};
    svg += shapeSvg(o, true, `fill="rgba(255,0,255,.14)" stroke="#ff2bff" stroke-width="${sw * 2}" stroke-dasharray="${sw * 6} ${sw * 3}"`);
  }
  // highlight the hovered object and everything that belongs to it
  const hv = S.hover;
  if (hv) for (const r of relatedOf(hv)) svg += shapeSvg(r.o, P, `fill="rgba(255,255,255,.14)" stroke="${r.color}" stroke-width="${sw * 3}"`);
  $('#ov').innerHTML = svg;
  const ids = Object.keys(d.models);
  const nPoly = d.truth.filter(g => g.poly).length + ids.reduce((a, i) => a + d.models[i].dets.filter(x => x.poly).length, 0);
  $('#imBar').innerHTML = ((d.removed || []).length ? `<span class="chip" data-gt="restore-list" title="objects removed from this image's ground truth">↩ removed (${d.removed.length})</span>` : '') + `<span class="chip ${P ? '' : 'off'} ${nPoly ? '' : 'dis'}" data-poly="1" title="${nPoly ? 'draw polygons instead of boxes where the data has them (key g)' : 'no polygon data on this image'}">▱ polygons (${nPoly})</span>` +
    `<span class="chip ${S.hidden.has('__gt') ? 'off' : ''}" data-h="__gt"><i class="sw" style="background:#1fa84f"></i>ground truth (${d.truth.length})</span>` +
    ((d.ground_other || []).length ? `<span class="chip ${S.hidden.has('__oth') ? 'off' : ''}" data-h="__oth" title="ground-truth class Other: not scored; detections inside it are ignored"><i class="sw" style="background:#c9c9c9"></i>Other (${d.ground_other.length}) · ignored area</span>` : '') +
    ids.map(i => { const m = d.models[i], tp = m.dets.filter(x => x.tp).length, ig = m.dets.filter(x => x.ignored).length;
      return `<span class="chip ${S.hidden.has(i) ? 'off' : ''}" data-h="${esc(i)}"><i class="sw" style="background:${colorOf(i)}"></i>${esc(shortOf(i))} · TP ${tp} FP ${m.dets.length - tp - ig} FN ${m.missed.length}${ig ? ' · ignored ' + ig : ''}</span>`; }).join('');
  $('#imInfo').innerHTML = `<b>${esc(d.key)}</b> — solid = matched, dotted/filled = false positive, green dashed = ground truth, grey long-dash = crop.png area; letters are drawn in the box corner. <b>Click a detection</b> to add it to the ground truth, <b>click a ground-truth box</b> to remove it <span class="help" data-help="gt_edit">?</span>. Dotted boxes labelled “other” = boxes the model drew but called “other” (not scored). <b>Hover an object</b> for its stats from the ground truth and every model. ` +
    ids.map(i => { const m = d.models[i]; return `<div>${esc(shortOf(i))}: ${m.ms ? Math.round(m.ms) + ' ms' : ''} ${m.cost != null ? '· $' + m.cost.toFixed(4) : ''} · status ${esc(m.status)}</div>`; }).join('');
}

// the ground truth object a hover refers to (a detection that matched one stands for it)
function closestGt(b) { let best = null; for (const g of S.img.truth) { const v = iouOf(b, g.b); if (v > 0.3 && (!best || v > best[0])) best = [v, g]; } return best; }
function gtOfHover(hv) {
  if (hv.kind === 'gt') return hv.g;
  if (hv.kind === 'ogt') return null;   // an Other area is not a scored object
  if (hv.kind === 'other') { const b = closestGt(hv.x.b); return b ? b[1] : null; }
  if (hv.x.gt_id != null) return S.img.truth.find(g => g.id === hv.x.gt_id);
  if (hv.x.tp || hv.x.ignored) return null;
  // an unmatched box sitting on a ground-truth object of another class: it belongs to that object (wrong class only)
  const thr = +$('#iou').value || .5; let best = null;
  for (const g of S.img.truth) { if (g.name === hv.x.name) continue; const v = iouOf(hv.x.b, g.b); if (v >= thr && (!best || v > best[0])) best = [v, g]; }
  return best ? best[1] : null;
}
function relatedOf(hv) {
  const d = S.img, out = [], g = gtOfHover(hv);
  if (hv.kind === 'ogt') {
    out.push({o: hv.g, color: '#ffffff'});
    for (const [id, m] of Object.entries(d.models)) if (!S.hidden.has(id)) for (const x of m.dets) if (iouOf(x.b, hv.g.b) >= .1) out.push({o: x, color: colorOf(id)});
    return out;
  }
  if (g) {
    out.push({o: g, color: '#ffffff'});
    for (const [id, m] of Object.entries(d.models)) if (!S.hidden.has(id)) {
      for (const x of m.dets) if (x.gt_id === g.id) out.push({o: x, color: colorOf(id)});
      const wc = wrongClassOf(m, g); if (wc) out.push({o: wc[1], color: colorOf(id)});
      for (const x of (m.others || [])) if (iouOf(x.b, g.b) >= .3) out.push({o: x, color: colorOf(id)});
    }
  } else {  // false positive: itself + overlapping detections of the other models
    out.push({o: hv.x, color: colorOf(hv.id)});
    for (const [id, m] of Object.entries(d.models)) if (id !== hv.id && !S.hidden.has(id)) for (const x of m.dets) if (iouOf(hv.x.b, x.b) >= .3) out.push({o: x, color: colorOf(id)});
  }
  return out;
}
// a model's unmatched detection that sits on this ground-truth object (IoU >= threshold) but has another class
const x0 = hv => hv.x.b;
function wrongClassOf(m, g) {
  const thr = +$('#iou').value || .5; let best = null;
  for (const z of m.dets) { if (z.tp || z.gt_id != null || z.name === g.name) continue; const v = iouOf(z.b, g.b); if (v >= thr && (!best || v > best[0])) best = [v, z]; }
  return best;
}
function tipHtml(hv) {
  const d = S.img, g = gtOfHover(hv), rows = [];
  if (hv.kind === 'ogt') {
    const rs = Object.entries(d.models).map(([id, m]) => {
      const os = m.dets.map(x => [iouOf(x.b, hv.g.b), x]).filter(a => a[0] >= .1).sort((a, b) => b[0] - a[0]);
      return `<tr><td><i class="sw" style="background:${colorOf(id)}"></i>${esc(shortOf(id))}</td><td>${os.length ? os.map(([v, x]) => `${x.ignored ? '<span class="muted">ignored</span>' : x.tp ? '<span class="ok">TP</span>' : '<span class="bad">FP</span>'} IoU ${v.toFixed(2)} · class ${esc(x.name)}${x.conf != null ? ' · conf ' + x.conf.toFixed(2) : ''}`).join('<br>') : '<span class="muted">nothing here</span>'}</td></tr>`;
    }).join('');
    return `<div class="th">Ground truth <b>#${esc(hv.g.id)}</b> · <b>Other</b> <span class="muted">(not scored)</span></div><div class="tm">${bw(hv.g.b)}×${bh(hv.g.b)} px${hv.g.poly ? ' · polygon' : ''} · an ignore area: detections that match no object but overlap it (IoU ≥ the threshold) are neither right nor wrong</div><table>${rs}</table>`;
  }
  const detLine = x => `conf ${x.conf != null ? x.conf.toFixed(3) : '–'} · class <b>${esc(x.name)}</b>${x.letter != null && x.letter !== '' ? ' · letter <b>' + esc(x.letter) + '</b>' : ''}${x.partial ? ' · says partial' : ''} · ${bw(x.b)}×${bh(x.b)} px${x.poly ? ' · polygon' : ''}`;
  let head;
  if (g) {
    head = `<div class="th">Ground truth <b>#${esc(g.id)}</b> · ${esc(g.name)}${g.letter ? ' · letter <b>' + esc(g.letter) + '</b>' : ''}</div>
      ${hv.kind === 'other' ? `<div class="tm">hovered: <b>${esc(shortOf(hv.id))}</b> boxed this as <b>"other"</b> (${bw(hv.x.b)}×${bh(hv.x.b)} px, IoU ${iouOf(hv.x.b, g.b).toFixed(2)})</div>` : ''}
      <div class="tm"><span class="vd ${g.flags ? (g.flags & 2 ? 'weak' : 'fair') : 'good'}">${FLAGN(g.flags)}</span> ${bw(g.b)}×${bh(g.b)} px · ${g.poly ? g.poly.reduce((a, r) => a + r.length, 0) + ' polygon points' : 'no polygon'}</div>`;
    for (const [id, m] of Object.entries(d.models)) {
      const x = m.dets.find(z => z.gt_id === g.id), me = (hv.kind === 'det' && hv.id === id && (hv.x === x || (!x && hv.x === (wrongClassOf(m, g) || [])[1]))) || (hv.kind === 'other' && hv.id === id);
      let res;
      if (!m.scope.includes(g.id)) res = '<span class="muted">not in this model\'s scope</span>';
      else if (!x) { const wc = wrongClassOf(m, g); const ot = wc ? null : (m.others || []).map(z => [iouOf(z.b, g.b), z]).filter(a => a[0] >= .3).sort((a, b) => b[0] - a[0])[0];
        res = wc ? `<span class="bad">✗ missed</span> — <span class="warn">wrong class only</span>: it boxed it in the right place (IoU <b>${wc[0].toFixed(2)}</b>) but called it <b>${esc(wc[1].name)}</b> instead of <b>${esc(g.name)}</b>${wc[1].conf != null ? ' · conf ' + wc[1].conf.toFixed(2) : ''}` : ot ? `<span class="bad">✗ missed</span> — but it boxed it as <b>"other"</b> (IoU <b>${ot[0].toFixed(2)}</b>${ot[1].letter ? ', letter ' + esc(ot[1].letter) : ''}): right place, wrong class` : '<span class="bad">✗ missed</span>'; }
      else { const lt = g.letter && x.letter != null ? (String(x.letter).toUpperCase() === g.letter.toUpperCase() ? ' <span class="ok">✓ letter right</span>' : ` <span class="bad">✗ letter ${esc(x.letter || '∅')} ≠ ${esc(g.letter)}</span>`) : '';
        res = `<span class="ok">✓ found</span> · IoU <b>${x.iou.toFixed(2)}</b> · ${detLine(x)}${lt}`; }
      rows.push(`<tr class="${me ? 'me' : ''}"><td><i class="sw" style="background:${colorOf(id)}"></i>${esc(shortOf(id))}</td><td>${res}</td></tr>`);
    }
  } else {
    const x = hv.x;
    head = `<div class="th"><i class="sw" style="background:${colorOf(hv.id)}"></i>${esc(shortOf(hv.id))} · ${hv.kind === 'other' ? 'labelled <b>"other"</b> · overlaps no ground-truth object' : hv.x.ignored ? '<span class="muted">ignored</span> · inside a ground-truth <b>Other</b> area, not counted' : (() => { const bg = d.truth.map(gg => [iouOf(x0(hv), gg.b), gg]).filter(q => q[0] >= (+$('#iou').value || .5) && q[1].name !== hv.x.name).sort((p, q) => q[0] - p[0])[0]; return bg ? '<span class="bad">false positive</span> · <span class="warn">only the class is wrong</span> (truth: ' + esc(bg[1].name) + ')' : '<span class="bad">false positive</span>'; })()}</div><div class="tm">${detLine(x)}</div>`;
    let best = null; for (const gg of d.truth) { const v = iouOf(x.b, gg.b); if (v > 0.1 && (!best || v > best[0])) best = [v, gg]; }
    if (best) rows.push(`<tr><td>closest ground truth</td><td>#${esc(best[1].id)} ${esc(best[1].name)} · IoU ${best[0].toFixed(2)} (${!(d.models[hv.id].scope || []).includes(best[1].id) ? 'not in this model\'s scope: not scored' : x.name === best[1].name ? 'taken by another detection' : '<span class="warn">wrong class: said ' + esc(x.name) + ', truth is ' + esc(best[1].name) + '</span>'})</td></tr>`);
    for (const [id, m] of Object.entries(d.models)) if (id !== hv.id) {
      const os = [...m.dets, ...(m.others || [])].filter(z => iouOf(x.b, z.b) >= .3);
      rows.push(`<tr><td><i class="sw" style="background:${colorOf(id)}"></i>${esc(shortOf(id))}</td><td>${os.length ? os.map(z => `${z.tp ? '<span class="ok">TP</span>' : z.name === 'other' && z.tp === undefined ? '<span class="muted">other</span>' : '<span class="bad">FP</span>'} IoU ${iouOf(x.b, z.b).toFixed(2)} · ${detLine(z)}`).join('<br>') : '<span class="muted">nothing here</span>'}</td></tr>`);
    }
  }
  return head + `<table>${rows.join('')}</table>`;
}
function hitTest(ix, iy) {
  let best = null;
  for (const s of (S.shapes || [])) {
    const b = s.o.b; if (ix < b[0] || ix > b[2] || iy < b[1] || iy > b[3]) continue;
    if (s.poly && !inRings(ix, iy, s.poly)) continue;
    const area = (b[2] - b[0]) * (b[3] - b[1]);
    if (!best || area < best.area - 1 || (Math.abs(area - best.area) <= 1 && s.kind === 'det')) best = {s, area};
  }
  return best && best.s;
}
function sameHover(a, b) { return a === b || (a && b && a.kind === b.kind && a.o === b.o); }


// ---- adding / removing ground-truth objects ------------------------------------------------------
function classMatch(name) {   // a model's "other" is not the ground-truth class "Other": the user chooses
  const n = String(name || '').toLowerCase(), c = n === 'other' ? null : S.img.classes.find(c => c.name.toLowerCase() === n); return c ? c.id : '';
}
function openAdd(h) {
  const x = h.x;
  S.draft = {model: h.id, label: shortOf(h.id), det: x, b: x.b.map(Math.round), cls: classMatch(x.name), letter: x.letter || '', partial: !!x.partial, covered: false,
             poly: x.poly || null, polyMode: x.poly ? 'keep' : 'box'};
  renderEd(); drawOverlay();
}
function closeEd() { S.draft = null; $('#gtEd').hidden = true; drawOverlay(); }
function overlapWarn(dr) {
  const hits = S.img.truth.map(g => [iouOf(dr.b, g.b), g]).filter(a => a[0] >= .5).sort((a, b) => b[0] - a[0]);
  return hits.length ? `Overlaps ground truth <b>#${esc(hits[0][1].id)}</b> (${esc(hits[0][1].name)}) with IoU ${hits[0][0].toFixed(2)}: adding it creates a duplicate.` : '';
}
function gtUnder(dr) {   // existing ground-truth objects under the box, each removable
  const hits = S.img.truth.map(g => [iouOf(dr.b, g.b), g]).filter(a => a[0] >= .3).sort((a, b) => b[0] - a[0]);
  return hits.length ? `<div class="under"><div class="muted">Ground truth under this box:</div>${hits.map(([v, g]) => `<div class="urow"><span>#${esc(g.id)} ${esc(g.name)}${g.letter ? ' ' + esc(g.letter) : ''} <span class="muted">IoU ${v.toFixed(2)}</span></span><button data-gt="remove" data-id="${esc(g.id)}">Remove</button></div>`).join('')}</div>` : '';
}
function renderEd() {
  const dr = S.draft, el = $('#gtEd'); if (!dr) { el.hidden = true; return; }
  const bx = ['x1', 'y1', 'x2', 'y2'];
  el.innerHTML = `<div class="gh"><b>Add to ground truth</b> <span class="help" data-help="gt_edit">?</span><button data-gt="cancel" title="close">×</button></div>
    <div class="muted">from <i class="sw" style="background:${colorOf(dr.model)}"></i>${esc(dr.label)} · said “${esc(dr.det.name)}”${dr.det.conf != null ? ' · conf ' + dr.det.conf.toFixed(2) : ''}</div>
    <label>Class <select data-f="cls"><option value="">– choose –</option>${S.img.classes.map(c => `<option value="${c.id}" ${String(c.id) === String(dr.cls) ? 'selected' : ''}>${esc(c.name)}</option>`).join('')}</select></label>
    <label>Letter <input data-f="letter" maxlength="1" size="2" value="${esc(dr.letter)}"> <span class="muted">(only for bricks with a letter)</span></label>
    <label><input type="checkbox" data-f="partial" ${dr.partial ? 'checked' : ''}> partial (cut off by the image edge)</label>
    <label><input type="checkbox" data-f="covered" ${dr.covered ? 'checked' : ''}> covered (partly hidden)</label>
    <div class="bbrow">box ${bx.map((k, i) => `<input type="number" data-b="${i}" value="${dr.b[i]}" title="${k}">`).join('')}<span class="muted">x1 y1 x2 y2 px</span></div>
    <label>Outline <select data-f="polyMode"><option value="box" ${dr.polyMode === 'box' ? 'selected' : ''}>box as polygon</option>${dr.poly ? `<option value="keep" ${dr.polyMode === 'keep' ? 'selected' : ''}>keep the model’s polygon</option>` : ''}</select></label>
    <div class="warn" id="gtWarn">${overlapWarn(dr)}</div>
    ${gtUnder(dr)}
    <div class="gbtn"><button data-gt="add" ${dr.cls === '' ? 'disabled' : ''}>Add to ground truth</button><button data-gt="cancel">Cancel</button><span class="muted" id="gtMsg"></span></div>`;
  el.hidden = false;
}
function openRemove(g) {
  S.draft = null;
  $('#gtEd').innerHTML = `<div class="gh"><b>Ground truth #${esc(g.id)}</b> · ${esc(g.name)}${g.letter ? ' · letter ' + esc(g.letter) : ''}<span class="help" data-help="gt_edit">?</span><button data-gt="cancel">×</button></div>
    <div class="muted">${FLAGN(g.flags)} · ${bw(g.b)}×${bh(g.b)} px${g.added ? ' · added from masterCompare' : ''}</div>
    <div class="gbtn"><button data-gt="remove" data-id="${esc(g.id)}">Remove from ground truth</button><button data-gt="cancel">Cancel</button><span class="muted" id="gtMsg"></span></div>`;
  $('#gtEd').hidden = false; drawOverlay();
}
function openRestore() {
  S.draft = null;
  $('#gtEd').innerHTML = `<div class="gh"><b>Removed objects</b><span class="help" data-help="gt_edit">?</span><button data-gt="cancel">×</button></div>
    <div class="muted">Removed from this image's truth.json:</div>` +
    S.img.removed.map(r => `<div class="urow"><span>#${esc(r.id)} ${esc(r.name || '')}${r.letter ? ' ' + esc(r.letter) : ''}</span><button data-gt="restore" data-id="${esc(r.id)}">Restore</button></div>`).join('') +
    '<div class="gbtn"><span class="muted" id="gtMsg"></span></div>';
  $('#gtEd').hidden = false;
}
async function gtSubmit(kind, id) {
  const dr = S.draft; if ($('#gtMsg')) $('#gtMsg').textContent = '…';
  try {
    let d;
    if (kind === 'add') {
      if (!S.gtOk && !confirm(`Write this object into the truth.json of\n${S.cur}\n\nThe original file is copied once to truth.json.bak_masterCompare. Added objects can be removed again here.`)) { $('#gtMsg').textContent = ''; return; }
      S.gtOk = true;
      d = await post('/api/gt/add', {key: S.cur, class: +dr.cls, letter: dr.letter, partial: dr.partial, covered: dr.covered, bbox: dr.b, poly: dr.polyMode === 'keep' ? dr.poly : null,
                                    from: {entry: dr.model, name: dr.det.name, conf: dr.det.conf}});
    } else if (kind === 'remove') {
      const g = S.img.truth.find(x => String(x.id) === String(id));
      if (!confirm(`Remove ground-truth object #${id}${g ? ' (' + g.name + (g.letter ? ' ' + g.letter : '') + ')' : ''} from the truth.json of\n${S.cur}?\n\nIt is kept in gt_edits.jsonl, so you can restore it here later. The original file copy is truth.json.bak_masterCompare.`)) { $('#gtMsg').textContent = ''; return; }
      d = await post('/api/gt/remove', {key: S.cur, id: +id});
    } else d = await post('/api/gt/restore', {key: S.cur, id: +id});
    if (d.error) { $('#gtMsg').textContent = d.error; return; }
    S.draft = null; $('#gtEd').hidden = true; S.lb = null; S.lt = null; S.tl = null; S.tlg = null; S.tlgKey = null; S.bx = null; S.bxKey = null; S.hs = null; S.hsKey = null;
    await images();     // truth changed: re-score everything and redraw this image
  } catch (e) { $('#gtMsg').textContent = String(e); }
}

// ---- export --------------------------------------------------------------------------------------
function tableCsv() {   // the leaderboard table as displayed (view, subset, sort), every column, plain numbers
  const vws = curViews(), side = S.subset === 'side', subs = side ? SUBS : [S.subset];
  const q = v => { v = v == null ? '' : String(v); return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; };
  const rows = S.lb.rows.slice();
  const sk = S.sort.k.includes('.') ? S.sort.k.split('.')[1] : S.sort.k;
  const sorted = view => rows.slice().sort((a, b) => { const g = r => { if (sk === 'label') return r.label; const v = (stat(r, subs[0], view) || {})[sk]; return v == null ? -Infinity : v; };
    const x = g(a), y = g(b); return S.sort.d * (typeof x === 'string' ? x.localeCompare(y) : x - y); });
  const head = ['run_model', 'entry_id', 'source', 'view', 'subset', ...COLS_ALL.map(c => c[1])];
  const out = [head.map(q).join(',')];
  for (const view of vws) for (const sb of subs) {
    const g = gtStat(view, sb);
    if (g) out.push(['Ground truth (human labelling)', '', 'ground truth', vname(view), SUBN[sb], ...COLS_ALL.map(([k]) => g[k])].map(q).join(','));
    for (const r of sorted(view)) { const s = stat(r, sb, view); if (s) out.push([r.label, r.id, r.source, vname(view), SUBN[sb], ...COLS_ALL.map(([k]) => s[k])].map(q).join(',')); }
  }
  return out.join('\r\n');
}
async function exportCsv(kind) {
  $('#exp').open = false;
  if (kind === 'table') {
    if (!S.lb) { alert('Open the Leaderboard tab first.'); return; }
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob(['\ufeff' + tableCsv()], {type: 'text/csv;charset=utf-8'}));
    a.download = `leaderboard_${vname(curViews()[0])}_${S.subset}.csv`; document.body.appendChild(a); a.click(); a.remove(); return;
  }
  const d = await post('/api/export', {...params(), kind, subset: oneSub(), bins: $('#chBins').value === '1s' ? '1s' : +$('#chBins').value, tl_win: +$('#tlWin').value, tl_restart: $('#tlRestart').checked});
  if (d.error) { alert(d.error); return; }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(['﻿' + d.csv], {type: 'text/csv;charset=utf-8'}));
  a.download = d.filename; document.body.appendChild(a); a.click(); a.remove();
}

// ---- download the image with all markings ----------------------------------------------------------
let DL = {gt: '#1fa84f', out: '#ff0000', other: '#c9c9c9', fp: '', hl: true, gtonly: false, conf: true, letters: true, legend: true, crop: true, wBox: 1, wPoly: 1, wOther: 1, models: {}};
try { Object.assign(DL, JSON.parse(localStorage.mc_dl || '{}')); if (!DL.models) DL.models = {}; } catch (e) {}
const saveDl = () => { try { localStorage.mc_dl = JSON.stringify(DL); } catch (e) {} };
const subOk = (sub, f) => sub === 'pure' ? f === 0 : sub === 'notcut' ? !(f & 1) : sub === 'partial' ? !!(f & 1) : sub === 'covered' ? !!(f & 2) : true;
const dlCol = id => DL.models[id] || colorOf(id);
function renderDl() {
  const d = S.img, sub = oneSub(), ids = d ? Object.keys(d.models) : [];
  const cr = (k, label, val) => `<div class="cr"><input type="color" data-dl="${k}" value="${val}"><span>${label}</span></div>`;
  $('#dlMenu').innerHTML = (d ? '' : '<div class="muted">Open an image first.</div>') +
    `<label><input type="checkbox" data-dlc="hl" ${DL.hl ? 'checked' : ''} ${sub === 'all' ? 'disabled' : ''}> colour what is not looked at in the colour below ${sub === 'all' ? '<span class="muted">(pick a Subset above, e.g. Not cut: every cut object is coloured)</span>' : `<span class="muted">(Subset: ${SUBN[sub]})</span>`}</label>` +
    `<label><input type="checkbox" data-dlc="gtonly" ${DL.gtonly ? 'checked' : ''} ${sub === 'all' ? 'disabled' : ''}> only the ground truth shows that colour (every detection on those objects is hidden, also wrong-class ones)</label>` +
    `<label><input type="checkbox" data-dlc="conf" ${DL.conf ? 'checked' : ''}> confidence</label>` +
    `<label><input type="checkbox" data-dlc="letters" ${DL.letters ? 'checked' : ''}> letters</label>` +
    `<label><input type="checkbox" data-dlc="crop" ${DL.crop ? 'checked' : ''}> crop.png outline</label>` +
    `<label><input type="checkbox" data-dlc="legend" ${DL.legend ? 'checked' : ''}> legend under the image</label><hr>` +
    '<div class="cr"><b>Line thickness</b> <span class="muted">(× normal)</span></div>' +
    [['wBox', 'box'], ['wPoly', 'polygon'], ['wOther', '"other"']].map(([k, n]) => `<div class="cr"><input type="number" data-dlw="${k}" min="0.25" max="10" step="0.25" value="${DL[k]}" style="width:64px"><span>${n}</span></div>`).join('') + '<hr>' +
    cr('gt', 'ground truth', DL.gt) + cr('out', 'not looked at (outside the subset)', DL.out) + cr('other', '"Other" area', DL.other) +
    `<div class="cr"><input type="color" data-dl="fp" value="${DL.fp || '#ff00ff'}"><label><input type="checkbox" data-dlc="fpmodel" ${DL.fp ? '' : 'checked'}> false positives in the model colour</label></div>` +
    ids.map(i => cr('m:' + i, esc(shortOf(i)), dlCol(i))).join('') + '<hr>' +
    '<div class="row"><button data-dlgo="1">⬇ Download PNG</button><button data-dlreset="1">reset colours</button></div>';
}
function exportSvg() {
  const d = S.img, P = S.poly, sw = Math.max(2, d.w / 700), sub = oneSub(), hl = DL.hl && sub !== 'all';
  const out = g => hl && !subOk(sub, g.flags || 0), fl = {}; d.truth.forEach(g => { fl[g.id] = g.flags || 0; });
  // a box whose closest ground-truth object (IoU >= 0.3) is one that is not looked at
  const onOut = x => { let best = null; for (const g of d.truth) { const v = iouOf(x.b, g.b); if (v >= 0.3 && (!best || v > best[0])) best = [v, g]; } return !!best && hl && !subOk(sub, best[1].flags || 0); };
  const wf = o => (P && o.poly) ? DL.wPoly : DL.wBox;   // line thickness factor of a box / polygon
  // letter position: boxes keep it in the lower-left corner, polygons put it below the object (the outline runs through the corner)
  const letterAt = (o, big) => P && o.poly ? [o.b[0] + sw * 3, Math.min(d.h - sw * 2, o.b[3] + sw * 14)] : [big ? o.b[2] - sw * 12 : o.b[0] + sw * 3, o.b[3] - sw * 3];
  let s = ''; const c = d.crop;
  if (DL.crop && c && (c[0] > 0 || c[1] > 0 || c[2] < d.w || c[3] < d.h)) s += `<rect x="${c[0]}" y="${c[1]}" width="${c[2] - c[0]}" height="${c[3] - c[1]}" fill="none" stroke="#9aa3b5" stroke-width="${sw}" stroke-dasharray="${sw * 8} ${sw * 4}"/>`;
  if (!S.hidden.has('__gt')) for (const g of d.truth) {
    const col = out(g) ? DL.out : DL.gt;
    const w = sw * wf(g);
    s += shapeSvg(g, P, `fill="none" stroke="${col}" stroke-width="${w}" stroke-dasharray="${w * 4} ${w * 3}"`);
    if (DL.letters && g.letter) s += `<text x="${letterAt(g, true)[0]}" y="${letterAt(g, true)[1]}" font-size="${sw * 12}" font-weight="700" fill="${col}" stroke="#000" stroke-width="${sw * .4}" paint-order="stroke">${esc(g.letter)}</text>`;
  }
  if (!S.hidden.has('__oth')) for (const g of (d.ground_other || [])) { const w = sw * DL.wOther; s += shapeSvg(g, P, `fill="rgba(160,160,160,.16)" stroke="${DL.other}" stroke-width="${w}" stroke-dasharray="${w} ${w * 2.5}"`); }
  for (const [id, m] of Object.entries(d.models)) {
    if (S.hidden.has(id)) continue;
    m.dets.forEach(x => {
      const off = x.tp && hl && !subOk(sub, fl[x.gt_id] || 0);   // matched a ground-truth object that is not looked at
      if (DL.gtonly && (off || onOut(x))) return;   // also a wrong-class box (false positive) lying on such an object
      const mc = dlCol(id), o = off, col = o ? DL.out : (!x.tp && !x.ignored && DL.fp) ? DL.fp : mc, b = x.b;
      const w = sw * wf(x);
      s += shapeSvg(x, P, `fill="${x.tp || x.ignored ? 'none' : col}" fill-opacity=".12" stroke="${col}" stroke-width="${w * (x.tp ? 1 : 1.6)}" ${x.tp ? '' : `stroke-dasharray="${w} ${w * 2}"`} ${x.ignored ? 'opacity=".4"' : ''}`);
      if (DL.conf && x.conf != null) s += `<text x="${b[0] + 4}" y="${b[1] + sw * 8}" font-size="${sw * 8}" fill="${col}" stroke="#000" stroke-width="${sw * .3}" paint-order="stroke">${x.conf.toFixed(2)}${x.tp ? '' : x.ignored ? ' ign.' : ' FP'}</text>`;
      if (DL.letters && x.letter) s += `<text x="${letterAt(x)[0]}" y="${letterAt(x)[1]}" font-size="${sw * 12}" font-weight="700" fill="${col}" stroke="#000" stroke-width="${sw * .4}" paint-order="stroke">${esc(x.letter)}</text>`;
    });
    (m.others || []).forEach(x => { if (DL.gtonly && onOut(x)) return; const w = sw * DL.wOther; s += shapeSvg(x, P, `fill="none" stroke="${dlCol(id)}" stroke-width="${w}" stroke-dasharray="${w * 1.5} ${w * 3}" opacity=".75"`); });
  }
  return s;
}
async function downloadImage() {
  const d = S.img, pic = $('#pic'); if (!d || !pic.naturalWidth) { alert('Open an image first.'); return; }
  const W = d.w, H = d.h, sub = oneSub(), hl = DL.hl && sub !== 'all', fs = Math.max(14, Math.round(W / 75)), lh = Math.round(fs * 1.55);
  const items = [];
  if (!S.hidden.has('__gt')) items.push([DL.gt, `ground truth (${d.truth.length})`]);
  if (hl) items.push([DL.out, `not looked at: ground truth outside the subset "${SUBN[sub]}"${DL.gtonly ? ' (detections on it are not drawn)' : ' (and the detections on it)'}`]);
  if ((d.ground_other || []).length && !S.hidden.has('__oth')) items.push([DL.other, 'Other area (ignored)']);
  for (const [id, m] of Object.entries(d.models)) if (!S.hidden.has(id)) { const tp = m.dets.filter(x => x.tp).length, ig = m.dets.filter(x => x.ignored).length; items.push([dlCol(id), `${shortOf(id)} · TP ${tp} FP ${m.dets.length - tp - ig} FN ${m.missed.length}`]); }
  const lg = DL.legend ? lh * (items.length + 1) + fs : 0;
  const im = new Image();
  im.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">${exportSvg()}</svg>`);
  await im.decode();
  const cv = document.createElement('canvas'); cv.width = W; cv.height = H + lg;
  const cx = cv.getContext('2d'); cx.fillStyle = '#12151c'; cx.fillRect(0, 0, W, H + lg);
  cx.drawImage(pic, 0, 0, W, H); cx.drawImage(im, 0, 0, W, H);
  if (DL.legend) {
    cx.font = `${fs}px sans-serif`; cx.textBaseline = 'middle'; cx.fillStyle = '#d7dbe6';
    cx.fillText(`${d.key} · Subset: ${SUBN[sub] || sub} · IoU ${(+$('#iou').value || .5).toFixed(2)}`, fs, H + lh * .8);
    items.forEach(([col, t], i) => { const y = H + lh * (i + 1.8); cx.fillStyle = col; cx.fillRect(fs, y - fs * .45, fs * 1.6, fs * .9); cx.fillStyle = '#d7dbe6'; cx.fillText(t, fs * 3.2, y); });
  }
  cv.toBlob(b => { const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = d.key.replace(/[\\/]/g, '_') + '_marked.png'; document.body.appendChild(a); a.click(); a.remove(); }, 'image/png');
}
$('#dlBox').addEventListener('toggle', () => { if ($('#dlBox').open) renderDl(); });
$('#dlMenu').addEventListener('input', e => {
  const t = e.target;
  if (t.dataset.dlw) { const v = +t.value; if (v > 0) { DL[t.dataset.dlw] = Math.min(10, v); saveDl(); } return; }
  if (t.dataset.dl) { const k = t.dataset.dl; if (k.startsWith('m:')) DL.models[k.slice(2)] = t.value; else { DL[k] = t.value; if (k === 'fp') { t.parentElement.querySelector('[data-dlc=fpmodel]').checked = false; } } saveDl(); }
});
$('#dlMenu').addEventListener('change', e => {
  const t = e.target;
  if (t.dataset.dlc === 'fpmodel') { DL.fp = t.checked ? '' : ($('#dlMenu [data-dl=fp]').value); saveDl(); }
  else if (t.dataset.dlc) { DL[t.dataset.dlc] = t.checked; saveDl(); }
});
$('#dlMenu').addEventListener('click', e => {
  if (e.target.dataset.dlgo) downloadImage();
  else if (e.target.dataset.dlreset) { DL = {gt: '#1fa84f', out: '#ff0000', other: '#c9c9c9', fp: '', hl: true, gtonly: false, conf: true, letters: true, legend: true, crop: true, wBox: 1, wPoly: 1, wOther: 1, models: {}}; saveDl(); renderDl(); }
});

// ---- events --------------------------------------------------------------------------------------
document.addEventListener('change', e => {
  const t = e.target;
  if (t.dataset.e) { t.checked ? S.sel.add(t.dataset.e) : S.sel.delete(t.dataset.e); update(); }
  else if (t.dataset.col) { t.checked ? hideCols.delete(t.dataset.col) : hideCols.add(t.dataset.col); try { localStorage.mc_hide2 = JSON.stringify([...hideCols]); } catch (e) {} drawLb(); }
  else if (t.dataset.ds) { t.checked ? S.dsSel.add(t.dataset.ds) : S.dsSel.delete(t.dataset.ds); update(); }
  else if (['agn', 'same', 'crop', 'autoConf', 'o2o', 'imgFrom', 'imgTo'].includes(t.id)) { $('#confRow').style.display = $('#autoConf').checked ? 'none' : ''; update(); }
  else if (t.dataset.view) { t.checked ? S.viewsOn.add(t.dataset.view) : S.viewsOn.delete(t.dataset.view); drawViewMenu(); refreshTab(true); }
  else if (t.dataset.tl) { t.checked ? S.tlOff.delete(t.dataset.tl) : S.tlOff.add(t.dataset.tl); drawTimeline(); }
  else if (t.id === 'metric') drawLb();
  else if (t.id === 'subset') { S.subset = t.value; if (S.tab === 'lt') letters(); else refreshTab(false); }
  else if (['chType', 'chMetric', 'chX', 'chY', 'chBxM', 'chGrp', 'chBins'].includes(t.id)) drawChart();
  else if (['tlMetric', 'tlWin', 'tlRestart', 'tlWarm'].includes(t.id)) drawTimeline();
  else if (t.id === 'ltPick') { S.ltPick = t.value; drawLetterDetail(); }
  else if (t.id === 'ltSub') { S.ltSub = t.value; drawLetters(); }
  else if (t.id === 'imFilter') drawList();
  else if (t.dataset.f && S.draft) {
    const dr = S.draft, f = t.dataset.f;
    dr[f] = t.type === 'checkbox' ? t.checked : t.value;
    if (f === 'cls') $('#gtEd [data-gt=add]').disabled = dr.cls === '';
    drawOverlay();
  }
});
document.addEventListener('input', e => {
  const t = e.target;
  if (S.draft && t.closest && t.closest('#gtEd')) {
    if (t.dataset.b != null) { S.draft.b[+t.dataset.b] = +t.value; if (S.draft.polyMode === 'keep') { S.draft.polyMode = 'box'; $('#gtEd [data-f=polyMode]').value = 'box'; } }
    else if (t.dataset.f === 'letter') S.draft.letter = t.value;
    $('#gtWarn').innerHTML = overlapWarn(S.draft); drawOverlay(); return;
  }
  if (e.target.id === 'iou') { $('#iouV').textContent = +e.target.value === 0 ? 'All (any overlap)' : (+e.target.value).toFixed(2); update(); }
  if (e.target.id === 'conf') { $('#confV').textContent = (+e.target.value).toFixed(2); update(); }
  if (e.target.id === 'filter') renderRuns();
});
document.addEventListener('click', e => {
  if (e.target.closest('.help')) return;
  if (e.target.dataset && e.target.dataset.all != null) {   // folder tick box: all runs in it on / off
    const ids = selReg[+e.target.dataset.all] || [], all = ids.length && ids.every(i => S.sel.has(i));
    ids.forEach(i => all ? S.sel.delete(i) : S.sel.add(i)); update(); return;
  }
  const t = e.target.closest('[data-gt],[data-k],[data-h],[data-poly],[data-tg],.tab,#refresh,#selNone,#selVis,[data-exp],#addBtn,[data-rm]');
  if (!t) return;
  if (t.id === 'refresh') load(true);
  else if (t.id === 'addBtn') rootCall('/api/addroot', $('#newSrc').value, $('#newPath').value);
  else if (t.dataset.rm) rootCall('/api/removeroot', t.dataset.rm, t.dataset.root);
  else if (t.dataset.exp) exportCsv(t.dataset.exp);
  else if (t.id === 'selNone') { S.sel.clear(); update(); }
  else if (t.id === 'selVis') { document.querySelectorAll('#runs [data-e]').forEach(c => S.sel.add(c.dataset.e)); update(); }
  else if (t.classList.contains('tab')) {
    S.tab = t.dataset.tab;
    document.querySelectorAll('.tab').forEach(x => x.classList.toggle('on', x === t));
    for (const id of ['lb', 'ch', 'lt', 'im']) $('#' + id).hidden = S.tab !== id;
    refreshTab(false);
  }
  else if (t.dataset.gt) { t.dataset.gt === 'cancel' ? closeEd() : t.dataset.gt === 'restore-list' ? openRestore() : gtSubmit(t.dataset.gt, t.dataset.id); }
  else if (t.dataset.tg) {
    const k = t.dataset.tg; opened.has(k) ? opened.delete(k) : opened.add(k);
    try { localStorage.mc_open = JSON.stringify([...opened]); } catch (e) {}
    t.parentElement.classList.toggle('closed', !opened.has(k));
  }
  else if (t.dataset.poly) { S.poly = !S.poly; drawOverlay(); }
  else if (t.dataset.h) { S.hidden.has(t.dataset.h) ? S.hidden.delete(t.dataset.h) : S.hidden.add(t.dataset.h); drawOverlay(); }
  else if (t.tagName === 'TH' && t.dataset.k) { const k = t.dataset.k; S.sort = {k, d: S.sort.k === k ? -S.sort.d : -1}; drawLb(); }
  else if (t.classList.contains('it')) openImage(t.dataset.k);
});
document.addEventListener('keydown', e => {
  if ($('#im').hidden || !S.list || /INPUT|SELECT/.test(e.target.tagName)) return;
  const i = S.list.indexOf(S.cur);
  if (e.key === 'ArrowRight' || e.key === 'ArrowDown') { openImage(S.list[Math.min(i + 1, S.list.length - 1)]); e.preventDefault(); }
  if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') { openImage(S.list[Math.max(i - 1, 0)]); e.preventDefault(); }
  if (e.key === 'f') fit();
  if (e.key === 'g') { S.poly = !S.poly; drawOverlay(); }
  if (e.key === 't') { S.hidden.has('__gt') ? S.hidden.delete('__gt') : S.hidden.add('__gt'); drawOverlay(); }
  const it = document.querySelector('.it.on'); if (it) it.scrollIntoView({block: 'nearest'});
});
const st = $('#stage'); let drag = null;
st.addEventListener('wheel', e => { e.preventDefault(); const r = st.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, k = e.deltaY < 0 ? 1.15 : 1 / 1.15;
  V.x = mx - (mx - V.x) * k; V.y = my - (my - V.y) * k; V.s *= k; applyView(); }, {passive: false});
let down = null;
st.addEventListener('mousedown', e => { if (e.target.closest('#gtEd')) return; down = [e.clientX, e.clientY]; drag = [e.clientX - V.x, e.clientY - V.y]; st.style.cursor = 'grabbing'; });
window.addEventListener('mouseup', e => {
  const wasClick = down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4 && S.img;
  drag = null; st.style.cursor = 'grab';
  if (wasClick) {
    const r = st.getBoundingClientRect(), h = hitTest((e.clientX - r.left - V.x) / V.s, (e.clientY - r.top - V.y) / V.s);
    if (h && (h.kind === 'det' || h.kind === 'other')) openAdd(h);
    else if (h && (h.kind === 'gt' || h.kind === 'ogt')) openRemove(h.g);
    else if (S.draft || !$('#gtEd').hidden) closeEd();
  }
  down = null;
});
window.addEventListener('mousemove', e => {
  if (drag) { V.x = e.clientX - drag[0]; V.y = e.clientY - drag[1]; applyView(); $('#tip').hidden = true; return; }
  if ($('#im').hidden || !S.img || e.target.closest && e.target.closest('#imBar,#imList,#imInfo')) return;
  const r = st.getBoundingClientRect();
  if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) { if (S.hover) { S.hover = null; drawOverlay(); } $('#tip').hidden = true; return; }
  const h = hitTest((e.clientX - r.left - V.x) / V.s, (e.clientY - r.top - V.y) / V.s);
  if (!sameHover(h, S.hover)) { S.hover = h; drawOverlay(); if (h) $('#tip').innerHTML = tipHtml(h); }
  const tip = $('#tip');
  tip.hidden = !h;
  if (h) {
    const w = tip.offsetWidth, hh = tip.offsetHeight;
    let x = e.clientX - r.left + 16, y = e.clientY - r.top + 16;
    if (x + w > r.width - 4) x = Math.max(4, e.clientX - r.left - w - 16);
    if (y + hh > r.height - 4) y = Math.max(4, r.height - hh - 4);
    tip.style.left = x + 'px'; tip.style.top = y + 'px';
  }
});
window.addEventListener('resize', () => { if (!$('#im').hidden && S.img) fit(); });

// collapsible sidebar sections (state remembered)
let closed = []; try { closed = JSON.parse(localStorage.mc_closed || '[]'); } catch (e) {}
document.querySelectorAll('aside .box').forEach(b => {
  const h = b.querySelector('h3'), name = h.firstChild.textContent.trim();
  b.classList.toggle('closed', closed.includes(name));
  h.addEventListener('click', ev => {
    if (ev.target.closest('.help')) return;
    b.classList.toggle('closed');
    closed = [...document.querySelectorAll('aside .box.closed')].map(x => x.querySelector('h3').firstChild.textContent.trim());
    try { localStorage.mc_closed = JSON.stringify(closed); } catch (e) {}
  });
});
// axis selectors for the scatter chart
for (const id of ['chX', 'chY']) $('#' + id).innerHTML = CH_METRICS.map(([k, n]) => `<option value="${k}">${n}</option>`).join('');
$('#chX').value = 'ms'; $('#chY').value = 'f1';
$('#chType').addEventListener('change', () => {  // the Y box of the curve chart only offers P/R/F1
  if ($('#chType').value === 'curve') { $('#chY').innerHTML = '<option value="f1">F1</option><option value="p">Precision</option><option value="r">Recall</option>'; }
  else $('#chY').innerHTML = CH_METRICS.map(([k, n]) => `<option value="${k}">${n}</option>`).join('');
});
$('#confRow').style.display = 'none';
load(false);
(() => { const el = $('#userName'); if (!el) return; el.value = userName(); el.addEventListener('input', () => { try { localStorage.mc_user = el.value.trim(); } catch (e) {} }); })();
