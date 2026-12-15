"""Common scorer. Greedy matching by descending confidence at a chosen IoU (same rule as the YOLOE/SAM3
evaluate.py). A detection's match only depends on higher-confidence detections, so matching once per
(entry, IoU, agnostic, crop) is enough: any confidence threshold, dataset or subset is then a filter on the
matched list.

Subsets are decided by the TRUTH flags of the object ("uncompleted"/"partial" = bit 1, "covered" = bit 2):
    all      every ground-truth object
    pure     neither partial nor covered
    notcut   not partial (may be covered)
    partial  flagged uncompleted/partial (may also be covered)
    covered  flagged covered (may also be partial)
For a subset S the ground truth is restricted to S. A detection that matched a ground-truth object outside S is
ignored (neither TP nor FP); a detection that matched nothing is a FP in every subset."""
import numpy as np

CURVE = [round(0.01 * i, 2) for i in range(1, 100)]
CURVE_A = np.array(CURVE)
SUBSETS = ["all", "pure", "notcut", "partial", "covered"]


def iou_matrix(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    u = aa[:, None] + ab[None, :] - inter
    return np.where(u > 0, inter / u, 0.0)


def gt_for(entry, truth_img, ds):
    """Ground-truth objects of one image restricted to the entry's scope: [(box, cls, flags, id, name, letter)]."""
    sc = entry["scope"]
    ids = None
    if sc.get("class_ids_by_dataset") is not None:
        ids = set(sc["class_ids_by_dataset"].get(ds, []))
    elif sc.get("class_ids") is not None:
        ids = set(sc["class_ids"])
    return [g for g in truth_img["objs"] if ids is None or g[1] in ids]


def match_image(dets, gts, agnostic, iou_thr, one_to_one=True):
    """Returns (tp flag per det, matched gt index per det or -1). one_to_one=False: a detection matches the
    ground-truth object it overlaps most even if another detection already did, so several detections can share one."""
    n = len(dets)
    tp, mg = [False] * n, [-1] * n
    order = sorted(range(n), key=lambda i: -(dets[i]["conf"] if dets[i]["conf"] is not None else 1.0))
    classes = {None} if agnostic else {d["cls"] for d in dets}
    for c in classes:
        di = [i for i in order if agnostic or dets[i]["cls"] == c]
        gi = [j for j, g in enumerate(gts) if agnostic or g[1] == c]
        if not di or not gi:
            continue
        ious = iou_matrix([dets[i]["b"] for i in di], [gts[j][0] for j in gi])
        if not one_to_one:
            for row, i in enumerate(di):
                k = int(np.argmax(ious[row]))
                if ious[row][k] >= iou_thr and ious[row][k] > 0:
                    tp[i], mg[i] = True, gi[k]
            continue
        if all(dets[i]["conf"] is None for i in di):
            # No confidence (e.g. Claude): detections are not ranked, so list order must not decide who gets an object
            # (at a low IoU a bad overlap could steal it from the right box). Match the best-overlapping pairs first.
            rr, cc = np.where(ious >= max(iou_thr, 1e-9))
            used_d, used_g = set(), set()
            for k in np.argsort(-ious[rr, cc], kind="stable"):
                r, c = int(rr[k]), int(cc[k])
                if r in used_d or c in used_g:
                    continue
                used_d.add(r); used_g.add(c)
                tp[di[r]], mg[di[r]] = True, gi[c]
            continue
        taken = np.zeros(len(gi), dtype=bool)
        for row, i in enumerate(di):
            cand = np.where(taken, -1.0, ious[row])
            k = int(np.argmax(cand))
            if cand[k] >= iou_thr and cand[k] > 0:  # IoU 0 = 'All': any overlap at all matches
                taken[k] = True
                tp[i], mg[i] = True, gi[k]
    return tp, mg


def _inside(b, c):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return c[0] <= cx <= c[2] and c[1] <= cy <= c[3]


def match_entry(entry, truth, iou_thr, agnostic, crop_only=False, one_to_one=True):
    """-> {key: {"gts": [...], "dets": [(det, tp, matched_gt_idx)], "ms", "cost", "status"}}
    crop_only: only count ground truth and detections whose centre lies inside the crop.png area."""
    ag = agnostic or entry["agnostic"]
    out = {}
    for key, im in entry["images"].items():
        ds, sample = key.split("/", 1)
        t = truth.get(ds, {}).get(sample)
        if t is None:
            continue
        gts = gt_for(entry, t, ds)
        if ag and entry["scope"].get("class_ids_by_dataset") is not None:
            # Claude is asked to box every other object as "other", so without classes every ground-truth object
            # (not only the prompted classes) is something it should find.
            gts = list(t["objs"])
        dets = im["dets"]
        if ag and im.get("others"):  # without classes, a box the model called "other" is still a detection
            dets = dets + [{"b": o["b"], "conf": None, "cls": 0, "name": o["name"], "letter": o.get("letter"),
                            "partial": o.get("partial"), "i": o.get("i")} for o in im["others"]]
        if crop_only:
            gts = [g for g in gts if _inside(g[0], t["crop"])]
            dets = [d for d in dets if _inside(d["b"], t["crop"])]
        tp, mg = match_image(dets, gts, ag, iou_thr, one_to_one)
        # Ground-truth "Other" objects are ignore areas: a detection that matched nothing but overlaps one is neither
        # right nor wrong. Marked with matched index -2.
        ob = [o["b"] for o in t.get("others", []) if not crop_only or _inside(o["b"], t["crop"])]
        if ob and dets:
            oi = iou_matrix([d["b"] for d in dets], ob).max(axis=1)
            for i in range(len(dets)):
                if not tp[i] and oi[i] > 0 and oi[i] >= iou_thr:
                    mg[i] = -2
        # class recognition: a matched detection has the right class (a model's "other" is right for every ground-truth
        # class that is not one of the classes it was asked for, like websiteAPI's "class ok")
        tg = entry["scope"].get("class_ids_by_dataset")
        tg = set(tg.get(ds, [])) if tg is not None else None
        cok = []
        for d, ok, j in zip(dets, tp, mg):
            if not ok:
                cok.append(False)
            elif str(d.get("name") or "").strip().lower() == "other":
                cok.append(tg is not None and gts[j][1] not in tg)
            else:
                cok.append(d["cls"] == gts[j][1])
        out[key] = {"gts": gts, "cok": cok, "dets": list(zip(dets, tp, mg)), "ms": im["ms"], "cost": im["cost"],
                    "status": im["status"]}
    return out


# ---- metrics -------------------------------------------------------------------------------------
def sub_ok(sub, fl):
    fl = np.asarray(fl)
    if sub == "all":
        return np.ones(len(fl), dtype=bool)
    if sub == "pure":
        return fl == 0
    if sub == "notcut":
        return (fl & 1) == 0
    if sub == "partial":
        return (fl & 1) > 0
    return (fl & 2) > 0  # covered


def flag_ok(sub, fl):
    return bool(sub_ok(sub, [fl])[0])


class Prep:
    """Flat arrays of one entry over a set of images, detections sorted by descending confidence."""


def prepare(matched, keys, dsnames):
    ix = {d: i for i, d in enumerate(dsnames)}
    c, t, gf, dd, gfl, gds, ids, ms, cost, nw, ig, ck = [], [], [], [], [], [], [], [], [], [], [], []
    dimg, gimg = [], []   # image number (position among the images that have results) of every detection / ground-truth object
    for k in keys:
        m = matched.get(k)
        if not m:
            continue
        di = ix[k.split("/")[0]]
        for g in m["gts"]:
            gfl.append(g[2]); gds.append(di); gimg.append(len(ids))
        dl = m["dets"]
        seen, first = set(), [False] * len(dl)
        for i in sorted(range(len(dl)), key=lambda i: -(dl[i][0]["conf"] if dl[i][0]["conf"] is not None else 1.0)):
            if dl[i][1] and dl[i][2] not in seen:
                seen.add(dl[i][2]); first[i] = True
        for (d, tp, mg), fst, ok in zip(dl, first, m.get("cok") or [False] * len(dl)):
            ck.append(ok); dimg.append(len(ids))
            c.append(d["conf"] if d["conf"] is not None else 1.0)
            nw.append(fst); ig.append(mg == -2 and not tp)
            t.append(bool(tp)); gf.append(m["gts"][mg][2] if tp else -1); dd.append(di)
        ids.append(di)
        ms.append(m["ms"] if m["ms"] else np.nan)
        cost.append(m["cost"] if m["cost"] is not None else np.nan)
    P = Prep()
    c = np.array(c, dtype=np.float64)
    o = np.argsort(-c, kind="stable") if len(c) else np.array([], dtype=int)
    P.c, P.tp = c[o], np.array(t, dtype=bool)[o]
    P.new = np.array(nw, dtype=bool)[o]
    P.ign = np.array(ig, dtype=bool)[o]
    P.cok = np.array(ck, dtype=bool)[o]
    P.gf, P.dd = np.array(gf, dtype=np.int64)[o], np.array(dd, dtype=np.int64)[o]
    P.gfl, P.gds = np.array(gfl, dtype=np.int64), np.array(gds, dtype=np.int64)
    P.dimg, P.gimg = np.array(dimg, dtype=np.int64)[o], np.array(gimg, dtype=np.int64)
    P.ids, P.ms, P.cost = np.array(ids, dtype=np.int64), np.array(ms, dtype=np.float64), np.array(cost, dtype=np.float64)
    return P


def _ap(tp_sorted, new_sorted, n_gt):
    if n_gt == 0:
        return None
    if not len(tp_sorted):
        return 0.0
    tp = np.asarray(tp_sorted, dtype=np.float64)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = np.cumsum(np.asarray(new_sorted, dtype=np.float64)) / n_gt, ctp / np.maximum(ctp + cfp, 1e-12)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    s = 0.0
    for r in np.linspace(0, 1, 101):
        k = np.searchsorted(rec, r, side="left")
        s += prec[k] if k < len(prec) else 0.0
    return float(s / 101)


def _prf(tp, k, n_gt, found):
    """tp = matched detections, found = ground-truth objects found (equal when matching is one to one)."""
    p = tp / k if k else 0.0
    r = found / n_gt if n_gt else 0.0
    return {"p": float(p), "r": float(r), "f1": float(2 * p * r / (p + r)) if p + r else 0.0,
            "tp": int(tp), "fp": int(k - tp), "fn": int(n_gt - found)}


def stats(P, di, sub, has_conf, conf=None, curve=False, rng=None):
    """Metrics for dataset index `di` (None = all datasets) and subset `sub`.
    conf=None picks the best-F1 confidence (only meaningful for sub 'all'). Returns plain python values."""
    # di: None = all datasets, an int = one dataset, a list = those datasets combined
    sel = lambda a: np.ones(len(a), dtype=bool) if di is None else np.isin(a, di) if isinstance(di, (list, tuple)) else a == di
    dm = sel(P.dd)
    if rng is not None:   # only the images number lo..hi (positions among the images of P): running averages
        dm = dm & (P.dimg >= rng[0]) & (P.dimg <= rng[1])
    keep = dm & ~P.ign & (~P.tp | sub_ok(sub, P.gf))
    gm = sel(P.gds) & sub_ok(sub, P.gfl)
    if rng is not None:
        gm = gm & (P.gimg >= rng[0]) & (P.gimg <= rng[1])
    n_gt = int(gm.sum())
    im = sel(P.ids)
    if rng is not None:
        im = im & (np.arange(len(P.ids)) >= rng[0]) & (np.arange(len(P.ids)) <= rng[1])
    cs, ts, nw = P.c[keep], P.tp[keep], P.new[keep]
    ctp = np.cumsum(ts) if len(ts) else np.array([])
    cnw = np.cumsum(nw) if len(nw) else np.array([])

    def at_many(tt):
        ks = np.searchsorted(-cs, -np.asarray(tt), side="right") if len(cs) else np.zeros(len(tt), dtype=int)
        tpk = np.where(ks > 0, ctp[np.maximum(ks - 1, 0)], 0) if len(ctp) else np.zeros(len(tt), dtype=int)
        fdk = np.where(ks > 0, cnw[np.maximum(ks - 1, 0)], 0) if len(cnw) else np.zeros(len(tt), dtype=int)
        return ks, tpk, fdk

    cks = P.cok[keep]
    used, cur, ap = None, None, None
    if has_conf:
        ks, tpk, fdk = at_many(CURVE_A)
        pr = np.where(ks > 0, tpk / np.maximum(ks, 1), 0.0)
        rc = fdk / n_gt if n_gt else np.zeros(len(CURVE))
        f1 = np.where(pr + rc > 0, 2 * pr * rc / np.maximum(pr + rc, 1e-12), 0.0)
        used = CURVE[int(np.argmax(f1))] if conf is None else conf
        k1, t1, f1_ = at_many([used])
        res = _prf(int(t1[0]), int(k1[0]), n_gt, int(f1_[0]))
        nd = int(k1[0])   # detections at the confidence in use
        sel = cs >= used
        cn = int((ts & sel).sum())
        res["cls_ok"] = float((cks & ts & sel).sum() / cn) if cn else None
        ap = _ap(ts, nw, n_gt)
        if curve:
            cur = [[CURVE[i], round(float(pr[i]), 4), round(float(rc[i]), 4), round(float(f1[i]), 4)] for i in range(len(CURVE))]
    else:
        res = _prf(int(ts.sum()) if len(ts) else 0, len(ts), n_gt, int(nw.sum()) if len(nw) else 0)
        nd = len(ts)
        res["cls_ok"] = float((cks & ts).sum() / ts.sum()) if len(ts) and ts.sum() else None
    msv = P.ms[im]; msv = msv[~np.isnan(msv)]
    cv = P.cost[im]; cv = cv[~np.isnan(cv)]
    res.update({"n_img": int(im.sum()), "n_gt": n_gt, "n_det": nd, "ap": ap, "conf": used,
                "ms": float(msv.mean()) if len(msv) else None, "ms_med": float(np.median(msv)) if len(msv) else None,
                "cost": float(cv.sum()) if len(cv) else None,
                "cost_per_img": float(cv.mean()) if len(cv) else None})
    # efficiency ratios: value ÷ total cost, and value ÷ cost per image (time = mean ms per image); None without cost
    tc, ci = res["cost"], res["cost_per_img"]
    for key, v in (("f1", res["f1"]), ("p", res["p"]), ("r", res["r"]), ("time", res["ms"])):
        res[f"{key}_per_cost"] = v / tc if v is not None and tc else None
        res[f"{key}_per_cost_img"] = v / ci if v is not None and ci else None
    if n_gt == 0:  # nothing to judge in this subset/dataset
        res.update({"p": None, "r": None, "f1": None, "ap": None, "cls_ok": None})
    if cur is not None:
        res["curve"] = cur
    return res


# ---- letters -------------------------------------------------------------------------------------
def _norm_letter(s):
    return str(s or "").strip().upper()[:1]


def letters(matched, keys, sub):
    """Letter recognition over the ground-truth objects that carry a letter (truth.json "letter").
    Only objects the model detected (matched at the chosen IoU) can be judged; undetected ones count as missed.
    Returns totals plus a confusion table gt letter -> predicted letter ('' = model gave no letter)."""
    conf = {}
    n_gt = missed = false_letter = nonletter = 0
    for k in keys:
        m = matched.get(k)
        if not m:
            continue
        gts, seen = m["gts"], set()
        for d, tp, mg in m["dets"]:
            if not tp:
                continue
            g = gts[mg]
            if not flag_ok(sub, g[2]):
                continue
            seen.add(mg)
            gl, pl = _norm_letter(g[5]), _norm_letter(d.get("letter"))
            if gl:
                conf.setdefault(gl, {}).setdefault(pl, 0)
                conf[gl][pl] += 1
            else:
                nonletter += 1
                false_letter += bool(pl)
        for j, g in enumerate(gts):
            if _norm_letter(g[5]) and flag_ok(sub, g[2]):
                n_gt += 1
                missed += j not in seen
    detected = n_gt - missed
    correct = sum(v.get(L, 0) for L, v in conf.items())
    answered = sum(c for v in conf.values() for p, c in v.items() if p)
    per = {}
    for L, v in sorted(conf.items()):
        n = sum(v.values())
        wrong = sorted(((p, c) for p, c in v.items() if p != L), key=lambda x: -x[1])
        per[L] = {"n": n, "correct": v.get(L, 0), "acc": v.get(L, 0) / n if n else None,
                  "top_wrong": wrong[0][0] if wrong else None, "top_wrong_n": wrong[0][1] if wrong else 0,
                  "errors": sum(c for _, c in wrong)}
    errors = detected - correct
    top1 = sum(x["top_wrong_n"] for x in per.values())
    pairs = {}
    for L, v in conf.items():
        for p, c in v.items():
            if p and p != L:
                a, b = sorted((L, p))
                pairs[(a, b)] = pairs.get((a, b), 0) + c
    return {"n_gt_letter": n_gt, "detected": detected, "missed": missed, "correct": correct, "answered": answered,
            "errors": errors, "acc_detected": correct / detected if detected else None,
            "acc_overall": correct / n_gt if n_gt else None, "answer_rate": answered / detected if detected else None,
            "false_letter": false_letter, "nonletter_matched": nonletter,
            "false_letter_rate": false_letter / nonletter if nonletter else None,
            "top1_share": top1 / errors if errors else None,
            "confusion": conf, "per_letter": per,
            "pairs": sorted(([a, b, c] for (a, b), c in pairs.items()), key=lambda x: -x[2])}


# ---- per class -----------------------------------------------------------------------------------
def perclass(matched, keys, sub, conf, names, agn=None):
    """Per ground-truth class counts at confidence `conf` (None = no cut-off) for one subset.
    -> {dataset: {class name: [gt, found, tp, fp]}}; gt/found/FN follow the ground-truth object's class, TP the class
    of the object a detection matched, FP the class the detection claimed. 'ALL' sums the datasets.
    Two more counters per class when `agn` (the same entry matched without looking at classes) is given: [4] boxes
    that landed on an object of this class, [5] of those the ones with the right class (class registration)."""
    out = {"ALL": {}}

    def add(ds, cn, i, v=1):
        for d in (ds, "ALL"):
            out.setdefault(d, {}).setdefault(cn, [0, 0, 0, 0, 0, 0])[i] += v

    for k in keys if agn is not None else ():
        m = agn.get(k)
        if not m:
            continue
        gts = m["gts"]
        for (d, tp, mg), ok in zip(m["dets"], m.get("cok") or [False] * len(m["dets"])):
            c = d["conf"] if d["conf"] is not None else 1.0
            if not tp or (conf is not None and c < conf):
                continue
            g = gts[mg]
            if flag_ok(sub, g[2]):
                cn = g[4] or names.get(g[1], str(g[1]))
                add(k.split("/")[0], cn, 4)
                if ok:
                    add(k.split("/")[0], cn, 5)

    for k in keys:
        m = matched.get(k)
        if not m:
            continue
        ds = k.split("/")[0]
        gts, found = m["gts"], set()
        for d, tp, mg in m["dets"]:
            c = d["conf"] if d["conf"] is not None else 1.0
            if (conf is not None and c < conf) or mg == -2:
                continue
            if tp:
                g = gts[mg]
                if flag_ok(sub, g[2]):
                    add(ds, g[4] or names.get(g[1], str(g[1])), 2)
                    found.add(mg)
            else:
                add(ds, d.get("name") or names.get(d["cls"], str(d["cls"])), 3)
        for j, g in enumerate(gts):
            if flag_ok(sub, g[2]):
                cn = g[4] or names.get(g[1], str(g[1]))
                add(ds, cn, 0)
                if j in found:
                    add(ds, cn, 1)
    return out
