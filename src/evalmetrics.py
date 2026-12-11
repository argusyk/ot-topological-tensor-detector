"""Evaluation helpers (point-wise, drift-period, event-wise and campaign-level metrics)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score


def auroc(y, s):
    y = np.asarray(y).astype(bool)
    s = np.nan_to_num(np.asarray(s, float), nan=-1e9)
    if y.all() or (~y).all():
        return float("nan")
    return float(roc_auc_score(y, s))


def auprc(y, s):
    y = np.asarray(y).astype(bool)
    s = np.nan_to_num(np.asarray(s, float), nan=-1e9)
    if y.all() or (~y).all():
        return float("nan")
    return float(average_precision_score(y, s))


def prf(y, alarm):
    y = np.asarray(y).astype(bool)
    a = np.asarray(alarm).astype(bool)
    tp = int((a & y).sum())
    fp = int((a & ~y).sum())
    fn = int((~a & y).sum())
    tn = int((~a & ~y).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    return dict(precision=p, recall=r, f1=f, fpr=fpr, tp=tp, fp=fp, fn=fn, tn=tn)


def best_f1(y, s):
    y = np.asarray(y).astype(bool)
    s = np.nan_to_num(np.asarray(s, float), nan=-1e9)
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    i = int(np.nanargmax(f[:-1])) if len(f) > 1 else 0
    return dict(f1=float(f[i]), precision=float(p[i]), recall=float(r[i]), thr=float(t[min(i, len(t) - 1)]))


def near_mask(n, onsets, half_width, offset=0):
    """Boolean mask of indices within +-half_width of any onset (indices relative to `offset`)."""
    m = np.zeros(n, bool)
    for o in onsets:
        a = int(o) - offset - half_width
        b = int(o) - offset + half_width + 1
        a, b = max(a, 0), min(b, n)
        if a < b:
            m[a:b] = True
    return m


def intervals(y):
    """Contiguous runs of y>0 -> list of (start, end_exclusive)."""
    y = (np.asarray(y) > 0).astype(np.int8)
    d = np.diff(np.r_[0, y, 0])
    s = np.flatnonzero(d == 1)
    e = np.flatnonzero(d == -1)
    return list(zip(s, e))


def event_metrics(y, alarm, step_s=1.0):
    """Event-wise recall (>=1 alarm inside the interval) and mean delay to the first alarm."""
    ev = intervals(y)
    a = np.asarray(alarm).astype(bool)
    det, delays = 0, []
    for s, e in ev:
        idx = np.flatnonzero(a[s:e])
        if len(idx):
            det += 1
            delays.append(idx[0] * step_s)
    return dict(n_events=len(ev), detected=det, recall=det / len(ev) if ev else float("nan"),
                mean_delay_s=float(np.mean(delays)) if delays else float("nan"),
                median_delay_s=float(np.median(delays)) if delays else float("nan"))


def campaign_metrics(campaigns, alarm_times_s, alarm_flags, horizon_after_s=0.0):
    """Campaign detection rate, early detection (before stage C start) and delay from campaign start.
    alarm_times_s: times (s) of evaluated windows; alarm_flags: bool alarms at these times."""
    t = np.asarray(alarm_times_s, float)
    al = np.asarray(alarm_flags).astype(bool)
    rows = []
    for c in campaigns:
        st = c["stages"]
        a = min(s[1] for s in st)
        b = max(s[2] for s in st) + horizon_after_s
        hits = t[al & (t >= a) & (t <= b)]
        c_start = [s[1] for s in st if s[0] == 3]
        det = len(hits) > 0
        first = float(hits.min()) if det else None
        early = None
        if c_start:
            early = bool(det and first < c_start[0])
        rows.append(dict(cid=c["cid"], detected=det, delay_min=(first - a) / 60 if det else None,
                         has_C=bool(c_start), early=early, stealth=c["stealth"], spoof=c["spoof"]))
    n = len(rows)
    det = [r for r in rows if r["detected"]]
    withC = [r for r in rows if r["has_C"]]
    return dict(n=n, detection_rate=len(det) / n if n else float("nan"),
                early_rate=(sum(1 for r in withC if r["early"]) / len(withC)) if withC else float("nan"),
                mean_delay_min=float(np.mean([r["delay_min"] for r in det])) if det else float("nan"),
                rows=rows)
