"""Shared helpers of the T1 HAI round experiments: data loading (pandas only), PCA residual, the soft-window
wrapper (adaptive normalisation of a score stream, H2/H3), top-k scorer (H1/H4) and event-level metrics.

HAI 23.05 directory: --hai-dir argument > D2_HAI_DIR environment variable > data/raw_hai_23.05.
test2 (final data) is read only by the final evaluation, after results/FROZEN_CONFIG.json exists; its labels are
aligned to the data BY ROW POSITION (the label file's timestamps are floored to the minute).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import d2common as C

import numpy as np

import evalmetrics as M
import loaders as LD

RAW_DEFAULT = C.DATA / "raw_hai_23.05"
TEST2_DEFAULT = C.DATA / "raw_hai_23.05_test2"
HAI_FILES = ("hai-train1.csv", "hai-test1.csv", "label-test1.csv")


def hai_dir(arg=None):
    return Path(arg) if arg else Path(os.environ.get("D2_HAI_DIR", RAW_DEFAULT))


def load(raw, use_cache=True):
    """train1 / test1 as in E8 (tag selection + standardisation on train1).  Cached locally (results/cache is not
    part of the repository)."""
    cp = C.CACHE / "r1hai_train1_test1.npz"
    if use_cache and cp.exists():
        z = np.load(cp, allow_pickle=False)
        return z["Xtr"], z["Xte"], z["y"].astype(int), dict(keep=z["keep"].tolist(), mu=z["mu"], sd=z["sd"])
    missing = [f for f in HAI_FILES if not (raw / f).exists()]
    if missing:
        raise FileNotFoundError(f"HAI 23.05 files {missing} not found in {raw}; see README (HAI data).")
    tr = LD.load_hai_csv(raw / "hai-train1.csv")
    te = LD.load_hai_csv(raw / "hai-test1.csv", raw / "label-test1.csv")
    keep = LD.hai_select_tags(tr["X"], tr["tags"])
    Xtr, Xte, (mu, sd) = LD.hai_standardise(tr["X"][:, keep], te["X"][:, keep])
    y = te["y"].astype(int)
    np.savez_compressed(cp, Xtr=Xtr, Xte=Xte, y=y, keep=np.array(keep), mu=mu, sd=sd,
                        tags=np.array([tr["tags"][j] for j in keep]))
    return Xtr, Xte, y, dict(keep=keep, mu=mu, sd=sd)


def load_test2(raw2, keep, mu, sd, clip=20.0):
    """FINAL data: hai-test2.csv + label-test2.csv, labels aligned by row position (same row count required)."""
    import pandas as pd
    te = LD.load_hai_csv(raw2 / "hai-test2.csv")
    lab = pd.read_csv(raw2 / "label-test2.csv")
    lab.columns = [c.strip() for c in lab.columns]
    lc = [c for c in lab.columns if c.lower() in ("label", "attack")]
    if len(lab) != len(te["X"]):
        raise ValueError(f"label rows {len(lab)} != data rows {len(te['X'])}")
    y = (lab[lc[0]].to_numpy() > 0).astype(int)
    X = te["X"][:, keep]
    Xs = np.clip(np.nan_to_num((X - mu) / sd), -clip, clip).astype(np.float32)
    return Xs, y


# ----------------------------------------------------------------------------------------------- PCA
def fit_pca(Xtr, seed=0, n_sub=50000):
    """E8 baseline: PCA (95 % variance) on a random 50 000-sample subset of the first 90 % of train1."""
    from sklearn.decomposition import PCA
    n_tr = int(0.9 * len(Xtr))
    rng = np.random.default_rng(seed)
    sub = rng.choice(n_tr, n_sub, replace=False)
    return PCA(n_components=0.95, random_state=seed).fit(Xtr[sub])


def pca_residual(pca, X, per_tag=False, batch=100000):
    out = []
    for a in range(0, len(X), batch):
        x = X[a:a + batch]
        r = (x - pca.inverse_transform(pca.transform(x))) ** 2
        out.append(r if per_tag else r.mean(1))
    return np.concatenate(out, 0)


# ----------------------------------------------------------------------------------------------- wrapper
def kernel(W, kappa=0.5, lh=None):
    lh = int(lh or max(3, round(3 * kappa * W)))
    lag = np.arange(lh + 1, dtype=np.float64)
    k = np.exp(-lag ** 2 / (2 * (kappa * W) ** 2))
    k[0] = 0.0                                  # history up to t-1 only
    return k


def soft_normalise(u, W, mu0, sd0, kappa=0.5, n0=5.0):
    """Adaptive (Gaussian soft-window) normalisation of a score stream u with a FIXED window W:
    z_t = (u_t - mu_t)/sd_t, mu_t / sd_t = kernel-weighted mean / sd of u_{t-1}, u_{t-2}, ... (kernel O4 eq. 2,
    kappa = 0.5, history 3*kappa*W), both shrunk towards the validation prior (mu0, sd0) with n0 pseudo-obs."""
    from scipy.signal import fftconvolve
    u = np.asarray(u, np.float64)
    k = kernel(W, kappa)
    s1 = fftconvolve(u, k)[: len(u)]
    s2 = fftconvolve(u ** 2, k)[: len(u)]
    m = np.minimum(np.cumsum(k)[np.minimum(np.arange(len(u)), len(k) - 1)], k.sum())
    mu = (s1 + n0 * mu0) / (m + n0)
    mm = np.maximum(m, 1e-12)
    var_w = np.maximum(s2 / mm - (s1 / mm) ** 2, 0.0)
    var = (m * var_w + n0 * sd0 ** 2) / (m + n0)
    return (u - mu) / np.sqrt(np.maximum(var, 1e-12))


def soft_normalise_var(u, w_seq, mu0, sd0, kappa=0.5, n0=5.0, lh=None, w_grid=None):
    """Adaptive normalisation with a time-varying window w_t (piecewise; evaluated on a grid of windows and
    linearly interpolated in log w between the two neighbouring grid values)."""
    w_grid = np.asarray(w_grid if w_grid is not None else np.geomspace(5, max(np.nanmax(w_seq), 10), 12))
    zs = np.stack([soft_normalise(u, w, mu0, sd0, kappa, n0) for w in w_grid], 1)
    lw = np.log(np.clip(w_seq, w_grid[0], w_grid[-1]))
    lg = np.log(w_grid)
    j = np.clip(np.searchsorted(lg, lw) - 1, 0, len(lg) - 2)
    a = (lw - lg[j]) / (lg[j + 1] - lg[j])
    i = np.arange(len(u))
    return (1 - a) * zs[i, j] + a * zs[i, j + 1]


# ----------------------------------------------------------------------------------------------- scorers
class TopKScorer:
    """Per-tag error normalisation (divide by the validation mean error of the tag) + top-k aggregation
    (mean of the k largest normalised errors), log, robust z on validation (median / MAD)."""

    def __init__(self, k=3):
        self.k = k

    def fit(self, err_val):
        m = np.nanmean(err_val, 0)
        self.scale = np.maximum(m, max(1e-2 * np.nanmean(m), 1e-4))
        raw = self._raw(err_val)
        self.med = np.nanmedian(raw)
        self.mad = 1.4826 * np.nanmedian(np.abs(raw - self.med)) + 1e-9
        z = (raw - self.med) / self.mad
        self.thr = {q: float(np.nanpercentile(z, q)) for q in (90, 95, 99, 99.5)}
        return self

    def _raw(self, err):
        e = np.nan_to_num(err / self.scale, nan=0.0)
        top = -np.sort(-e, axis=1)[:, : self.k]
        out = np.log(top.mean(1) + 1e-6)
        out[~np.isfinite(err).all(1)] = np.nan
        return out

    def score(self, err):
        return (self._raw(err) - self.med) / self.mad


# ----------------------------------------------------------------------------------------------- metrics
def chance_event_recall(y, alarm, n=200, seed=0):
    rng = np.random.default_rng(seed)
    al = np.asarray(alarm).astype(bool)
    rec = []
    for _ in range(n):
        k = int(rng.integers(len(al) // 10, len(al) - len(al) // 10))
        rec.append(M.event_metrics(y, np.roll(al, k), step_s=1.0)["recall"])
    return dict(event_recall_chance_mean=float(np.mean(rec)), event_recall_chance_p95=float(np.percentile(rec, 95)))


def alarm_segments(alarm, gap=60):
    """Runs of alarms, merged when separated by fewer than `gap` steps."""
    runs = M.intervals(alarm)
    seg = []
    for s, e in runs:
        if seg and s - seg[-1][1] < gap:
            seg[-1] = (seg[-1][0], e)
        else:
            seg.append((s, e))
    return seg


def event_level(y, alarm, gap=60, tol=60, step_s=1.0):
    ev = M.event_metrics(y, alarm, step_s=step_s)
    segs = alarm_segments(alarm, gap)
    atk = M.intervals(y)
    ext = np.zeros(len(y), bool)
    for s, e in atk:
        ext[s:min(len(y), e + tol)] = True
    true_seg = sum(1 for s, e in segs if ext[s:e].any())
    n_seg = len(segs)
    prec = true_seg / n_seg if n_seg else float("nan")
    rec = ev["recall"]
    f1 = 2 * prec * rec / (prec + rec) if n_seg and (prec + rec) > 0 else 0.0
    normal_h = (np.asarray(y) == 0).sum() * step_s / 3600.0
    return dict(event_recall=rec, events_detected=ev["detected"], n_events=ev["n_events"],
                event_mean_delay_s=ev["mean_delay_s"], alarm_segments=n_seg, true_alarm_segments=true_seg,
                segment_precision=prec, event_f1=f1, false_segments_per_hour=(n_seg - true_seg) / normal_h)


def metrics(z, y, thr):
    z = np.asarray(z, float)
    alarm = np.nan_to_num(z, nan=-1e9) > thr
    r = dict(auroc=M.auroc(y, z), auprc=M.auprc(y, z))
    r.update(M.prf(y, alarm))
    r["best_f1_oracle"] = M.best_f1(y, z)["f1"]
    r.update(event_level(y, alarm))
    r.update(chance_event_recall(y, alarm))
    r["thr"] = float(thr)
    return r
