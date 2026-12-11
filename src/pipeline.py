"""Two-tier pipeline glue: Tier-2 feature extraction over window sets (cached), CP calibration and rank
selection, feature assembly, classifiers, window/campaign evaluation.  Used by E3, E4, E5, E6."""
from __future__ import annotations

import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

import d2common as C
import evalmetrics as M
import ics_tokens as IT
import testbed as tb
import tier2 as T2

GRAPH_VARIANTS = {
    "meta": dict(t1="meta", temporal=True, src=True),
    "fixed100": dict(t1="fixed100", temporal=True, src=True),
    "heuristic": dict(t1="heuristic", temporal=True, src=True),
    "meta_notemp": dict(t1="meta", temporal=False, src=True),
    "meta_nosrc": dict(t1="meta", temporal=True, src=False),
    "t1ref": dict(t1="ref", temporal=True, src=True),        # rounds: window of the refined (frozen) Tier 1
}
STRIDE = dict(train=18, val=6, atk=6, test=6)
RANKS_KEEP = (2, 4, 8, 12)


def window_sets(ds):
    sb = tb.split_bounds(ds["meta"])
    out = {}
    for k, (a, b) in sb.items():
        a0 = max(a, 360) if k == "train" else a          # skip the first hour (history warm-up)
        out[k] = np.arange(a0 + STRIDE[k] - 1, b, STRIDE[k])
    return out


def tokenize(ds):
    tx = ds["tx"]
    sb = tb.split_bounds(ds["meta"], "sec")
    tokz = IT.Tokenizer().fit(tx, (tx["t"] < sb["train"][1]) & (tx["stage"] == 0))
    return tokz, tokz.transform(tx), IT.fc_group(tx["fc"])


def tier1_window_scores(z, steps, span=6):
    """Window-level Tier-1 score = max of step scores in (s-span, s]."""
    zz = np.nan_to_num(z, nan=-1e9)
    idx = steps[:, None] - np.arange(span)[None, :]
    return zz[np.clip(idx, 0, len(zz) - 1)].max(1)


def h1_profile(diags, r_max=12):
    prof = np.zeros(r_max)
    for h0, h1 in diags:
        p = np.sort(h1[:, 1] - h1[:, 0])[::-1] if len(h1) else np.zeros(0)
        q = np.zeros(r_max)
        q[: min(r_max, len(p))] = p[:r_max]
        prof += q
    return prof / max(len(diags), 1)


def build_variant(seed, gvar, ds=None, tokpack=None, t1=None, log=C.log, keep_test_X=False, rank_from=None):
    """Compute (or load) Tier-2 features for all window sets of one seed and graph variant."""
    path = C.CACHE / f"t2_s{seed}_{gvar}.pkl"
    if path.exists():
        with open(path, "rb") as fh:
            return pickle.load(fh)
    spec = GRAPH_VARIANTS[gvar]
    ds = ds or tb.get_dataset(seed)
    tokz, tok, fcg = tokpack or tokenize(ds)
    t1 = t1 if t1 is not None else np.load(C.CACHE / f"t1_s{seed}.npz")
    w = np.array(t1[f"w_{spec['t1']}"], dtype=float)
    bad = ~np.isfinite(w)                   # steps not scored by Tier 1 (stream edges): carry last window
    if bad.any():
        idx = np.where(~bad, np.arange(len(w)), 0)
        np.maximum.accumulate(idx, out=idx)
        w = w[idx]
        w[~np.isfinite(w)] = 100.0
    ext = T2.Tier2(tok, ds["tx"]["t"], fcg, temporal=spec["temporal"], src_token=spec["src"])
    sets = window_sets(ds)
    tm = C.Timer()
    res = dict(seed=seed, gvar=gvar, sets={k: v.tolist() for k, v in sets.items()}, feats={})
    # ---- pass A: normal training windows -> calibration
    Xs, diags, rates = [], [], []
    for s in sets["train"]:
        g = ext.graph((s + 1) * tb.STEP, w[s])
        Xs.append(g["X"].astype(np.float32))
        diags.append(ext.persistence(g["A"], g["counts"] > 0))
        rates.append(np.log(g["rate"] + 1e-3))
    p0 = np.concatenate([d[0][:, 1] - d[0][:, 0] for d in diags if len(d[0])]) if diags else np.zeros(1)
    p1 = np.concatenate([d[1][:, 1] - d[1][:, 0] for d in diags if len(d[1])] or [np.zeros(1)])
    ext.pers_thr = (float(np.percentile(p0, 5)), float(np.percentile(p1, 5)))
    Xcal = np.concatenate(Xs[::2], 0)          # every 2nd training window -> calibration tensor
    prof = h1_profile(diags)
    if rank_from is None:
        sel, fits = T2.select_rank(Xcal, prof, seed=seed, n_iter=100)
        models = {R: T2.absorb(*fits[R]) for R in set(RANKS_KEEP) | {sel["r_star"], sel["r_cc"]}}
    else:   # reuse the rank chosen for another variant, fit only that rank (+ kept ones)
        sel = dict(rank_from)
        models = {}
        for R in set(RANKS_KEEP) | {sel["r_star"], sel["r_cc"]}:
            wgt, fac, _ = T2.fit_cp(Xcal, R, seed, 100)
            models[R] = T2.absorb(wgt, fac)
    res["rank_selection"] = sel
    res["pers_thr"] = ext.pers_thr
    res["h1_profile"] = prof.tolist()
    res["t_calib_s"] = tm.lap()
    log(f"  [{gvar}] calibration: R*={sel['r_star']} R_cc={sel['r_cc']} thr={ext.pers_thr} ({res['t_calib_s']:.0f}s)")

    def cpf(X):
        out = {}
        for R, fac in models.items():
            ext.set_cp(fac)
            out[R] = ext.cp_features(X)
        return out

    store = {"train": (sets["train"], Xs, diags, rates)}
    test_X = []
    for name in ("val", "atk", "test"):
        Xl, dl, rl = [], [], []
        for s in sets[name]:
            g = ext.graph((s + 1) * tb.STEP, w[s])
            present = g["counts"] > 0
            h0, h1 = ext.persistence(g["A"], present)
            Xl.append(g["X"].astype(np.float32))
            dl.append((h0, h1))
            rl.append(np.log(g["rate"] + 1e-3))
        store[name] = (sets[name], Xl, dl, rl)
        if name == "test" and keep_test_X:
            test_X = Xl[::3]
    for name, (steps, Xl, dl, rl) in store.items():
        cp = [cpf(X) for X in Xl]
        L0 = np.stack([T2.landscape(_filt(h0, ext.pers_thr[0])).ravel() for h0, h1 in dl])
        L1 = np.stack([T2.landscape(_filt(h1, ext.pers_thr[1])).ravel() for h0, h1 in dl])
        L1raw = np.stack([T2.landscape(h1).ravel() for h0, h1 in dl])
        ts_ = np.stack([_topo_stats(h0, h1, ext.pers_thr) for h0, h1 in dl])
        p1top = np.stack([h1_profile([(h0, h1)]) for h0, h1 in dl])
        res["feats"][name] = dict(steps=np.asarray(steps), rate=np.asarray(rl)[:, None],
                                  cp={R: np.stack([c[R] for c in cp]) for R in models},
                                  L0=L0, L1=L1, L1raw=L1raw, topo=ts_, p1top=p1top)
    res["t_total_s"] = tm.lap() + res["t_calib_s"]
    res["n_windows"] = {k: len(v) for k, v in sets.items()}
    if keep_test_X:
        res["test_X_sub"] = test_X
        res["train_X"] = Xs
    with open(path, "wb") as fh:
        pickle.dump(res, fh)
    # small pickle with the calibrated extractor state (for E6 / latency)
    with open(C.CACHE / f"t2_s{seed}_{gvar}_ext.pkl", "wb") as fh:
        pickle.dump(dict(pers_thr=ext.pers_thr, models=models, r_star=sel["r_star"], r_cc=sel["r_cc"],
                         tokenizer=tokz.edges, spec=spec), fh)
    log(f"  [{gvar}] features done in {res['t_total_s']:.0f}s")
    return res


def _diagrams(ext, s, w):
    g = ext.graph((s + 1) * tb.STEP, w[s])
    return ext.persistence(g["A"], g["counts"] > 0)


def _filt(d, thr):
    if len(d) == 0:
        return d
    return d[(d[:, 1] - d[:, 0]) >= thr]


def _topo_stats(h0, h1, thr):
    p0 = h0[:, 1] - h0[:, 0] if len(h0) else np.zeros(0)
    p1 = h1[:, 1] - h1[:, 0] if len(h1) else np.zeros(0)
    k1 = p1[p1 >= thr[1]]
    k0 = p0[p0 >= thr[0]]
    return np.array([len(k1), k1.sum() if len(k1) else 0.0, k1.max() if len(k1) else 0.0, len(k0),
                     k0.sum() if len(k0) else 0.0])


def assemble(F, name, kind="full", rank=None):
    f = F["feats"][name]
    R = rank or F["rank_selection"]["r_star"]
    parts = [f["rate"]]
    if kind in ("full", "no_topo", "rank"):
        parts.append(f["cp"][R])
    if kind in ("full", "no_cp", "rank"):
        parts += [f["topo"], f["L0"], f["L1"]]
    if kind == "landscape_only":
        return f["L1raw"]
    return np.concatenate(parts, 1)


def labels(ds, steps):
    return ds["lab_step"][np.asarray(steps)].astype(int)


def fit_hgb(Xtr, ytr, seed):
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                         class_weight="balanced", random_state=seed, early_stopping=False)
    clf.fit(Xtr, ytr)
    return clf


def train_sets(F, ds, kind="full", rank=None):
    Xtr = np.concatenate([assemble(F, "train", kind, rank), assemble(F, "atk", kind, rank)], 0)
    ytr = np.concatenate([labels(ds, F["feats"]["train"]["steps"]), labels(ds, F["feats"]["atk"]["steps"])])
    return Xtr, ytr


def unsup_scorer(F):
    """Unsupervised Tier-2 score: robust z(CP residual) + robust z(L2 distance of landscapes to normal mean)."""
    tr = F["feats"]["train"]
    R = F["rank_selection"]["r_star"]
    res = tr["cp"][R][:, -1]
    lam = np.concatenate([tr["L0"], tr["L1"]], 1)
    mu = lam.mean(0)
    dist = np.linalg.norm(lam - mu, axis=1)
    st = [(np.median(x), 1.4826 * np.median(np.abs(x - np.median(x))) + 1e-9) for x in (res, dist)]

    def score(name):
        f = F["feats"][name]
        r = f["cp"][R][:, -1]
        d = np.linalg.norm(np.concatenate([f["L0"], f["L1"]], 1) - mu, axis=1)
        return (r - st[0][0]) / st[0][1] + (d - st[1][0]) / st[1][1]
    return score


def onset_steps(meta, lo, hi):
    reg = meta["regimes"]
    on = [t / tb.STEP for t in reg["r1"]]
    for s, e in reg["r2"]:
        on += [s / tb.STEP, e / tb.STEP]
    if reg.get("r3"):
        on.append(reg["r3"] / tb.STEP)
    return [o for o in on if lo <= o < hi]


def evaluate(ds, steps, alarm, stage_pred=None, gated=None):
    """Window-level binary metrics, drift FPR, stage macro-F1 and campaign metrics on test windows."""
    steps = np.asarray(steps)
    y = labels(ds, steps)
    alarm = np.asarray(alarm).astype(bool)
    r = M.prf(y > 0, alarm)
    on = onset_steps(ds["meta"], steps.min(), steps.max() + 1)
    near = np.array([any(abs(s - o) <= 60 for o in on) for s in steps])
    r3 = ds["meta"]["regimes"].get("r3")
    post = steps >= (r3 / tb.STEP if r3 else 1e18)
    norm = y == 0
    r["fpr_drift"] = float(alarm[norm & near].mean()) if (norm & near).any() else float("nan")
    r["fpr_post_r3"] = float(alarm[norm & post & ~near].mean()) if (norm & post & ~near).any() else float("nan")
    r["fpr_stationary"] = float(alarm[norm & ~post & ~near].mean())
    for s in (1, 2, 3, 4):
        m = y == s
        r[f"recall_stage{s}"] = float(alarm[m].mean()) if m.any() else float("nan")
    if stage_pred is not None:
        sp = np.asarray(stage_pred)
        r["stage_macro_f1"] = float(f1_score(y, sp, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0))
        r["stage_macro_f1_attack"] = float(f1_score(y, sp, labels=[1, 2, 3, 4], average="macro", zero_division=0))
    camps = [c for c in ds["meta"]["campaigns"] if c["split"] == "test"]
    cm = M.campaign_metrics(camps, (steps + 1) * tb.STEP, alarm)
    r["campaign_detection_rate"] = cm["detection_rate"]
    r["campaign_early_rate"] = cm["early_rate"]
    r["campaign_mean_delay_min"] = cm["mean_delay_min"]
    r["campaign_rows"] = cm["rows"]
    if gated is not None:
        r["frac_tier2"] = float(np.mean(gated))
    return r


def iforest_baseline(ds, tok, sets, seed):
    t = ds["tx"]["t"]
    feats = {k: np.stack([T2.bag_of_tokens(tok, t, (s + 1) * tb.STEP) for s in sets[k]]) for k in ("train", "val", "test")}
    m = IsolationForest(n_estimators=200, random_state=seed).fit(feats["train"])
    sv = -m.score_samples(feats["val"])
    st = -m.score_samples(feats["test"])
    return st, float(np.percentile(sv, 99))


def certified_lr(F, ds, seed, C_reg=1.0):
    """Logistic regression (attack vs normal) on unfiltered H1 landscapes (certified variant)."""
    Xtr = np.concatenate([F["feats"]["train"]["L1raw"], F["feats"]["atk"]["L1raw"]], 0)
    ytr = np.concatenate([labels(ds, F["feats"]["train"]["steps"]), labels(ds, F["feats"]["atk"]["steps"])]) > 0
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(C=C_reg, max_iter=3000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    w_eff = lr.coef_[0] / sc.scale_                    # weights in the UNstandardised landscape space
    b_eff = lr.intercept_[0] - (lr.coef_[0] * sc.mean_ / sc.scale_).sum()
    return dict(w=w_eff, b=b_eff, lr=lr, sc=sc)


# ------------------------------------------------------------------------------------------------
# Improvement rounds (track T2): CP features for every rank 1..R_max and polling-conformance features,
# added on top of the cached Tier-2 features (persistence is NOT recomputed).
def t1_window(seed, t1key="meta", t1=None):
    t1 = t1 if t1 is not None else np.load(C.CACHE / f"t1_s{seed}.npz")
    w = np.array(t1[f"w_{t1key}"], dtype=float)
    bad = ~np.isfinite(w)
    if bad.any():
        idx = np.where(~bad, np.arange(len(w)), 0)
        np.maximum.accumulate(idx, out=idx)
        w = w[idx]
        w[~np.isfinite(w)] = 100.0
    return w


def extend_variant(seed, gvar="meta", ds=None, tokpack=None, r_max=12, log=C.log, tag="", t1=None):
    """Load the cached Tier-2 features of (seed, gvar) and add, for every window set,
    cp_all[R] (R = 1..r_max; same CP fits as select_rank) and poll (PollingConformance features over the
    Tier-2 window support).  Cached in results/cache/t2x_s<seed>_<gvar><tag>.pkl."""
    path = C.CACHE / f"t2x_s{seed}_{gvar}{tag}.pkl"
    if path.exists():
        with open(path, "rb") as fh:
            return pickle.load(fh)
    F = build_variant(seed, gvar, ds, tokpack, t1=t1)
    spec = GRAPH_VARIANTS[gvar]
    ds = ds or tb.get_dataset(seed)
    tokz, tok, fcg = tokpack or tokenize(ds)
    w = t1_window(seed, spec["t1"], t1)
    ext = T2.Tier2(tok, ds["tx"]["t"], fcg, temporal=spec["temporal"], src_token=spec["src"])
    tm = C.Timer()
    Xw = {name: [ext.graph((s + 1) * tb.STEP, w[s])["X"] for s in F["feats"][name]["steps"]]
          for name in ("train", "val", "atk", "test")}
    Xcal = np.concatenate(Xw["train"][::2], 0)
    sel, fits = T2.select_rank(Xcal, np.asarray(F["h1_profile"]), seed=seed, n_iter=100, r_max=r_max)
    models = {R: T2.absorb(*fits[R]) for R in range(1, r_max + 1)}
    pc = T2.PollingConformance(ds["tx"])
    for name in ("train", "val", "atk", "test"):
        f = F["feats"][name]
        cpa = {}
        for R, fac in models.items():
            ext.set_cp(fac)
            cpa[R] = np.stack([ext.cp_features(X) for X in Xw[name]])
        f["cp_all"] = cpa
        st = np.asarray(f["steps"])
        L = 3 * ext.kappa * np.maximum(w[st], 1.0) * tb.STEP
        f["poll"] = pc.features((st + 1) * tb.STEP, L)
    F["rank_selection_all"] = sel
    F["t_extend_s"] = tm.lap()
    with open(path, "wb") as fh:
        pickle.dump(F, fh)
    log(f"  [{gvar}{tag}] extended features (all ranks + polling) in {F['t_extend_s']:.0f}s")
    return F


def assemble_x(F, name, rank=None, poll=False, cp=True, topo=True):
    """Feature matrix for the rounds: rate + CP(rank) + topo/landscapes (+ polling-conformance)."""
    f = F["feats"][name]
    R = rank or F["rank_selection"]["r_star"]
    parts = [f["rate"]]
    if cp:
        parts.append(f["cp_all"][R] if "cp_all" in f else f["cp"][R])
    if topo:
        parts += [f["topo"], f["L0"], f["L1"]]
    if poll:
        parts.append(f["poll"])
    return np.concatenate(parts, 1)
