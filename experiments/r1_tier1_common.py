"""Shared helpers of the T1 round experiments (testbed preparation, cached pretrained encoder, validation
metrics).  Imported by experiments/r1_tier1_*.py and r2_tier1_*.py."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import d2common as C

import numpy as np
import torch

import evalmetrics as M
import testbed as tb
import tier1 as T1

DRIFT_HW = 60          # +-10 min (60 steps of 10 s) around benign onsets
SEEDS_DEV = [0, 1, 2]  # development seeds; seeds 3-7 are NOT generated before the freeze


def prepare(seed):
    """Same as experiments/e2_tier1.py::prepare."""
    assert seed in SEEDS_DEV, "only development seeds 0-2 may be used before the freeze"
    ds = tb.get_dataset(seed)
    X = T1.stream_features(ds)
    sb = tb.split_bounds(ds["meta"])
    st = T1.Standardizer().fit(X[sb["train"][0]:sb["train"][1]], T1.TRAFFIC_COUNT_IDX)
    Xs = st.transform(X)
    return ds, Xs, sb, st


def pretrained(seed, S, sb, cfg, d, log=C.log, n_pre=1200):
    """Window-conditioned pretrained encoder exactly as in E2 (cached in results/cache/r1t1_s<seed>_pre*)."""
    p = C.CACHE / f"r1t1_s{seed}_pre_enc.pt"
    pj = C.CACHE / f"r1t1_s{seed}_pre.json"
    enc0 = T1.Encoder(d, cfg["hidden"])
    if p.exists() and pj.exists():
        enc0.load_state_dict(torch.load(str(p)))
        return enc0, tuple(C.load_json(pj)["u_stats"])
    C.seed_all(seed)
    torch.manual_seed(seed)
    enc0 = T1.Encoder(d, cfg["hidden"])
    T1.pretrain(enc0, S, sb["train"], cfg, n_updates=n_pre, seed=seed, log=log)
    us = T1.loss_stats(enc0, S, sb["train"], cfg)
    import os
    tmp = p.with_name(p.stem + f".tmp{os.getpid()}.pt")
    torch.save(enc0.state_dict(), str(tmp))
    os.replace(tmp, p)                       # atomic: concurrent scripts may pretrain the same seed
    C.save_json(dict(u_stats=us), pj)
    return enc0, tuple(us)


def benign_onsets(meta, lo, hi):
    """(step, kind) of benign regime changes in [lo, hi): R1 onsets, R2 start and end, R3 onset."""
    reg = meta["regimes"]
    on = [(t / tb.STEP, "r1") for t in reg["r1"]]
    for s, e in reg["r2"]:
        on += [(s / tb.STEP, "r2"), (e / tb.STEP, "r2end")]
    if reg.get("r3"):
        on.append((reg["r3"] / tb.STEP, "r3"))
    return sorted([(int(o), k) for o, k in on if lo <= o < hi])


def stage_onsets(lab, lo, hi):
    """Steps in [lo, hi) where the stage label changes to a non-zero stage."""
    y = np.asarray(lab)
    ch = np.flatnonzero((y[1:] != y[:-1]) & (y[1:] > 0)) + 1
    return [int(c) for c in ch if lo <= c < hi]


def eval_range(z, w, thr, lab, onsets, lo, hi, r3_step=None):
    """Metrics of a score sequence on [lo, hi) (same definitions as E2::eval_variant)."""
    y = np.asarray(lab[lo:hi])
    zt = np.nan_to_num(z[lo:hi], nan=-1e9)
    wt = w[lo:hi] if w is not None else np.full(hi - lo, np.nan)
    near = M.near_mask(hi - lo, [o for o, _ in onsets], DRIFT_HW, offset=lo)
    post_r3 = np.zeros(hi - lo, bool)
    if r3_step is not None and lo <= r3_step < hi:
        post_r3[r3_step - lo:] = True
    alarm = zt > thr
    res = dict(auroc=M.auroc(y > 0, zt), auprc=M.auprc(y > 0, zt))
    res.update(M.prf(y > 0, alarm))
    norm = y == 0
    res["fpr_drift"] = float(alarm[norm & near].mean()) if (norm & near).any() else float("nan")
    res["fpr_stationary"] = float(alarm[norm & ~near & ~post_r3].mean())
    res["fpr_post_r3"] = float(alarm[norm & post_r3 & ~near].mean()) if post_r3.any() else float("nan")
    for s in (1, 2, 3, 4):
        m = y == s
        res[f"recall_stage{s}"] = float(alarm[m].mean()) if m.any() else float("nan")
        res[f"auroc_stage{s}"] = (M.auroc(np.r_[np.zeros(norm.sum()), np.ones(m.sum())], np.r_[zt[norm], zt[m]])
                                  if m.any() else float("nan"))
    res["best_f1_oracle"] = M.best_f1(y > 0, zt)["f1"]
    with np.errstate(all="ignore"):
        res["w_mean"] = float(np.nanmean(wt))
        res["w_std"] = float(np.nanstd(wt))
        res["w_near_shift"] = float(np.nanmean(wt[near])) if near.any() else float("nan")
        res["w_far"] = float(np.nanmean(wt[~near]))
        res["w_attack"] = float(np.nanmean(wt[y > 0])) if (y > 0).any() else float("nan")
        res["w_normal"] = float(np.nanmean(wt[norm]))
    return res


def evaluate_scores(err, w, ds, sb, scorer=None):
    """Calibrate on the validation split (99th percentile) and evaluate on the attack-train day (validation
    metrics) and on the test period (dev-test, development data).  Returns (z, cal, metrics)."""
    va, vb = sb["val"]
    cal = (scorer or T1.ScoreCalibrator()).fit(err[va:vb])
    z = cal.score(err)
    thr = cal.thr[99]
    meta = ds["meta"]
    out = {}
    for name in ("atk", "test"):
        lo, hi = sb[name]
        r3 = meta["regimes"].get("r3")
        out[name] = eval_range(z, w, thr, ds["lab_step"], benign_onsets(meta, lo, hi), lo, hi,
                               r3_step=int(r3 / tb.STEP) if (r3 and name == "test") else None)
    out["thr99"] = float(thr)
    return z, cal, out
