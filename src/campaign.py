"""Track T2 (improvement rounds): campaign-level reasoning on top of the two-tier cascade.

* Leave-one-campaign-out (LOCO) folds on the labelled attack-train day (one fold = one campaign slot).
* Risk-adaptive gating (closes the O2 <-> detector loop): an online threat level T(t) is raised by Tier-2
  attack posteriors of gated windows and decays as exp(-dt/tau) (the remedy proposed in O2); while T(t) is
  high the Tier-1 gate quantile is lowered (more windows reach Tier 2) and, optionally, the Tier-2 decision
  threshold for the current-or-later stages is lowered.
* Kill-chain filter: an HMM-style forward filter over hidden campaign states
      N (idle), A, B, C, D (stages), G1, G2, G3 (benign-looking gap after A / B / C)
  with left-to-right transitions that follow the ATT&CK-for-ICS ordering (recon -> collection ->
  manipulation -> impair, with skips; direct entry without A allowed).  Emissions are Tier-2 posteriors of
  a class-balanced classifier (proportional to class likelihoods), tempered by gamma; windows that are not
  sent to Tier 2 carry no emission.  All parameters are generic priors chosen on LOCO validation.
Everything is causal (filtering, no smoothing).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

import evalmetrics as M
import testbed as tb

N_CLASSES = 5
STATE_CLASS = np.array([0, 1, 2, 3, 4, 0, 0, 0])      # emission class of each hidden state
ATTACK_STATES = np.array([1, 2, 3, 4])
CAMPAIGN_STATES = np.array([1, 2, 3, 4, 5, 6, 7])


# ------------------------------------------------------------------------------------------------
def loco_folds(ds, steps):
    """Fold id (0..n_train_campaigns-1) of attack-train-day windows: campaigns are placed one per equal slot."""
    cfg = ds["meta"]["config"]
    n = cfg["n_train_campaigns"]
    slot = (cfg["atk_end"] - cfg["val_end"]) / n
    t = (np.asarray(steps) + 1) * tb.STEP
    return np.clip(((t - cfg["val_end"]) // slot).astype(int), 0, n - 1)


def maintenance_mask(ds, steps):
    t = (np.asarray(steps) + 1) * tb.STEP
    m = np.zeros(len(t), bool)
    for s, e in ds["meta"]["regimes"]["r2"]:
        m |= (t >= s) & (t < e)
    return m


# ------------------------------------------------------------------------------------------------
def cascade_base(z, thr_hi, proba):
    gate = z > thr_hi
    pred = np.argmax(proba, 1)
    stage = np.where(gate, pred, 0)
    return stage > 0, stage, gate


def cascade_threat(z, thr_hi, thr_lo, proba, tau_min, theta_T=0.5, theta_low=None, dt_min=1.0, return_T=False):
    """Risk-adaptive gating with an exponentially decaying threat level (variants KC-a / KC-b).
    return_T: also return T after each window (includes that window's Tier-2 output)."""
    n = len(z)
    gate = np.zeros(n, bool)
    alarm = np.zeros(n, bool)
    stage = np.zeros(n, int)
    Tpost = np.zeros(n)
    T, m = 0.0, 1
    dec = np.exp(-dt_min / tau_min)
    for t in range(n):
        T *= dec
        high = T > theta_T
        g = z[t] > (thr_lo if high else thr_hi)
        gate[t] = g
        if not g:
            Tpost[t] = T
            continue
        p = proba[t]
        k = int(np.argmax(p))
        if k > 0:
            alarm[t], stage[t] = True, k
        elif high and theta_low is not None and p[m:].sum() > theta_low:
            alarm[t], stage[t] = True, m + int(np.argmax(p[m:]))
        if alarm[t]:
            T = max(T, 1.0 - p[0])
            m = max(m, stage[t]) if high else stage[t]
        if T <= theta_T:
            m = 1
        Tpost[t] = T
    if return_T:
        return alarm, stage, gate, Tpost
    return alarm, stage, gate


def threat_per_step(win_steps, Tpost, step_lo, step_hi, tau_min, step_s=tb.STEP):
    """Causal per-step threat level on Tier-1 steps [step_lo, step_hi): T(t) uses only windows ending strictly
    before step t (window s covers data up to the end of step s, so it is usable from step s + 1 on) and decays
    as exp(-dt/tau) since the last window."""
    t = np.arange(step_lo, step_hi)
    win_steps = np.asarray(win_steps)
    k = np.searchsorted(win_steps, t, side="left") - 1         # last window with s < t
    out = np.zeros(len(t))
    ok = k >= 0
    dt_min = (t[ok] - win_steps[k[ok]]) * step_s / 60.0
    out[ok] = np.asarray(Tpost)[k[ok]] * np.exp(-dt_min / tau_min)
    return t, out


def transition_matrix(eps, r_skip, d_stage, d_gap, w_end=0.5):
    """8x8 row-stochastic transition matrix per 1-min step (states N, A, B, C, D, G1, G2, G3)."""
    Tm = np.zeros((8, 8))
    # idle: start a campaign (A most likely; direct entry into B/C/D with relative weight r_skip)
    ent = np.array([1.0, r_skip, r_skip, r_skip])
    ent = eps * ent / ent.sum()
    Tm[0, 1:5] = ent
    Tm[0, 0] = 1 - ent.sum()
    ls = 1.0 / d_stage
    for k, g in ((1, 5), (2, 6), (3, 7)):
        Tm[k, k] = 1 - ls
        Tm[k, g] = ls
    Tm[4, 4] = 1 - ls
    Tm[4, 0] = ls
    lg = 1.0 / d_gap
    for g, m in ((5, 1), (6, 2), (7, 3)):
        nxt = np.arange(m + 1, 5)
        wts = 0.5 ** (nxt - m - 1)
        tot = wts.sum() + w_end
        Tm[g, g] = 1 - lg
        Tm[g, nxt] = lg * wts / tot
        Tm[g, 0] = lg * w_end / tot
    return Tm


def cascade_hmm(z, thr_hi, thr_lo, proba, Tm, gamma=1.0, theta=0.5, theta_T=0.5, floor=1e-4):
    """Kill-chain forward filter with risk-adaptive gating (variant KC-c).
    Gate threshold thr_lo while P(campaign active) > theta_T, else thr_hi.  Alarm if P(attack stage) > theta;
    stage = most probable attack stage when alarmed."""
    n = len(z)
    gate = np.zeros(n, bool)
    alarm = np.zeros(n, bool)
    stage = np.zeros(n, int)
    p_att = np.zeros(n)
    b = np.zeros(8)
    b[0] = 1.0
    for t in range(n):
        b = b @ Tm
        active = 1.0 - b[0]
        g = z[t] > (thr_lo if active > theta_T else thr_hi)
        gate[t] = g
        if g:
            e = np.maximum(proba[t], floor) ** gamma
            b = b * e[STATE_CLASS]
            b /= b.sum()
        pa = b[1:5]
        p_att[t] = pa.sum()
        if p_att[t] > theta:
            alarm[t] = True
            stage[t] = 1 + int(np.argmax(pa))
    return alarm, stage, gate, p_att


# ------------------------------------------------------------------------------------------------
def counts(y, alarm):
    y = np.asarray(y) > 0
    a = np.asarray(alarm, bool)
    return np.array([(a & y).sum(), (a & ~y).sum(), (~a & y).sum(), (~a & ~y).sum()], float)


def f1_from(c):
    tp, fp, fn, tn = c
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0,
                fpr=fp / (fp + tn) if fp + tn else float("nan"))


def span_mask(ds, steps, campaigns, after_s=600.0):
    """Windows inside a campaign span: first stage start .. last stage end + after_s."""
    t = (np.asarray(steps) + 1) * tb.STEP
    m = np.zeros(len(t), bool)
    for c in campaigns:
        a = min(s[1] for s in c["stages"])
        b = max(s[2] for s in c["stages"]) + after_s
        m |= (t >= a) & (t <= b)
    return m


_MAL_CACHE = {}


def malicious_in_support(ds, steps, w, kappa=0.5):
    """Number of malicious transaction records in the Tier-2 kernel support [t - 3 kappa w STEP, t] of each window."""
    key = id(ds["tx"]["t"])
    if key not in _MAL_CACHE:
        _MAL_CACHE.clear()
        _MAL_CACHE[key] = np.r_[0, np.cumsum(ds["tx"]["stage"] > 0)]
    cs = _MAL_CACHE[key]
    steps = np.asarray(steps)
    t_end = (steps + 1) * tb.STEP
    L = 3 * kappa * np.maximum(np.asarray(w)[steps], 1.0) * tb.STEP
    a = np.searchsorted(ds["tx"]["t"], t_end - L, side="left")
    b = np.searchsorted(ds["tx"]["t"], t_end, side="right")
    return cs[b] - cs[a]


def evaluate_segment(ds, steps, alarm, stage, gate, campaigns, w=None):
    """Window metrics + kill-chain diagnostics for any segment (attack-train day or test period).
    FPR is reported under three definitions: all normal-labelled windows ("fpr", original); normal windows
    outside campaign spans ("fpr_outside_spans", amended rule); normal windows whose kernel support contains no
    malicious record ("fpr_clean_support", needs the Tier-1 window w)."""
    steps = np.asarray(steps)
    y = ds["lab_step"][steps].astype(int)
    camp = ds["camp_step"][steps].astype(int)
    alarm = np.asarray(alarm, bool)
    r = M.prf(y > 0, alarm)
    norm = y == 0
    sp = span_mask(ds, steps, campaigns)
    r["fpr_inside_spans"] = float(alarm[norm & sp].mean()) if (norm & sp).any() else float("nan")
    r["fpr_outside_spans"] = float(alarm[norm & ~sp].mean()) if (norm & ~sp).any() else float("nan")
    r["n_normal_inside_spans"] = int((norm & sp).sum())
    r["n_normal_outside_spans"] = int((norm & ~sp).sum())
    if w is not None:
        mal = malicious_in_support(ds, steps, w) > 0
        r["frac_inspan_normal_with_malicious_support"] = float(mal[norm & sp].mean()) if (norm & sp).any() else float("nan")
        r["frac_normal_with_malicious_support"] = float(mal[norm].mean())
        r["fpr_clean_support"] = float(alarm[norm & ~mal].mean()) if (norm & ~mal).any() else float("nan")
        r["fpr_malicious_support"] = float(alarm[norm & mal].mean()) if (norm & mal).any() else float("nan")
    mm = maintenance_mask(ds, steps)
    r["fpr_maintenance"] = float(alarm[norm & mm].mean()) if (norm & mm).any() else float("nan")
    r["fpr_outside_maintenance"] = float(alarm[norm & ~mm].mean())
    r["n_normal_maintenance"] = int((norm & mm).sum())
    for s in (1, 2, 3, 4):
        k = y == s
        r[f"recall_stage{s}"] = float(alarm[k].mean()) if k.any() else float("nan")
        r[f"n_stage{s}"] = int(k.sum())
    r["stage_macro_f1"] = float(f1_score(y, stage, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0))
    r["frac_tier2"] = float(np.mean(gate))
    cm = M.campaign_metrics(campaigns, (steps + 1) * tb.STEP, alarm)
    r["campaign_detection_rate"] = cm["detection_rate"]
    r["campaign_early_rate"] = cm["early_rate"]
    r["campaign_mean_delay_min"] = cm["mean_delay_min"]
    noA = [c["cid"] for c in campaigns if all(s[0] != 1 for s in c["stages"])]
    r["n_campaigns_without_A"] = len(noA)
    if noA:
        k = np.isin(camp, noA) & (y > 0)
        r["recall_campaigns_without_A"] = float(alarm[k].mean()) if k.any() else float("nan")
        r["detection_campaigns_without_A"] = float(np.mean([row["detected"] for row in cm["rows"]
                                                            if row["cid"] in noA]))
    else:
        r["recall_campaigns_without_A"] = float("nan")
        r["detection_campaigns_without_A"] = float("nan")
    r["counts"] = counts(y, alarm).tolist()
    return r
