"""Sealed stress test R4, track T2: paired analysis STANDARD vs R4 of the frozen final pipelines (seeds 3-7).

Inputs: the standard final run (results/r3_t2_s<seed>.json, feature caches results/cache/t2x_s<seed>_{meta,t1ref}.pkl,
Tier-1 streams results/cache/t1_s<seed>.npz, t1r_s<seed>.npz) and the R4 run of experiments/r4_t2.py
(results/r4/r3_t2_s<seed>.json, results/r4/cache/t2x_s<seed>_*.pkl, Tier-1 streams results/cache/*_s<seed>_r4.npz).
Per-window outputs of every frozen variant are recomputed from the cached features with the frozen functions
(r3_t2_final.thresholds / fit_predict / cascade, campaign.evaluate_segment) and checked against both final jsons.

R4 window: test windows with step index >= t4/STEP - 1 (t4 = 102.5 h); index t4/STEP - 1 is the first one whose
frozen Tier-1 score already sees R4 data (one-step offset, T1-19).  Reported per seed and paired (bootstrap over
seeds, as in the final run):
  * inputs check: training / calibration / validation features and the pre-t4 test features, Tier-1 scores and
    gate thresholds, standard vs R4 (max abs difference); pre-t4 outputs (class probabilities, alarms);
  * FPR in the R4 window, (a) all normal windows and (b) normal windows outside campaign spans (+10 min); clean
    support and maintenance FPR there; Tier-2 load in the window; overall FPR (a) / (b), F1, stage A-D recall;
    detection and delay of the campaigns that start after t4;
  * which tier fires: the R4-window FPR with only Tier 1 seeing R4 (standard Tier-2 probabilities) and with only
    Tier 2 seeing R4 (standard Tier-1 scores);
  * how the polling-conformance features (v2) react: their values in the R4 window against the normal-train
    distribution, and the R4-window FPR when one feature block, or one polling feature, is reverted to its
    standard value (all other inputs as under R4; same fitted classifier);
  * the same main numbers with the causal one-step Tier-1 delay (z'[k] = z[k-1], frozen thresholds), secondary.
Run:   python experiments/r4_t2_analyse.py --seed 3        (per seed; output results/r4/r4_t2_s<seed>.json)
       python experiments/r4_t2_analyse.py --aggregate     (-> results/r4_t2.json)
Check: python experiments/r4_t2_analyse.py --seed 3 --selftest   (standard data on BOTH sides: every delta is 0)
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import d2common as C
C.setup_threads(2)

import numpy as np

import campaign as CA
import evalmetrics as M
import pipeline as P
import r3_t2_coupling as RC          # extra_fpr (post-R3 FPR); installs the CP guard (no CP is fitted here)
import r3_t2_final as R3
import testbed as tb
import testbed_r4 as TR4
import tier2 as T2

FINAL_SEEDS = (3, 4, 5, 6, 7)
T4_S = 4 * 86400 + 6.5 * 3600                     # R4 start (spec): test day 4, 06:30
K4 = int(round(T4_S / tb.STEP)) - 1               # first window step whose Tier-1 score sees R4 data
R4_DIR = C.RESULTS / "r4"
POLL_NAMES = ["offgrid_rate", "offgrid_frac", "nonperiodic_rate", "irregularity_z", "offgrid_max_unit", "periodic_rate"]
SETS = ("train", "val", "atk", "test")
MAIN = ["original", "original_single", "refined_t2", "refined_t2_single", "refined_all", "refined_all_single"]


# ------------------------------------------------------------------------------------------------ inputs
def side(seed, r4):
    if r4:
        ds = TR4.get_dataset(seed, r4=True)
        assert abs(ds["meta"]["regimes"]["r4"] - T4_S) < 1e-6, "unexpected t4"
        cache, t1o, t1r, res = R4_DIR / "cache", f"t1_s{seed}_r4.npz", f"t1r_s{seed}_r4.npz", R4_DIR / f"r3_t2_s{seed}.json"
    else:
        ds = tb.get_dataset(seed)
        cache, t1o, t1r, res = C.CACHE, f"t1_s{seed}.npz", f"t1r_s{seed}.npz", C.RESULTS / f"r3_t2_s{seed}.json"
    o, r = np.load(C.CACHE / t1o), np.load(C.CACHE / t1r)
    out = dict(ds=ds, res=C.load_json(res)["variants"], g={})
    for gvar, t1key, z, w in (("meta", "meta", o["z_meta"], o["w_meta"]), ("t1ref", "ref", r["z_ref"], r["w_ref"])):
        with open(cache / f"t2x_s{seed}_{gvar}.pkl", "rb") as fh:
            F = pickle.load(fh)
        out["g"][gvar] = dict(F=F, z=np.asarray(z, float), w=P.t1_window(seed, t1key, {f"w_{t1key}": w}))
    pc = T2.PollingConformance(ds["tx"], robust=True)          # v2 polling features, as in r3_t2_final.features
    for gv in out["g"].values():
        for k in SETS:
            st = np.asarray(gv["F"]["feats"][k]["steps"])
            gv["F"]["feats"][k]["poll"] = pc.features((st + 1) * tb.STEP, 3 * 0.5 * np.maximum(gv["w"][st], 1.0) * tb.STEP)
        gv["sets"] = {k: np.asarray(gv["F"]["feats"][k]["steps"]) for k in SETS}
        gv["thr"] = R3.thresholds(gv["z"], gv["sets"])
    return out


def rows_of(F, fz):
    rf, r0 = fz["refined"], int(F["rank_selection"]["r_star"])
    single = dict(family="single", q_hi=0)
    rows = {"original": ("meta", r0, False, fz["original"]["cascade"]),
            "original_single": ("meta", r0, False, single),
            "refined_t2": ("meta", rf["rank"], rf["poll"], rf["cascade"]),
            "refined_t2_single": ("meta", rf["rank"], rf["poll"], single),
            "abl_cascade_only": ("meta", r0, False, rf["cascade"]),
            "abl_features_only": ("meta", rf["rank"], rf["poll"], fz["original"]["cascade"])}
    if rf["rank"] not in (None, r0):
        rows["abl_original_rank"] = ("meta", r0, rf["poll"], rf["cascade"])
    rows["refined_all"] = ("t1ref", rf["rank"], rf["poll"], rf["cascade"])
    rows["refined_all_single"] = ("t1ref", rf["rank"], rf["poll"], single)
    return rows


def blocks(F, rank, poll):
    """Column ranges of assemble_x(F, ., rank, poll): rate | CP | topo + landscapes | polling."""
    f = F["feats"]["test"]
    w = [1, (f["cp_all"] if "cp_all" in f else f["cp"])[rank].shape[1],
         f["topo"].shape[1] + f["L0"].shape[1] + f["L1"].shape[1]] + ([f["poll"].shape[1]] if poll else [])
    names = ["rate", "cp", "topology_landscapes"] + (["polling"] if poll else [])
    e = np.cumsum([0] + w)
    assert e[-1] == P.assemble_x(F, "test", rank=rank, poll=poll).shape[1], "block widths"
    return {n: (int(e[i]), int(e[i + 1])) for i, n in enumerate(names)}


def fit(X, sets, ds, seed):
    """Same as r3_t2_final.fit_predict, but keeps the classifier (for the counterfactual block analysis)."""
    ytr = np.concatenate([P.labels(ds, sets["train"]), P.labels(ds, sets["atk"])])
    clf = P.fit_hgb(np.concatenate([X["train"], X["atk"]]), ytr, seed)
    return clf


def proba(clf, Xt):
    pr = np.zeros((len(Xt), CA.N_CLASSES))
    pr[:, clf.classes_] = clf.predict_proba(Xt)
    return pr


def maxdiff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    m = np.isfinite(a) | np.isfinite(b)
    return float(np.max(np.abs(np.nan_to_num(a[m], nan=1e30) - np.nan_to_num(b[m], nan=1e30)), initial=0.0))


def feat_arrays(f):
    out = {"rate": f["rate"], "topo": f["topo"], "L0": f["L0"], "L1": f["L1"], "L1raw": f["L1raw"], "poll_v2": f["poll"]}
    for R, v in f.get("cp_all", {}).items():
        out[f"cp_all_R{R}"] = v
    for R, v in f["cp"].items():
        out[f"cp_kept_R{R}"] = v
    return out


def input_check(S, Rr):
    res = {}
    for gvar in ("meta", "t1ref"):
        a, b = S["g"][gvar], Rr["g"][gvar]
        d = dict(r_star_std_r4=[int(a["F"]["rank_selection"]["r_star"]), int(b["F"]["rank_selection"]["r_star"])],
                 r_cc_std_r4=[int(a["F"]["rank_selection"]["r_cc"]), int(b["F"]["rank_selection"]["r_cc"])],
                 pers_thr_maxdiff=maxdiff(a["F"]["pers_thr"], b["F"]["pers_thr"]),
                 thresholds_maxdiff=maxdiff(list(a["thr"].values()), list(b["thr"].values())),
                 tier1_z_maxdiff_before_k4=maxdiff(a["z"][:K4], b["z"][:K4]),
                 tier1_w_maxdiff_before_k4=maxdiff(a["w"][:K4 + 1], b["w"][:K4 + 1]),
                 steps_equal=all(np.array_equal(a["sets"][k], b["sets"][k]) for k in SETS))
        for k in SETS:
            fa, fb = feat_arrays(a["F"]["feats"][k]), feat_arrays(b["F"]["feats"][k])
            m = a["sets"][k] < K4 if k == "test" else slice(None)
            per = {n: maxdiff(fa[n][m], fb[n][m]) for n in fa}
            d[f"{k}{'_before_k4' if k == 'test' else ''}_max_abs_diff"] = max(per.values())
            d[f"{k}{'_before_k4' if k == 'test' else ''}_worst_block"] = max(per, key=per.get)
        res[gvar] = d
    return res


# ------------------------------------------------------------------------------------------------ metrics
def window_metrics(ds, steps, a, g, camps, w, m):
    """Window metrics on the subset m (R4 window or pre-t4 part) of the test windows."""
    y = ds["lab_step"][steps]
    norm = (y == 0) & m
    sp = CA.span_mask(ds, steps, camps)
    mal = CA.malicious_in_support(ds, steps, w) > 0
    mm = CA.maintenance_mask(ds, steps)
    f = lambda k: float(a[k].mean()) if k.any() else float("nan")
    r = dict(fpr=f(norm), fpr_outside_spans=f(norm & ~sp), fpr_clean_support=f(norm & ~mal), fpr_maintenance=f(norm & mm),
             frac_tier2=float(np.mean(g[m])) if m.any() else float("nan"), n_windows=int(m.sum()), n_normal=int(norm.sum()),
             n_normal_outside_spans=int((norm & ~sp).sum()), n_normal_maintenance=int((norm & mm).sum()),
             n_false_alarms_outside_spans=int((a & norm & ~sp).sum()))
    for s in (1, 2, 3, 4):
        r[f"recall_stage{s}"] = f((y == s) & m)
        r[f"n_stage{s}"] = int(((y == s) & m).sum())
    r.update({k: v for k, v in M.prf(y[m] > 0, a[m]).items()})
    return r


def full_metrics(ds, steps, a, st, g, camps, w):
    r = CA.evaluate_segment(ds, steps, a, st, g, camps, w=w)
    r.update(RC.extra_fpr(ds, steps, a, camps))
    return r


def r4_campaigns(camps):
    return [c for c in camps if min(s[1] for s in c["stages"]) >= T4_S]


# ------------------------------------------------------------------------------------------------ per seed
def run_seed(seed, selftest=False):
    fz = R3.frozen()
    S, Rr = side(seed, False), side(seed, not selftest)
    if selftest:
        Rr["res"] = S["res"]
    camps = [c for c in S["ds"]["meta"]["campaigns"] if c["split"] == "test"]
    camps4 = r4_campaigns(camps)
    out = dict(seed=seed, selftest=selftest, k4=K4, t4_h=T4_S / 3600, campaigns_after_t4=[c["cid"] for c in camps4],
               inputs=input_check(S, Rr), rows={}, check={}, pre_t4_outputs={}, polling={}, causal_shift={})
    rows = rows_of(S["g"]["meta"]["F"], fz)
    rf = fz["refined"]
    cache = {}

    def model(sd, tag, gvar, rank, poll):
        key = (tag, gvar, rank, poll)
        if key not in cache:
            gv = sd["g"][gvar]
            X = {k: P.assemble_x(gv["F"], k, rank=rank, poll=poll) for k in SETS}
            clf = fit(X, gv["sets"], sd["ds"], seed)
            cache[key] = dict(X=X, clf=clf, pr=proba(clf, X["test"]))
        return cache[key]

    for name, (gvar, rank, poll, casc) in rows.items():
        gs, gr = S["g"][gvar], Rr["g"][gvar]
        steps = gs["sets"]["test"]
        m4 = steps >= K4
        ms, mr = model(S, "std", gvar, rank, poll), model(Rr, "r4", gvar, rank, poll)
        zs, zr = P.tier1_window_scores(gs["z"], steps), P.tier1_window_scores(gr["z"], steps)
        res = {}
        for tag, zt, thr, pr, ds in (("std", zs, gs["thr"], ms["pr"], S["ds"]), ("r4", zr, gr["thr"], mr["pr"], Rr["ds"]),
                                     ("only_t1_sees_r4", zr, gr["thr"], ms["pr"], Rr["ds"]),
                                     ("only_t2_sees_r4", zs, gs["thr"], mr["pr"], Rr["ds"])):
            a, st, g = R3.cascade(zt, thr, pr, casc)
            w = gs["w"] if tag == "std" else gr["w"]
            res[tag] = dict(r4_window=window_metrics(ds, steps, a, g, camps, w, m4))
            if tag in ("std", "r4"):
                fm = full_metrics(ds, steps, a, st, g, camps, w)
                res[tag]["full"] = {k: v for k, v in fm.items() if not isinstance(v, (list, dict))}
                res[tag]["pre_t4"] = window_metrics(ds, steps, a, g, camps, w, ~m4)
                res[tag]["campaigns_after_t4"] = M.campaign_metrics(camps4, (steps + 1) * tb.STEP, a)["rows"]
                res[tag]["_alarm"] = a
        frozen_res = S["res"][name], Rr["res"][name]
        out["check"][name] = dict(
            std_vs_r3_t2_final=abs(res["std"]["full"]["f1"] - frozen_res[0]["f1"]) + abs(res["std"]["full"]["fpr"] - frozen_res[0]["fpr"]),
            r4_vs_r4_run=abs(res["r4"]["full"]["f1"] - frozen_res[1]["f1"]) + abs(res["r4"]["full"]["fpr"] - frozen_res[1]["fpr"]))
        pre = ~m4
        out["pre_t4_outputs"][name] = dict(
            proba_max_abs_diff=maxdiff(ms["pr"][pre], mr["pr"][pre]),
            n_alarm_differences=int((res["std"]["_alarm"][pre] != res["r4"]["_alarm"][pre]).sum()),
            n_windows=int(pre.sum()))
        # causal one-step Tier-1 delay (secondary): frozen thresholds, same classifiers
        cs = {}
        for tag, z, thr, pr, ds, w in (("std", gs["z"], gs["thr"], ms["pr"], S["ds"], gs["w"]),
                                       ("r4", gr["z"], gr["thr"], mr["pr"], Rr["ds"], gr["w"])):
            zt = P.tier1_window_scores(np.r_[np.nan, z[:-1]], steps)
            a, st, g = R3.cascade(zt, thr, pr, casc)
            fm = CA.evaluate_segment(ds, steps, a, st, g, camps, w=w)
            wm = window_metrics(ds, steps, a, g, camps, w, m4)
            cs[tag] = dict(f1=fm["f1"], fpr=fm["fpr"], fpr_outside_spans=fm["fpr_outside_spans"],
                           r4_fpr=wm["fpr"], r4_fpr_outside_spans=wm["fpr_outside_spans"], r4_frac_tier2=wm["frac_tier2"])
        out["causal_shift"][name] = cs
        # counterfactual: revert one feature block (or one polling feature) to the standard value
        if name in ("original", "refined_t2", "refined_all", "refined_all_single", "refined_t2_single"):
            bl = blocks(gr["F"], rank, poll)
            cf = {}
            Xr, Xs = mr["X"]["test"], ms["X"]["test"]
            items = list(bl.items())
            if poll:
                p0 = bl["polling"][0]
                items += [(f"poll:{n}", (p0 + i, p0 + i + 1)) for i, n in enumerate(POLL_NAMES)]
            for bn, (c0, c1) in items:
                Xc = Xr.copy()
                Xc[:, c0:c1] = Xs[:, c0:c1]
                a, st, g = R3.cascade(zr, gr["thr"], proba(mr["clf"], Xc), casc)
                wm = window_metrics(Rr["ds"], steps, a, g, camps, gr["w"], m4)
                cf[bn] = dict(r4_fpr=wm["fpr"], r4_fpr_outside_spans=wm["fpr_outside_spans"], r4_frac_tier2=wm["frac_tier2"])
            res["revert_block_to_standard"] = cf
        for tag in ("std", "r4"):
            res[tag].pop("_alarm")
        out["rows"][name] = res
        r4w, s4w = res["r4"]["r4_window"], res["std"]["r4_window"]
        C.log(f"  seed {seed} {name:20s} R4-window FPR(b) {s4w['fpr_outside_spans']:.4f} -> {r4w['fpr_outside_spans']:.4f}  "
              f"FPR(a) {s4w['fpr']:.4f} -> {r4w['fpr']:.4f}  load {s4w['frac_tier2']:.2f} -> {r4w['frac_tier2']:.2f}  "
              f"F1 {res['std']['full']['f1']:.3f} -> {res['r4']['full']['f1']:.3f}  (check {out['check'][name]['std_vs_r3_t2_final']:.1e}/"
              f"{out['check'][name]['r4_vs_r4_run']:.1e}; pre-t4 alarm diffs {out['pre_t4_outputs'][name]['n_alarm_differences']})")
    # polling-conformance features in the R4 window (normal windows outside spans) vs the normal-train distribution
    for gvar in ("meta", "t1ref"):
        gs, gr = S["g"][gvar], Rr["g"][gvar]
        steps = gs["sets"]["test"]
        y = S["ds"]["lab_step"][steps]
        m = (steps >= K4) & (y == 0) & ~CA.span_mask(S["ds"], steps, camps)
        tr = gs["F"]["feats"]["train"]["poll"]
        q995 = np.percentile(tr, 99.5, axis=0)
        ps, pr_ = gs["F"]["feats"]["test"]["poll"][m], gr["F"]["feats"]["test"]["poll"][m]
        out["polling"][gvar] = {n: dict(train_median=float(np.median(tr[:, i])), train_q995=float(q995[i]),
                                        std_mean=float(ps[:, i].mean()), r4_mean=float(pr_[:, i].mean()),
                                        std_frac_above_train_q995=float((ps[:, i] > q995[i]).mean()),
                                        r4_frac_above_train_q995=float((pr_[:, i] > q995[i]).mean()))
                                for i, n in enumerate(POLL_NAMES)}
        out["polling"][gvar]["n_windows"] = int(m.sum())
    return out


# ------------------------------------------------------------------------------------------------ aggregate
KEYS_FULL = ["f1", "precision", "recall", "fpr", "fpr_outside_spans", "fpr_clean_support", "fpr_maintenance",
             "fpr_post_r3_outside_spans", "recall_stage1", "recall_stage2", "recall_stage3", "recall_stage4", "frac_tier2",
             "campaign_detection_rate"]
KEYS_WIN = ["fpr", "fpr_outside_spans", "fpr_clean_support", "fpr_maintenance", "frac_tier2", "recall_stage1",
            "recall_stage2", "recall_stage3", "recall_stage4", "f1"]


def ms(vals):
    return dict(zip(("mean", "std"), C.mean_std(vals)))


def aggregate():
    per = {s: C.load_json(R4_DIR / f"r4_t2_s{s}.json") for s in FINAL_SEEDS if (R4_DIR / f"r4_t2_s{s}.json").exists()}
    seeds = list(per)
    names = list(per[seeds[0]]["rows"])
    summ, paired, between, camp, attrib, causal, revert = {}, {}, {}, {}, {}, {}, {}
    for n in names:
        R = {s: per[s]["rows"][n] for s in seeds}
        summ[n] = {}
        for tag in ("std", "r4"):
            summ[n][tag] = dict(full={k: ms([R[s][tag]["full"].get(k, np.nan) for s in seeds]) for k in KEYS_FULL},
                                r4_window={k: ms([R[s][tag]["r4_window"][k] for s in seeds]) for k in KEYS_WIN},
                                pre_t4={k: ms([R[s][tag]["pre_t4"][k] for s in seeds]) for k in KEYS_WIN})
        for tag in ("only_t1_sees_r4", "only_t2_sees_r4"):
            summ[n][tag] = dict(r4_window={k: ms([R[s][tag]["r4_window"][k] for s in seeds])
                                           for k in ("fpr", "fpr_outside_spans", "frac_tier2")})
        paired[n] = dict(
            full={k: R3.bootstrap_diff([R[s]["std"]["full"].get(k, np.nan) for s in seeds],
                                       [R[s]["r4"]["full"].get(k, np.nan) for s in seeds]) for k in KEYS_FULL},
            r4_window={k: R3.bootstrap_diff([R[s]["std"]["r4_window"][k] for s in seeds],
                                            [R[s]["r4"]["r4_window"][k] for s in seeds]) for k in KEYS_WIN})
        dr, dd = [], []
        for s in seeds:
            a = {r["cid"]: r for r in R[s]["std"]["campaigns_after_t4"]}
            for r in R[s]["r4"]["campaigns_after_t4"]:
                dr.append((float(a[r["cid"]]["detected"]), float(r["detected"])))
                if a[r["cid"]]["detected"] and r["detected"]:
                    dd.append((a[r["cid"]]["delay_min"], r["delay_min"]))
        camp[n] = dict(n_campaigns=len(dr), detected_std=float(np.mean([x[0] for x in dr])) if dr else float("nan"),
                       detected_r4=float(np.mean([x[1] for x in dr])) if dr else float("nan"),
                       detected_diff=R3.bootstrap_diff(*zip(*dr)) if dr else None,
                       delay_min_diff=R3.bootstrap_diff(*zip(*dd)) if dd else None)
        causal[n] = {tag: {k: ms([per[s]["causal_shift"][n][tag][k] for s in seeds])
                           for k in per[seeds[0]]["causal_shift"][n][tag]} for tag in ("std", "r4")}
        causal[n]["paired_r4_fpr_outside_spans"] = R3.bootstrap_diff(
            [per[s]["causal_shift"][n]["std"]["r4_fpr_outside_spans"] for s in seeds],
            [per[s]["causal_shift"][n]["r4"]["r4_fpr_outside_spans"] for s in seeds])
        if "revert_block_to_standard" in R[seeds[0]]:
            revert[n] = {b: {k: ms([R[s]["revert_block_to_standard"][b][k] for s in seeds])
                             for k in ("r4_fpr", "r4_fpr_outside_spans", "r4_frac_tier2")}
                         for b in R[seeds[0]]["revert_block_to_standard"]}
    for ref, new in (("original", "refined_t2"), ("original", "refined_all"), ("refined_t2", "refined_all"),
                     ("refined_t2_single", "refined_t2"), ("refined_all_single", "refined_all"), ("original_single", "original")):
        if ref in names and new in names:
            between[f"{new}_vs_{ref}_under_r4"] = {
                **{f"r4_window_{k}": R3.bootstrap_diff([per[s]["rows"][ref]["r4"]["r4_window"][k] for s in seeds],
                                                       [per[s]["rows"][new]["r4"]["r4_window"][k] for s in seeds])
                   for k in ("fpr", "fpr_outside_spans", "frac_tier2")},
                **{f"full_{k}": R3.bootstrap_diff([per[s]["rows"][ref]["r4"]["full"][k] for s in seeds],
                                                  [per[s]["rows"][new]["r4"]["full"][k] for s in seeds])
                   for k in ("f1", "fpr", "fpr_outside_spans")}}
    polling = {g: {f: {k: ms([per[s]["polling"][g][f][k] for s in seeds]) for k in per[seeds[0]]["polling"][g][f]}
                   for f in POLL_NAMES} for g in ("meta", "t1ref")}
    checks = dict(
        max_check_std_vs_r3_t2_final=max(per[s]["check"][n]["std_vs_r3_t2_final"] for s in seeds for n in names),
        max_check_r4_vs_r4_run=max(per[s]["check"][n]["r4_vs_r4_run"] for s in seeds for n in names),
        inputs={s: per[s]["inputs"] for s in seeds},
        max_input_abs_diff_train_val_atk=max(per[s]["inputs"][g][f"{k}_max_abs_diff"] for s in seeds
                                             for g in ("meta", "t1ref") for k in ("train", "val", "atk")),
        max_input_abs_diff_test_before_k4=max(per[s]["inputs"][g]["test_before_k4_max_abs_diff"] for s in seeds
                                              for g in ("meta", "t1ref")),
        max_tier1_diff_before_k4=max(per[s]["inputs"][g]["tier1_z_maxdiff_before_k4"] for s in seeds for g in ("meta", "t1ref")),
        max_threshold_diff=max(per[s]["inputs"][g]["thresholds_maxdiff"] for s in seeds for g in ("meta", "t1ref")),
        pre_t4_outputs={s: per[s]["pre_t4_outputs"] for s in seeds},
        max_pre_t4_proba_diff=max(per[s]["pre_t4_outputs"][n]["proba_max_abs_diff"] for s in seeds for n in names),
        total_pre_t4_alarm_differences=sum(per[s]["pre_t4_outputs"][n]["n_alarm_differences"] for s in seeds for n in names))
    guard = {}
    for s in seeds:
        p = R4_DIR / f"r3_t2_guard_s{s}.json"
        if p.exists():
            gj = C.load_json(p)
            guard[s] = dict(n_refits=gj["n_refits"], per_graph_variant=gj["n_refits_per_graph_variant"],
                            original_pipeline_refit=gj["original_pipeline_refit"])
    C.save_json(dict(seeds=seeds, k4=K4, t4_h=T4_S / 3600, summary=summ, paired_r4_minus_std=paired,
                     between_variants_under_r4=between, campaigns_after_t4=camp, polling_features_r4_window=polling,
                     revert_block_to_standard=revert, causal_shift=causal, checks=checks, guard=guard,
                     per_seed_campaigns_after_t4={s: per[s]["campaigns_after_t4"] for s in seeds}, env=C.env_info(),
                     note="Sealed benign stress test R4 (coordinator): frozen T2 pipelines, no retraining; paired "
                          "bootstrap over seeds (R4 minus standard). R4 window = test windows with step >= t4/STEP - 1."),
                C.RESULTS / "r4_t2.json")
    C.log("R4 T2 aggregation done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate()
        return
    assert a.seed in FINAL_SEEDS
    out = run_seed(a.seed, selftest=a.selftest)
    C.save_json(out, (C.CACHE / f"r4_t2_selftest_s{a.seed}.json") if a.selftest else (R4_DIR / f"r4_t2_s{a.seed}.json"))


if __name__ == "__main__":
    main()
