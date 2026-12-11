"""POST HOC sensitivity analysis (DEVIATIONS T2-alignment): causal one-step delay of the Tier-1 streams.

Finding of track T1 (DEVIATIONS T1-19): Tier-1 score index k is the error of predicting X[k+1], so it is complete only
at the end of step k+1, but the frozen pipeline uses it at the end of step k (10-s lookahead).  This script re-runs the
frozen cascades of the FINAL seeds 3-7 with every Tier-1 score delayed causally by one step (z'[k] = z[k-1], z'[0]
padded with NaN = never gates), from the cached frozen features and the same deterministic HGB fits, and reports the
deltas against the frozen final numbers.  Gate thresholds: the frozen ones (validation quantiles of the unshifted
stream), as in T1's alignment check.  The Tier-1 window ŵ is NOT shifted: for refined_all (all_fix2) it is constant
(w = 2), so that row is fully causal; for the rows built on the original O4-meta window only the gate score is shifted
(their Tier-2 graphs are unchanged).  Single-tier rows do not use the Tier-1 score and are unchanged.
Run (after r3_t2_final.py and r3_t2_coupling.py --final for seeds 3-7):  python experiments/r3_t2_alignment.py
Output: results/r3_t2_alignment.json
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C
C.setup_threads(2)

import numpy as np

import campaign as CA
import evalmetrics as M
import pipeline as P
import r3_t2_coupling as RC          # installs the technical-failure guard (no CP refit is expected: features cached)
import r3_t2_final as R3
import testbed as tb

KEYS = ["f1", "precision", "recall", "fpr", "fpr_outside_spans", "fpr_clean_support", "fpr_maintenance",
        "fpr_post_r3_outside_spans", "recall_stage1", "recall_stage2", "recall_stage3", "recall_stage4", "frac_tier2",
        "campaign_detection_rate", "mean_delay_min"]


def shift1(z):
    z = np.asarray(z, float)
    return np.concatenate([[np.nan], z[:-1]])


def evaluate(ds, sets, a, st, g, camps, w):
    r = CA.evaluate_segment(ds, sets["test"], a, st, g, camps, w=w)
    r.update(RC.extra_fpr(ds, sets["test"], a, camps))
    rows = M.campaign_metrics(camps, (sets["test"] + 1) * tb.STEP, a)["rows"]
    d = [x["delay_min"] for x in rows if x["detected"]]
    r["mean_delay_min"] = float(np.mean(d)) if d else float("nan")
    r["campaign_rows"] = rows
    return r


def run_seed(seed):
    fz = R3.frozen()
    rf = fz["refined"]
    ds = tb.get_dataset(seed)
    tokpack = P.tokenize(ds)
    camps = [c for c in ds["meta"]["campaigns"] if c["split"] == "test"]
    prim = C.load_json(C.RESULTS / f"r3_t2_s{seed}.json")["variants"]
    out = dict(seed=seed, frozen={}, shifted={}, check={})
    t1o = R3.tier1_original(seed)
    t1d, w_o = RC.window_of(seed, "meta", t1o["w"])
    Fo = P.extend_variant(seed, "meta", ds, tokpack, t1=t1d)
    r0 = int(Fo["rank_selection"]["r_star"])
    t1r = R3.tier1_refined(seed, fz["refined_all_coupling"]["final_command"].split("--t1ref ")[1])
    t1d_r, w_r = RC.window_of(seed, "t1ref", t1r["w"])
    Fr = P.extend_variant(seed, "t1ref", ds, tokpack, t1=t1d_r)
    rows = {"original": (Fo, w_o, t1o["z"], r0, False, fz["original"]["cascade"]),
            "refined_t2": (Fo, w_o, t1o["z"], rf["rank"], rf["poll"], rf["cascade"]),
            "abl_cascade_only": (Fo, w_o, t1o["z"], r0, False, rf["cascade"]),
            "abl_features_only": (Fo, w_o, t1o["z"], rf["rank"], rf["poll"], fz["original"]["cascade"]),
            "abl_original_rank": (Fo, w_o, t1o["z"], r0, rf["poll"], rf["cascade"]),
            "refined_all": (Fr, w_r, t1r["z"], rf["rank"], rf["poll"], rf["cascade"])}
    probs, sets_of = {}, {}
    for name, (F, w, z, rank, poll, casc) in rows.items():
        key = (id(F), rank, poll)
        if key not in probs:
            X, sets = R3.features(F, ds, w, rf.get("poll_version", 2), rank, poll)
            sets_of[id(F)] = sets
            probs[key] = R3.fit_predict(X, sets, ds, seed)
        sets = sets_of[id(F)]
        thr = R3.thresholds(z, sets)                                   # frozen thresholds (unshifted stream)
        for tag, zz in (("frozen", z), ("shifted", shift1(z))):
            zt = P.tier1_window_scores(zz, sets["test"])
            a, st, g = R3.cascade(zt, thr, probs[key], casc)
            out[tag][name] = evaluate(ds, sets, a, st, g, camps, w)
        out["check"][name] = abs(out["frozen"][name]["f1"] - prim[name]["f1"]) + abs(out["frozen"][name]["fpr"] - prim[name]["fpr"])
        f, s_ = out["frozen"][name], out["shifted"][name]
        C.log(f"  seed {seed} {name:18s} F1 {f['f1']:.3f} -> {s_['f1']:.3f}  FPR {f['fpr']:.4f} -> {s_['fpr']:.4f}  "
              f"FPRout {f['fpr_outside_spans']:.4f} -> {s_['fpr_outside_spans']:.4f}  load {f['frac_tier2']:.3f} -> "
              f"{s_['frac_tier2']:.3f}  delay {f['mean_delay_min']:.2f} -> {s_['mean_delay_min']:.2f}  (check {out['check'][name]:.1e})")
    return out


def main():
    per = {s: run_seed(s) for s in R3.FINAL_SEEDS if (C.RESULTS / f"r3_t2_s{s}.json").exists()}
    names = list(next(iter(per.values()))["frozen"])
    delta, summ = {}, {}
    for n in names:
        delta[n] = {k: R3.bootstrap_diff([per[s]["frozen"][n].get(k, np.nan) for s in per],
                                         [per[s]["shifted"][n].get(k, np.nan) for s in per]) for k in KEYS}
        summ[n] = {tag: {k: dict(zip(("mean", "std"), C.mean_std([per[s][tag][n][k] for s in per
                                                                  if np.isfinite(per[s][tag][n].get(k, np.nan))])))
                         for k in KEYS} for tag in ("frozen", "shifted")}
        # campaign-level delay, paired over campaigns detected under both alignments
        dd = []
        for s in per:
            fa = {r["cid"]: r for r in per[s]["frozen"][n]["campaign_rows"]}
            for r in per[s]["shifted"][n]["campaign_rows"]:
                if fa[r["cid"]]["detected"] and r["detected"]:
                    dd.append((fa[r["cid"]]["delay_min"], r["delay_min"]))
        delta[n]["campaign_delay_min_paired"] = R3.bootstrap_diff(*zip(*dd)) if dd else None
    res = dict(seeds=list(per), summary=summ, delta_shifted_minus_frozen=delta,
               max_abs_check_vs_r3_t2_final=max(v for s in per for v in per[s]["check"].values()),
               per_seed={s: dict(check=per[s]["check"]) for s in per}, env=C.env_info(),
               note="POST HOC sensitivity analysis (not pre-registered): Tier-1 scores delayed by one step "
                    "(z'[k] = z[k-1]); frozen thresholds and models; window w not shifted (constant for refined_all).")
    C.save_json(res, C.RESULTS / "r3_t2_alignment.json")
    C.log(f"alignment analysis done (check vs frozen final {res['max_abs_check_vs_r3_t2_final']:.1e})")


if __name__ == "__main__":
    main()
