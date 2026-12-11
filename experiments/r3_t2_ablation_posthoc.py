"""POST HOC feature ablation of the frozen refined_all (requested after the independent review; used for no selection).

On the final seeds 3-7, with the frozen refined_all configuration (refined Tier 1 all_fix2, Tier-2 window w = 2, CP rank
4, polling conformance v2, KC-b cascade with the frozen tau / q_hi / q_lo / theta_low and the frozen validation-quantile
gate thresholds), two feature blocks are removed in turn:
  * refined_all_no_topo: no persistent-homology / landscape features (rate + CP rank 4 + polling v2);
  * refined_all_no_poll: no polling-conformance features (rate + CP rank 4 + topology / landscapes).
When the feature set changes, the frozen procedure retrains only the Tier-2 HGB classifier (normal-train + attack-train
day, r3_t2_final.fit_predict); the CP calibration, the rank, the Tier-1 scores, the gate thresholds and the cascade
parameters (selected on development seeds 0-2 by the frozen R2 rule) are kept exactly as frozen.  Secondary: the same two
ablations of refined_t2 (original O4-meta Tier-1 window).  The features are the cached ones of the frozen final run;
the unablated rows are recomputed and checked against results/r3_t2_s<seed>.json.
Run:  python experiments/r3_t2_ablation_posthoc.py        Output: results/r3_t2_ablation_posthoc.json
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C
C.setup_threads(2)

import numpy as np

import campaign as CA
import pipeline as P
import r3_t2_coupling as RC          # extra_fpr (post-R3 FPR); installs the CP guard (no CP is fitted here)
import r3_t2_final as R3
import testbed as tb
import tier2 as T2

KEYS = ["f1", "precision", "recall", "fpr", "fpr_outside_spans", "fpr_clean_support", "fpr_maintenance",
        "fpr_post_r3_outside_spans", "recall_stage1", "recall_stage2", "recall_stage3", "recall_stage4", "frac_tier2",
        "campaign_detection_rate", "recall_campaigns_without_A"]
SETS = ("train", "val", "atk", "test")


def run_seed(seed):
    fz = R3.frozen()
    rf = fz["refined"]
    ds = tb.get_dataset(seed)
    camps = [c for c in ds["meta"]["campaigns"] if c["split"] == "test"]
    prim = C.load_json(C.RESULTS / f"r3_t2_s{seed}.json")["variants"]
    o, r = np.load(C.CACHE / f"t1_s{seed}.npz"), np.load(C.CACHE / f"t1r_s{seed}.npz")
    pc = T2.PollingConformance(ds["tx"], robust=True)
    out = dict(seed=seed, rows={}, check={})
    for base, gvar, t1key, z, w0 in (("refined_all", "t1ref", "ref", r["z_ref"], r["w_ref"]),
                                     ("refined_t2", "meta", "meta", o["z_meta"], o["w_meta"])):
        with open(C.CACHE / f"t2x_s{seed}_{gvar}.pkl", "rb") as fh:
            F = pickle.load(fh)
        w = P.t1_window(seed, t1key, {f"w_{t1key}": w0})
        sets = {k: np.asarray(F["feats"][k]["steps"]) for k in SETS}
        for k, st in sets.items():                       # polling v2, as in r3_t2_final.features
            F["feats"][k]["poll"] = pc.features((st + 1) * tb.STEP, 3 * 0.5 * np.maximum(w[st], 1.0) * tb.STEP)
        zt = P.tier1_window_scores(np.asarray(z, float), sets["test"])
        thr = R3.thresholds(np.asarray(z, float), sets)
        for tag, kw in (("", dict(topo=True, poll=rf["poll"])), ("_no_topo", dict(topo=False, poll=rf["poll"])),
                        ("_no_poll", dict(topo=True, poll=False))):
            X = {k: P.assemble_x(F, k, rank=rf["rank"], **kw) for k in SETS}
            pr = R3.fit_predict(X, sets, ds, seed)
            a, st, g = R3.cascade(zt, thr, pr, rf["cascade"])
            res = CA.evaluate_segment(ds, sets["test"], a, st, g, camps, w=w)
            res.update(RC.extra_fpr(ds, sets["test"], a, camps))
            res["n_features"] = int(X["test"].shape[1])
            out["rows"][base + tag] = {k: v for k, v in res.items() if not isinstance(v, (list, dict))}
            C.log(f"  seed {seed} {base + tag:22s} F1={res['f1']:.3f} FPR={res['fpr']:.4f} FPRout={res['fpr_outside_spans']:.4f} "
                  f"FPRclean={res['fpr_clean_support']:.4f} recB={res['recall_stage2']:.3f} T2={res['frac_tier2']:.2f} "
                  f"({res['n_features']} features)")
        out["check"][base] = abs(out["rows"][base]["f1"] - prim[base]["f1"]) + abs(out["rows"][base]["fpr"] - prim[base]["fpr"])
    return out


def main():
    per = {s: run_seed(s) for s in R3.FINAL_SEEDS}
    seeds = list(per)
    summ, paired = {}, {}
    for n in per[seeds[0]]["rows"]:
        summ[n] = {k: dict(zip(("mean", "std"), C.mean_std([per[s]["rows"][n].get(k, np.nan) for s in seeds]))) for k in KEYS}
        summ[n]["n_features"] = per[seeds[0]]["rows"][n]["n_features"]
    for base in ("refined_all", "refined_t2"):
        for tag in ("_no_topo", "_no_poll"):
            d = {}
            for k in KEYS:
                a = [per[s]["rows"][base][k] for s in seeds]
                b = [per[s]["rows"][base + tag][k] for s in seeds]
                bd = R3.bootstrap_diff(a, b)
                diff = np.asarray(b, float) - np.asarray(a, float)
                bd.update(n_seeds_ablation_higher=int(np.sum(diff > 0)), n_seeds_ablation_lower=int(np.sum(diff < 0)),
                          n_seeds_equal=int(np.sum(diff == 0)), n_seeds_finite=int(np.isfinite(diff).sum()))
                d[k] = bd
            paired[f"{base + tag}_vs_{base}"] = d
    C.save_json(dict(seeds=seeds, summary=summ, paired_ablation_minus_full=paired,
                     per_seed={s: per[s]["rows"] for s in seeds},
                     check_vs_r3_t2_final={s: per[s]["check"] for s in seeds},
                     max_check=max(v for s in seeds for v in per[s]["check"].values()), env=C.env_info(),
                     note="POST HOC ablation (after the independent review); frozen refined configurations; only the "
                          "Tier-2 HGB is retrained on the reduced feature set; used for no selection."),
                C.RESULTS / "r3_t2_ablation_posthoc.json")
    C.log("post hoc ablation done")


if __name__ == "__main__":
    main()
