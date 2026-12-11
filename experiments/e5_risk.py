"""E5 - Online risk tensor demo (C3): two-tier stage detections -> threat probabilities p_m(t) -> O2-style
risk with corrected protection factor (1-P) vs original R*T*V*P.  Uses E3 caches (features, Tier-1 gate).
Output: results/e5_risk.json, figure e5_risk_timeline_*.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import d2common as C
C.setup_threads(2)

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier

import pipeline as P
import risk as RK
import testbed as tb

SEEDS = [0, 1, 2]


def calibrated_proba(F, ds, seed):
    Xtr, ytr = P.train_sets(F, ds, "full")
    base = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                          class_weight="balanced", random_state=seed, early_stopping=False)
    cal = CalibratedClassifierCV(base, method="sigmoid", cv=3).fit(Xtr, ytr)
    return cal.predict_proba(P.assemble(F, "test", "full")), cal.classes_


def run_seed(seed):
    ds = tb.get_dataset(seed)
    F = P.build_variant(seed, "meta", ds)
    pr = np.load(C.CACHE / f"e3_s{seed}_preds.npz")
    steps = pr["steps"]
    proba, classes = calibrated_proba(F, ds, seed)
    p = RK.threat_probabilities(proba, pr["gate"], classes, **{k: RK.DEFAULTS[k] for k in ("p0", "tau_s", "dt_s")})
    rs = RK.risk_series(p, RK.DEFAULTS["delta"])
    pe = RK.protection_effect(p, RK.DEFAULTS["delta"])
    t = (steps + 1) * tb.STEP
    rows = []
    for c in [c for c in ds["meta"]["campaigns"] if c["split"] == "test"]:
        st = {s: (a, b) for s, a, b in c["stages"]}
        a0 = min(x[1] for x in c["stages"])
        pre = (t >= a0 - 1800) & (t < a0)
        row = dict(cid=c["cid"], stages=sorted(st), d_kind=c["d_kind"] if 4 in st else None,
                   rs_corr_pre=float(rs["rs_corr"][pre].mean()), rs_orig_pre=float(rs["rs_orig"][pre].mean()))
        if 4 in st:
            da, db = st[4]
            before = (t >= da - 600) & (t < da)
            during = (t >= da) & (t < db)
            row.update(rs_corr_before_D=float(rs["rs_corr"][before].mean()),
                       rs_corr_during_D=float(rs["rs_corr"][during].mean()),
                       rs_orig_before_D=float(rs["rs_orig"][before].mean()),
                       rs_orig_during_D=float(rs["rs_orig"][during].mean()),
                       P_dos_before_D=float(rs["P"][before, 4].mean()), P_dos_during_D=float(rs["P"][during, 4].mean()),
                       p_dos_during_D=float(p[during, 4].mean()),
                       corr_protection_part_D=float(pe["corr_protection_part"][during].mean()),
                       orig_protection_part_D=float(pe["orig_protection_part"][during].mean()))
            row["d_rs_corr"] = row["rs_corr_during_D"] - row["rs_corr_before_D"]
            row["d_rs_orig"] = row["rs_orig_during_D"] - row["rs_orig_before_D"]
        rows.append(row)
    np.savez_compressed(C.CACHE / f"e5_s{seed}.npz", t=t, p=p, rs_corr=rs["rs_corr"], rs_orig=rs["rs_orig"],
                        P=rs["P"], theta=rs["theta"], y=pr["y"])
    return rows


def figure(seed=0):
    import matplotlib.pyplot as plt
    import plotting as PL
    ds = tb.get_dataset(seed)
    z = np.load(C.CACHE / f"e5_s{seed}.npz")
    t, p = z["t"], z["p"]
    camps = [c for c in ds["meta"]["campaigns"] if c["split"] == "test" and any(s[0] == 4 for s in c["stages"])][:2]
    tnames = ["ua", "ve", "uc", "mw", "dos"]
    cols = ["#1f77b4", "#ff7f0e", "#d62728", "#9467bd", "#8c564b"]

    def mk(lang):
        fig, axs = plt.subplots(3, len(camps), figsize=(7.4, 6.0), sharex="col", squeeze=False)
        for j, c in enumerate(camps):
            a = min(s[1] for s in c["stages"]) - 1800
            b = max(s[2] for s in c["stages"]) + 2400
            m = (t >= a) & (t < b)
            tm = (t[m] - a) / 60.0
            lab = z["y"][m]
            for k in range(5):
                axs[0, j].plot(tm, p[m, k], color=cols[k], lw=1.0, label=PL.L(lang, tnames[k]))
            axs[1, j].plot(tm, z["P"][m, 4], color="#8c564b", lw=1.0, label="P_DoS")
            axs[1, j].plot(tm, z["P"][m, 2], color="#d62728", lw=1.0, ls="--", label="P_UC")
            axs[2, j].plot(tm, z["rs_corr"][m], color="#1f77b4", lw=1.2, label=PL.L(lang, "risk_corr"))
            axs[2, j].plot(tm, z["rs_orig"][m], color="#7f7f7f", lw=1.2, ls="--", label=PL.L(lang, "risk_orig"))
            for i in range(3):
                PL.shade_stages(axs[i, j], tm, lab, alpha=0.2, lang=lang, legend=(i == 2 and j == 0))
            axs[2, j].set_xlabel(PL.L(lang, "time_min"))
        axs[0, 0].set_ylabel(PL.L(lang, "threat_p"))
        axs[1, 0].set_ylabel(PL.L(lang, "protection"))
        axs[2, 0].set_ylabel(PL.L(lang, "risk"))
        h0, l0 = axs[0, 0].get_legend_handles_labels()
        fig.legend(h0, l0, fontsize=7, ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0))
        axs[1, -1].legend(fontsize=7, frameon=False)
        h2, l2 = axs[2, 0].get_legend_handles_labels()
        fig.legend(h2, l2, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3)
        fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.17, wspace=0.22, hspace=0.18)
        return fig

    PL.save_both(mk, "e5_risk_timeline")
    return [c["cid"] for c in camps]


def main():
    per_seed = {s: run_seed(s) for s in SEEDS}
    withD = [r for s in per_seed for r in per_seed[s] if "d_rs_corr" in r]
    agg = dict(n_D_stages=len(withD),
               frac_corr_increases=float(np.mean([r["d_rs_corr"] > 0 for r in withD])) if withD else None,
               frac_orig_increases=float(np.mean([r["d_rs_orig"] > 0 for r in withD])) if withD else None,
               frac_orig_decreases=float(np.mean([r["d_rs_orig"] < 0 for r in withD])) if withD else None,
               mean_d_rs_corr=float(np.mean([r["d_rs_corr"] for r in withD])) if withD else None,
               mean_d_rs_orig=float(np.mean([r["d_rs_orig"] for r in withD])) if withD else None,
               mean_corr_protection_part_D=float(np.mean([r["corr_protection_part_D"] for r in withD])) if withD else None,
               mean_orig_protection_part_D=float(np.mean([r["orig_protection_part_D"] for r in withD])) if withD else None,
               frac_orig_protection_part_negative=float(np.mean([r["orig_protection_part_D"] < 0 for r in withD])) if withD else None)
    cids = figure(0)
    C.save_json(dict(per_seed=per_seed, aggregate_D=agg, figure_campaigns_seed0=cids,
                     coefficients=dict(R=RK.R_IMPORTANCE, crit=RK.CRIT, scope=RK.SCOPE, V=RK.VULN, P0=RK.P0,
                                       stage_map=RK.STAGE_MAP, **RK.DEFAULTS),
                     note="SYNTHETIC; coefficients illustrative; windows at 1-min stride; HGB posteriors calibrated by "
                          "Platt scaling (CalibratedClassifierCV, cv=3) on the training windows."),
                C.RESULTS / "e5_risk.json")
    C.log(f"E5 done: {agg}")


if __name__ == "__main__":
    main()
