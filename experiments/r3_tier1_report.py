"""R3 / T1 final report helper (analysis only, no training): adds the FPR during R2 maintenance (same definition as
src/campaign.maintenance_mask, used by T2) to results/r3_t1.json from the saved final score streams, and prints the
markdown tables of results/ROUNDS_T1.md section 4.  Saved streams: original E2 variants (results/cache/t1_s<s>.npz),
primary fixed w = 2 (t1r_s<s>.npz) and refined O4 a+c (t1r_o4_s<s>.npz); fixed 10 has no saved stream, so its
maintenance FPR is not available.
Run (after r3_tier1_final.py --aggregate):  python experiments/r3_tier1_report.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C

import numpy as np

import campaign as CA
import testbed as tb

SEEDS = [3, 4, 5, 6, 7]
ORDER = ["meta", "nometa", "heuristic", "fixed2", "fixed10", "fixed25", "fixed100", "fixed200", "ac"]
NAME = {"meta": "O4 meta (original, E2)", "nometa": "O4 no-meta (E2)", "heuristic": "CUSUM heuristic",
        "fixed2": "**fixed w = 2 (primary)**", "fixed10": "fixed 10", "fixed25": "fixed 25", "fixed100": "fixed 100",
        "fixed200": "fixed 200", "ac": "**refined O4: a + c**"}
# Written after the final numbers were seen; details and CIs in results/ROUNDS_T1.md, section 4.
CONCLUSIONS = [
    "Original O4 meta is worse than every low-window alternative on the final seeds: AUPRC -0.053 to -0.059 "
    "against a + c, the heuristic and fixed w = 2 (CIs exclude 0), and 2-4 times the FPR.",
    "Refined O4 (a + c) closes that gap, but it does so by converging to an almost constant window "
    "(mean 10.4, within-seed sd 0.7 < 5): it does not adapt, and it is indistinguishable from fixed w = 10 "
    "and from the heuristic on every metric.",
    "Primary fixed w = 2 has the lowest FPR (0.013) and the highest F1, but its AUPRC advantage over a + c and the "
    "heuristic is not significant (+0.006, CI includes 0; it was +0.050 on validation), and its AUROC is "
    "lower (-0.020 against a + c, CI excludes 0).",
    "No variant differs in campaign detection (40/40 test campaigns detected) or in mean campaign delay (~9.4 min).",
    "R2 maintenance raises the FPR of fixed w = 2, a + c and the heuristic 3-5 fold (fixed w = 2: 0.067 inside "
    "maintenance against 0.013 overall); the differences between these three inside maintenance are not "
    "significant.",
    "HAI test2 (final): the refined O4 (H4) is below the original E8 GRU + O4 meta on every seed (AUPRC -0.011, "
    "event F1 -0.016, +3.2 false segments/h); H3 is the worst variant; no variant reaches useful event-level "
    "performance (segment precision <= 0.17).",
]


def boot(a, b, n=10000, seed=0):
    d = np.asarray(b, float) - np.asarray(a, float)
    d = d[np.isfinite(d)]
    bs = np.random.default_rng(seed).choice(d, (n, len(d)), replace=True).mean(1)
    return dict(mean=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=len(d))


def maintenance_fpr():
    out = {}
    for s in SEEDS:
        ds = tb.get_dataset(s)
        sb = tb.split_bounds(ds["meta"])
        lo, hi = sb["test"]
        steps = np.arange(lo, hi)
        y = ds["lab_step"][steps]
        norm = y == 0
        mm = CA.maintenance_mask(ds, steps)
        per = C.load_json(C.RESULTS / f"r3_t1_s{s}.json")["variants"]
        o = np.load(C.CACHE / f"t1_s{s}.npz")
        streams = {v: o[f"z_{v}"] for v in ("meta", "nometa", "heuristic", "fixed25", "fixed100", "fixed200")}
        streams["fixed2"] = np.load(C.CACHE / f"t1r_s{s}.npz")["z_ref"]
        streams["ac"] = np.load(C.CACHE / f"t1r_o4_s{s}.npz")["z_ref"]
        out[s] = {}
        for v, z in streams.items():
            thr = per[v]["thr99"]
            al = np.nan_to_num(z[lo:hi], nan=-1e9) > thr
            out[s][v] = dict(fpr_maintenance=float(al[norm & mm].mean()) if (norm & mm).any() else float("nan"),
                             fpr_outside_maintenance=float(al[norm & ~mm].mean()),
                             n_normal_maintenance=int((norm & mm).sum()))
    return out


def main():
    r = C.load_json(C.RESULTS / "r3_t1.json")
    mf = maintenance_fpr()
    summ = {}
    for v in ORDER:
        vals = [mf[s][v]["fpr_maintenance"] for s in SEEDS if v in mf[s]]
        if len(vals) == len(SEEDS):
            m, sd = C.mean_std(vals)
            summ[v] = dict(mean=m, std=sd, per_seed=vals)
    pairs = [("meta", "ac"), ("heuristic", "ac"), ("fixed2", "ac"), ("meta", "fixed2"), ("heuristic", "fixed2"),
             ("meta", "heuristic")]
    paired = {f"{b}_vs_{a}": boot([mf[s][a]["fpr_maintenance"] for s in SEEDS], [mf[s][b]["fpr_maintenance"] for s in SEEDS])
              for a, b in pairs}
    r["r2_maintenance"] = dict(per_seed=mf, summary=summ, paired=paired,
                               note="FPR on normal test-period steps inside R2 maintenance windows (definition of "
                                    "src/campaign.maintenance_mask); computed from the saved final score streams.")
    S0 = r["summary"]
    r["paired_extra"] = dict(
        ac_vs_fixed10={k: boot(S0["fixed10"][k]["per_seed"], S0["ac"][k]["per_seed"])
                       for k in ("auroc", "auprc", "f1", "fpr", "fpr_drift", "fpr_post_r3")},
        note="Added after the final run (analysis only): refined O4 a + c against fixed w = 10, the fixed window "
             "closest to its mean window; paired bootstrap over seeds 3-7.")
    hf, hi = C.RESULTS / "r3_hai_final.json", C.RESULTS / "r3_hai_iforest.json"
    if hf.exists():
        hr = C.load_json(hf)["results"]
        if hi.exists():
            hr["iforest"] = C.load_json(hi)["results"]["iforest"]
        keys = ("auroc", "auprc", "f1", "fpr", "event_recall", "event_recall_chance_mean", "segment_precision",
                "event_f1", "false_segments_per_hour", "event_mean_delay_s")
        r["hai"] = dict(source="results/r3_hai_final.json (frozen script, one run on test2) and "
                               "results/r3_hai_iforest.json (IF baseline, DEVIATIONS T1-16)",
                        mean_over_seeds={v: {sp: {k: (x["summary"][sp][k]["mean"] if "summary" in x else x[sp][k])
                                                  for k in keys} for sp in ("test1", "test2")}
                                         for v, x in hr.items()})
    r["conclusions"] = CONCLUSIONS
    C.save_json(r, C.RESULTS / "r3_t1.json")
    S = r["summary"]
    print("| variant | AUROC | AUPRC | F1 | FPR | FPR R2 maint. | FPR after R3 | FPR drift | recall A | recall B | "
          "recall C | recall D | mean ŵ |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    g = lambda v, k: (f"{S[v][k]['mean']:.3f} ± {S[v][k]['std']:.3f}" if k in S[v] else "n/a")
    for v in ORDER:
        if v not in S:
            continue
        rs = []
        for k in ("recall_stage1", "recall_stage2", "recall_stage3", "recall_stage4"):
            vals = [C.load_json(C.RESULTS / f"r3_t1_s{s}.json")["variants"][v]["test"].get(k) for s in SEEDS]
            rs.append(f"{np.nanmean(np.array(vals, float)):.3f}")
        mt = f"{summ[v]['mean']:.3f}" if v in summ else "n/a"
        print(f"| {NAME[v]} | {g(v, 'auroc')} | {g(v, 'auprc')} | {g(v, 'f1')} | {g(v, 'fpr')} | {mt} | "
              f"{S[v]['fpr_post_r3']['mean']:.3f} | {S[v]['fpr_drift']['mean']:.3f} | " + " | ".join(rs) +
              f" | {S[v]['w_mean']['mean']:.1f} |")
    print()
    print("| comparison (new − old) | ΔAUROC [95 % CI] | ΔAUPRC [95 % CI] | ΔF1 [95 % CI] | ΔFPR [95 % CI] | "
          "ΔFPR R2 maint. [95 % CI] |")
    print("|---|---|---|---|---|---|")
    f = lambda d: f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"
    for pk, d in r["paired"].items():
        new, old = pk.split("_vs_")
        mk = paired.get(pk)
        print(f"| {new} vs {old} | {f(d['auroc'])} | {f(d['auprc'])} | {f(d['f1'])} | {f(d['fpr'])} | "
              f"{f(mk) if mk else 'n/a'} |")


if __name__ == "__main__":
    main()
