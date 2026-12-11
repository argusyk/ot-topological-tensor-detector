"""Post hoc check (analysis only, no training, no choice): how much does the one-step score/label alignment of the
frozen Tier-1 evaluation change the final testbed metrics?

Score index k is the error of predicting X[k + 1] from X[..k] (tier1.Stream.batch). The evaluation compares it
with lab_step[k] and timestamps it at the end of step k, (k + 1) * STEP. Its input is complete only at the end of
step k + 1. A strictly causal alignment pairs label k with score k - 1. This script recomputes the final test
metrics of seeds 3-7 with the causal alignment z_c[k] = z[k - 1]. It uses the saved final streams and the frozen
thresholds; the validation threshold is not refit. Output: results/r3_t1_alignment.json
Run:  python experiments/r3_tier1_alignment.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C

import numpy as np

import testbed as tb

SEEDS = [3, 4, 5, 6, 7]
VARS = ["meta", "nometa", "heuristic", "fixed2", "fixed25", "fixed100", "fixed200", "ac"]
KEYS = ["auroc", "auprc", "f1", "fpr", "recall_stage1", "recall_stage2", "recall_stage3", "recall_stage4",
        "campaign_detection_rate", "campaign_mean_delay_min"]


def main():
    import r3_tier1_final as R3
    per = {}
    for s in SEEDS:
        ds = tb.get_dataset(s)
        sb = tb.split_bounds(ds["meta"])
        frozen = C.load_json(C.RESULTS / f"r3_t1_s{s}.json")["variants"]
        o = np.load(C.CACHE / f"t1_s{s}.npz")
        st = {v: (o[f"z_{v}"], o[f"w_{v}"]) for v in VARS if f"z_{v}" in o}
        for name, v in (("t1r", "fixed2"), ("t1r_o4", "ac")):
            q = np.load(C.CACHE / f"{name}_s{s}.npz")
            st[v] = (q["z_ref"], q["w_ref"])
        per[s] = {}
        for v in VARS:
            z, w = st[v]
            thr = frozen[v]["thr99"]
            a = R3.metrics_all(z, w, thr, ds, sb)["test"]
            zc = np.r_[np.float32(np.nan), z[:-1]]
            wc = np.r_[np.float32(np.nan), w[:-1]]
            b = R3.metrics_all(zc, wc, thr, ds, sb)["test"]
            per[s][v] = dict(frozen={k: a[k] for k in KEYS}, causal={k: b[k] for k in KEYS},
                             check_vs_r3_json=max(abs(a[k] - frozen[v]["test"][k]) for k in ("auroc", "auprc", "fpr")))
    summ = {}
    for v in VARS:
        summ[v] = {}
        for k in KEYS:
            fa = np.array([per[s][v]["frozen"][k] for s in SEEDS], float)
            fb = np.array([per[s][v]["causal"][k] for s in SEEDS], float)
            summ[v][k] = dict(frozen=float(np.nanmean(fa)), causal=float(np.nanmean(fb)),
                              diff=float(np.nanmean(fb - fa)), diff_min=float(np.nanmin(fb - fa)),
                              diff_max=float(np.nanmax(fb - fa)))
    # does the ranking of the main comparisons change?
    pairs = {}
    for a, b in [("meta", "ac"), ("heuristic", "ac"), ("fixed2", "ac"), ("meta", "fixed2"), ("heuristic", "fixed2")]:
        pairs[f"{b}_vs_{a}"] = {k: dict(frozen=summ[b][k]["frozen"] - summ[a][k]["frozen"],
                                        causal=summ[b][k]["causal"] - summ[a][k]["causal"])
                                for k in ("auroc", "auprc", "f1", "fpr")}
    C.save_json(dict(seeds=SEEDS, per_seed=per, summary=summ, pairs=pairs,
                     note="POST HOC. frozen = alignment of the frozen evaluation (score k vs label k); causal = score "
                          "k - 1 vs label k (input complete at the end of step k). Saved final streams, frozen "
                          "thresholds."), C.RESULTS / "r3_t1_alignment.json")
    print("| variant | AUROC frozen → causal | AUPRC | F1 | FPR | campaign delay min |")
    print("|---|---|---|---|---|---|")
    for v in VARS:
        S = summ[v]
        f = lambda k, n=3: f"{S[k]['frozen']:.{n}f} → {S[k]['causal']:.{n}f}"
        print(f"| {v} | {f('auroc')} | {f('auprc')} | {f('f1')} | {f('fpr', 4)} | {f('campaign_mean_delay_min', 2)} |")
    print()
    for pk, d in pairs.items():
        print(pk, {k: (round(x["frozen"], 4), round(x["causal"], 4)) for k, x in d.items()})
    print("max check vs r3 json", max(per[s][v]["check_vs_r3_json"] for s in SEEDS for v in VARS))


if __name__ == "__main__":
    main()
