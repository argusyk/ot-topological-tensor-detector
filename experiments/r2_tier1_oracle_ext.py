"""R2: T1-diag oracle schedules re-computed on the extended window grid {2, 3, 5, 10, 25, 50, 100, 200}
(R2 found the best fixed window at w = 2, below the R1 oracle grid {10, ..., 200}; results/ROUNDS_T1.md 2.5).
Same code as experiments/r1_tier1_diag.py (pretrained encoder, no fine-tuning), only the grid differs; the
benign-/any-onset oracles keep their R1 grid.  Development seeds 0-2 only.
Outputs: results/cache/r2t1_oracle_ext_s<seed>.json; --aggregate -> results/r2_tier1_oracle_ext.json
Run:  python experiments/r2_tier1_oracle_ext.py --seeds 0 1 2;  python experiments/r2_tier1_oracle_ext.py --aggregate
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_tier1_diag as D  # noqa: E402
import r1_tier1_common as RC  # noqa: E402
import d2common as C

import tier1 as T1

W_EXT = [2.0, 3.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0]
D.W_OR = W_EXT
D.W_BANK = W_EXT
KEYS = ["fixed2", "fixed3", "fixed5", "fixed10", "fixed25", "fixed50", "fixed100", "fixed200", "heuristic",
        "oracle_loss", "causal_loss_lam0", "causal_loss_lam0.5", "causal_loss_lam0.9", "oracle_benign_onset",
        "oracle_any_onset", "oracle_label"]


def aggregate(seeds):
    per = {s: C.load_json(C.CACHE / f"r2t1_oracle_ext_s{s}.json")["oracles"] for s in seeds}
    summ = {}
    for k in KEYS:
        if not all(k in per[s] for s in seeds):
            continue
        summ[k] = {}
        for split in ("atk", "test"):
            summ[k][split] = {}
            for mk in ("auroc", "auprc", "fpr", "fpr_drift"):
                vals = [per[s][k][split][mk] for s in seeds]
                m, sd = C.mean_std(vals)
                summ[k][split][mk] = dict(mean=m, std=sd, per_seed=vals)
        if "w_share" in per[seeds[0]][k]:
            summ[k]["w_share"] = {w: sum(per[s][k]["w_share"][w] for s in seeds) / len(seeds)
                                  for w in per[seeds[0]][k]["w_share"]}
    fixed = [k for k in summ if k.startswith("fixed")]
    best = max(fixed, key=lambda k: summ[k]["atk"]["auprc"]["mean"])
    out = dict(seeds=seeds, grid=W_EXT, best_fixed_pretrained=best, summary=summ,
               note="SYNTHETIC testbed; pretrained encoder (no fine-tuning); 'atk' = attack-train day (validation), "
                    "'test' = dev-test of seeds 0-2 (development data).")
    C.save_json(out, C.RESULTS / "r2_tier1_oracle_ext.json")
    for k in summ:
        a, t = summ[k]["atk"], summ[k]["test"]
        C.log(f"{k:22s} val AUROC {a['auroc']['mean']:.3f} AUPRC {a['auprc']['mean']:.3f}±{a['auprc']['std']:.3f} "
              f"FPR {a['fpr']['mean']:.3f} | dev-test AUPRC {t['auprc']['mean']:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=RC.SEEDS_DEV)
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    cfg = dict(T1.DEFAULT_CFG)
    if a.aggregate:
        aggregate(a.seeds)
    else:
        for s in a.seeds:
            res = D.run_seed(s, cfg, only_causal=True)          # stops after the oracle schedules
            C.save_json(res, C.CACHE / f"r2t1_oracle_ext_s{s}.json")
    C.log("r2_tier1_oracle_ext done")


if __name__ == "__main__":
    main()
