"""R3 / T1-hai FINAL, baseline only: Isolation Forest on HAI 23.05 test1 and test2.

The frozen script r3_hai_final.py evaluates the PCA baseline but not the Isolation Forest (IF) baseline of E8.
This script adds IF with the E8 settings fixed in advance (e8_hai.py, baselines()): 200 trees, random_state = 0,
fit on a random 50 000-sample subset of the first 90 % of train1 (numpy default_rng(0)), score = -score_samples,
threshold = 99th percentile of the validation scores (last 10 % of train1). It has no tunable setting and selects
nothing; it was written before any test2 metric was seen (results/ROUNDS_T1.md, section 4; DEVIATIONS T1-16).
Metrics: the same RH.metrics (point and event level) as r3_hai_final.py.
Output: results/r3_hai_iforest.json
Run:  python experiments/r3_hai_iforest.py [--hai-dir PATH] [--hai-test2-dir PATH]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_hai_common as RH  # noqa: E402
import d2common as C

import numpy as np
from sklearn.ensemble import IsolationForest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hai-dir", default=None)
    ap.add_argument("--hai-test2-dir", default=str(RH.TEST2_DEFAULT))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not (C.RESULTS / "FROZEN_CONFIG.json").exists():
        raise SystemExit("results/FROZEN_CONFIG.json does not exist: test2 may only be read after the freeze")
    Xtr, Xte1, y1, prep = RH.load(RH.hai_dir(a.hai_dir))
    Xte2, y2 = RH.load_test2(Path(a.hai_test2_dir), prep["keep"], prep["mu"], prep["sd"])
    n_tr = int(0.9 * len(Xtr))
    rng = np.random.default_rng(a.seed)
    sub = rng.choice(n_tr, 50000, replace=False)
    iso = IsolationForest(n_estimators=200, random_state=a.seed).fit(Xtr[sub])
    sv = -iso.score_samples(Xtr[n_tr:])
    thr = float(np.percentile(sv, 99))
    s1, s2 = -iso.score_samples(Xte1), -iso.score_samples(Xte2)
    out = dict(note="REAL data (HAI 23.05). Isolation Forest baseline with the E8 settings (no tuning). test1 = "
                    "development data; test2 = FINAL held-out data. Threshold = 99th percentile of validation "
                    "(last 10 % of train1).",
               seed=a.seed, test2_rows=int(len(y2)),
               results=dict(iforest=dict(test1=RH.metrics(s1, y1, thr), test2=RH.metrics(s2, y2, thr))))
    C.save_json(out, C.RESULTS / "r3_hai_iforest.json")
    for split in ("test1", "test2"):
        m = out["results"]["iforest"][split]
        C.log(f"iforest {split}: AUROC={m['auroc']:.3f} AUPRC={m['auprc']:.3f} FPR={m['fpr']:.4f} "
              f"evRec={m['event_recall']:.2f} segP={m['segment_precision']:.2f} evF1={m['event_f1']:.3f} "
              f"FA/h={m['false_segments_per_hour']:.2f}")
    C.log("r3_hai_iforest done")


if __name__ == "__main__":
    main()
