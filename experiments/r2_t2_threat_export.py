"""Round R2, track T2 -> T1: export of the causal Tier-2 threat level T(t) for a risk-coupled Tier-1 window (T1-e).

KC-a definition: T(t) = max(T(t-1) * exp(-dt / tau), 1 - p0) for Tier-2 alarms (argmax != normal) of gated windows,
tau = 60 min; gate = ORIGINAL Tier-1 (O4 meta) window score > 90th percentile of validation, lowered to the
q_lo quantile while T > 0.5 (q_lo = 0 = R2-rule choice for the R = 4 base features); Tier-2 posteriors = HGB on
the base features with CP rank R = 4:
  * attack-train day: out-of-fold LOCO posteriors (fold = campaign slot);
  * development test period: model trained on all labelled data.
Causality: T at Tier-1 step t uses only Tier-2 outputs of windows ending strictly before t (window s is usable
from step s + 1), decayed since that window.
Output: results/r2_threat_seed<s>.npz  (t_step, threat, t_step_val, threat_val, t_step_devtest, threat_devtest,
readme).  Run: python experiments/r2_t2_threat_export.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C
C.setup_threads(1)

import numpy as np

import campaign as CA
import r1_t2_analyse as RA
import testbed as tb

TAU, Q_LO, VAR = 60.0, 0, "R4"
README = ("Causal Tier-2 threat level T(t) per Tier-1 step (10 s). KC-a: T(t)=max(T(t-1)*exp(-dt/60min), 1-p0) on "
          "Tier-2 alarms of gated windows; gate = ORIGINAL Tier-1 (O4 meta) window score > q90 of validation, "
          "q0 (all windows) while T>0.5; Tier-2 = HGB, base features, CP rank 4. threat_val: attack-train day, "
          "out-of-fold LOCO posteriors (fold = campaign slot). threat_devtest: development test period, model "
          "trained on all labelled data. T at step t uses only windows ending strictly before t. Windows every "
          "6 steps (1 min); between windows T decays. SYNTHETIC testbed, development seeds.")


def main():
    for seed in (0, 1, 2):
        z, _ = RA.load(seed)
        ds = tb.get_dataset(seed)
        sb = tb.split_bounds(ds["meta"])
        out = {}
        for split, key in (("atk", "val"), ("test", "devtest")):
            st = z[f"steps_{split}"]
            hi = RA.thr_of(z, 90)
            lo = RA.thr_of(z, Q_LO)
            a, s_, g, Tpost = CA.cascade_threat(z[f"z_{split}"], hi, lo, z[f"p_{VAR}_{split}"], TAU, return_T=True)
            t, T = CA.threat_per_step(st, Tpost, sb[split][0], sb[split][1], TAU)
            out[f"t_step_{key}"] = t
            out[f"threat_{key}"] = T.astype(np.float32)
            y = ds["lab_step"][t]
            C.log(f"seed {seed} {key}: steps {t[0]}..{t[-1]}, mean T normal={T[y == 0].mean():.3f} "
                  f"attack={T[y > 0].mean():.3f}, frac T>0.5: normal={np.mean(T[y == 0] > 0.5):.3f} "
                  f"attack={np.mean(T[y > 0] > 0.5):.3f}")
        out["t_step"] = np.concatenate([out["t_step_val"], out["t_step_devtest"]])
        out["threat"] = np.concatenate([out["threat_val"], out["threat_devtest"]])
        out["readme"] = np.array(README)
        np.savez_compressed(C.RESULTS / f"r2_threat_seed{seed}.npz", **out)
    C.log("threat export done")


if __name__ == "__main__":
    main()
