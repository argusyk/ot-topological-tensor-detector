"""POST HOC diagnostic for the R4 stress test (descriptive only, no model is fitted): why the polling-conformance
features (v2) react to R4.  For every request after t4 (R4 period) the frozen PollingConformance(robust=True)
template decides whether its key (unit, FC, address, quantity; the source is not part of the key) is periodic and
whether the request is off-grid.  Reported per PLC, standard vs R4: requests per minute, share of requests on
periodic keys, share of off-grid requests, and the median template dispersion MAD/median (the periodicity test is
MAD/median < 0.25).  PLC 2 is not polled by the new historian client, so it separates the effect of the
network-path jitter from that of the historian's extra requests on the HMI keys of PLC 1 and PLC 3.
Run:  python experiments/r4_t2_polling_diag.py        Output: results/r4_t2_polling_diag.json
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import d2common as C
C.setup_threads(2)

import numpy as np

import testbed as tb
import testbed_r4 as TR4
import tier2 as T2

T4_S = 4 * 86400 + 6.5 * 3600
SEEDS = (3, 4, 5, 6, 7)


def stats(ds):
    pc = T2.PollingConformance(ds["tx"], robust=True)
    req = np.flatnonzero(ds["tx"]["dir"] == 0)
    t = ds["tx"]["t"][req]
    m4 = (t >= T4_S) & (ds["tx"]["stage"][req] == 0)
    minutes = (float(t.max()) - T4_S) / 60.0
    # template dispersion of every request (recomputed as in PollingConformance, robust variant)
    out = {}
    for u in (1, 2, 3):
        k = m4 & (pc.uid == u)
        out[f"plc{u}"] = dict(requests_per_min=float(k.sum() / minutes),
                              share_periodic=float(pc.periodic[k].mean()) if k.any() else float("nan"),
                              share_offgrid=float(pc.offgrid[k].mean()) if k.any() else float("nan"),
                              mean_irregularity_z_periodic=float(pc.absdev[k & pc.periodic].mean())
                              if (k & pc.periodic).any() else float("nan"))
    return out


def main():
    res = {}
    for s in SEEDS:
        res[s] = dict(standard=stats(tb.get_dataset(s)), r4=stats(TR4.get_dataset(s, r4=True)))
        C.log(f"seed {s}: " + "  ".join(f"PLC{u} periodic {res[s]['standard'][f'plc{u}']['share_periodic']:.3f}->"
                                        f"{res[s]['r4'][f'plc{u}']['share_periodic']:.3f} req/min "
                                        f"{res[s]['standard'][f'plc{u}']['requests_per_min']:.1f}->"
                                        f"{res[s]['r4'][f'plc{u}']['requests_per_min']:.1f}" for u in (1, 2, 3)))
    summ = {side: {f"plc{u}": {k: dict(zip(("mean", "std"), C.mean_std([res[s][side][f"plc{u}"][k] for s in SEEDS])))
                               for k in res[SEEDS[0]][side]["plc1"]} for u in (1, 2, 3)} for side in ("standard", "r4")}
    C.save_json(dict(per_seed=res, summary=summ, note="POST HOC descriptive diagnostic; benign requests after t4"),
                C.RESULTS / "r4_t2_polling_diag.json")


if __name__ == "__main__":
    main()
