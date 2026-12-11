"""Round R2, track T2 - heavy part: posteriors for the refined feature variants of one development seed.

Variants (HGB as in E3; LOCO on the attack-train day + full fit for validation/test, as in r1_t2_fit.py):
  poll2        rate + CP(original R*) + topology/landscapes + polling-conformance v2 (robust to the key's own
               jitter, PollingConformance(robust=True))
  poll2_R<r>   the same with CP rank r (r given by --rank, the rank chosen on LOCO in R1), if r != original R*
Output: results/cache/r1t2_s<seed>_<variant>.npz (same format as R1, read by r2_t2_analyse.py).
Run (from the repository root):  python experiments/r2_t2_fit.py --seed 0 [--rank R]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import d2common as C
C.setup_threads(2)

import numpy as np

import campaign as CA
import pipeline as P
import testbed as tb
import tier2 as T2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--rank", type=int, default=None)
    a = ap.parse_args()
    seed = a.seed
    assert seed in (0, 1, 2), "R2 uses development seeds 0-2 only"
    C.seed_all(seed)
    tm = C.Timer()
    ds = tb.get_dataset(seed)
    F = P.extend_variant(seed, "meta", ds)
    r_orig = int(F["rank_selection"]["r_star"])
    w = P.t1_window(seed, "meta")
    pc = T2.PollingConformance(ds["tx"], robust=True)
    sets = {k: np.asarray(F["feats"][k]["steps"]) for k in ("train", "val", "atk", "test")}
    for k, st in sets.items():
        L = 3 * 0.5 * np.maximum(w[st], 1.0) * tb.STEP
        F["feats"][k]["poll"] = pc.features((st + 1) * tb.STEP, L)        # v2 replaces v1 in this process only
    variants = {"poll2": r_orig}
    if a.rank and a.rank != r_orig:
        variants[f"poll2_R{a.rank}"] = a.rank
    fold = CA.loco_folds(ds, sets["atk"])
    ytr_n = P.labels(ds, sets["train"])
    yatk = P.labels(ds, sets["atk"])
    for name, r in variants.items():
        vpath = C.CACHE / f"r1t2_s{seed}_{name}.npz"
        if vpath.exists():
            continue
        Xs = {k: P.assemble_x(F, k, rank=r, poll=True) for k in sets}
        tv = C.Timer()
        oof = np.zeros((len(sets["atk"]), CA.N_CLASSES))
        for f in range(int(fold.max()) + 1):
            tr = fold != f
            clf = P.fit_hgb(np.concatenate([Xs["train"], Xs["atk"][tr]]), np.concatenate([ytr_n, yatk[tr]]), seed)
            pr = np.zeros((int((~tr).sum()), CA.N_CLASSES))
            pr[:, clf.classes_] = clf.predict_proba(Xs["atk"][~tr])
            oof[~tr] = pr
        clf = P.fit_hgb(np.concatenate([Xs["train"], Xs["atk"]]), np.concatenate([ytr_n, yatk]), seed)
        res = {}
        for k in ("val", "test"):
            pr = np.zeros((len(sets[k]), CA.N_CLASSES))
            pr[:, clf.classes_] = clf.predict_proba(Xs[k])
            res[k] = pr
        np.savez_compressed(vpath, atk=oof, val=res["val"], test=res["test"], t=tv.lap())
        yb = yatk > 0
        al = oof.argmax(1) > 0
        C.log(f"  seed {seed} {name:12s} LOCO single-tier F1={CA.f1_from(CA.counts(yb, al))['f1']:.3f}")
    C.log(f"seed {seed} R2 fit done in {tm.lap():.0f}s")


if __name__ == "__main__":
    main()
