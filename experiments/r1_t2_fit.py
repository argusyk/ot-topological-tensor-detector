"""Round R1, track T2 - heavy part: features and classifier posteriors for one development seed.

For one seed (0-2 = development data):
  * extends the cached Tier-2 features with CP features for every rank 1..12 and polling-conformance
    features (pipeline.extend_variant);
  * fits the Tier-2 HGB (same settings as E3) for several feature variants, both
      - leave-one-campaign-out (LOCO) on the attack-train day (5 folds, one campaign slot each; training =
        normal train windows + the other 4 slots)  -> out-of-fold posteriors on the attack-train day, and
      - on all labelled data (as in E3)            -> posteriors on validation and test windows;
  * stores Tier-1 window scores and validation thresholds needed by the cascade.
Output: results/cache/r1t2_s<seed>.npz and results/cache/r1t2_s<seed>.json (consumed by r1_t2_analyse.py).

Run (from the repository root):  python experiments/r1_t2_fit.py --seed 0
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

QS = (0, 50, 70, 80, 90, 95, 99)
LAMS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
CS = (0.5, 1.0, 2.0)


def rank_grid(sel):
    """R* for the original J and the scale-normalised J over the (lambda, c) grid."""
    rel = np.asarray(sel["relerr"])
    s_t = np.asarray(sel["s_tilde"])
    pi_t = np.asarray(sel["pi_tilde"])
    out = []
    for c in CS:
        pen = np.cumsum((s_t - c * pi_t) ** 2)
        for lam in LAMS:
            for form in ("orig", "norm"):
                J = rel + lam * pen if form == "orig" else rel / rel[0] + lam * pen / max(pen[-1], 1e-12)
                out.append(dict(form=form, lam=lam, c=c, r=int(np.argmin(J)) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    seed = a.seed
    assert seed in (0, 1, 2), "R1 uses development seeds 0-2 only"
    C.seed_all(seed)
    tm = C.Timer()
    ds = tb.get_dataset(seed)
    tokpack = P.tokenize(ds)
    F = P.extend_variant(seed, "meta", ds, tokpack)
    sel_all = F["rank_selection_all"]
    grid = rank_grid(sel_all)
    r_orig = int(F["rank_selection"]["r_star"])
    ranks = sorted({g["r"] for g in grid} | {int(sel_all["r_cc"]), 2, 4, 8, 12, r_orig})
    C.log(f"seed {seed}: R*(orig)={r_orig} R_cc={sel_all['r_cc']} ranks to evaluate {ranks}")
    variants = {f"R{r_orig}": dict(rank=r_orig, poll=False), "poll": dict(rank=r_orig, poll=True)}
    variants.update({f"R{r}": dict(rank=r, poll=False) for r in ranks if r != r_orig})
    variants["poll_only_extra"] = dict(rank=r_orig, poll=True, cp=False, topo=False)

    sets = {k: np.asarray(F["feats"][k]["steps"]) for k in ("train", "val", "atk", "test")}
    fold = CA.loco_folds(ds, sets["atk"])
    t1 = np.load(C.CACHE / f"t1_s{seed}.npz")
    z = t1["z_meta"]
    zv = P.tier1_window_scores(z, np.arange(sets["val"][0] - 5, sets["val"][-1] + 1))
    thr = np.array([float(np.percentile(zv, q)) if q > 0 else -1e18 for q in QS])
    out = dict(steps_atk=sets["atk"], steps_val=sets["val"], steps_test=sets["test"], fold=fold, thr=thr,
               qs=np.array(QS), z_atk=P.tier1_window_scores(z, sets["atk"]),
               z_val=P.tier1_window_scores(z, sets["val"]), z_test=P.tier1_window_scores(z, sets["test"]))
    ytr_n = P.labels(ds, sets["train"])
    yatk = P.labels(ds, sets["atk"])
    times = {}
    for name, v in variants.items():
        vpath = C.CACHE / f"r1t2_s{seed}_{name}.npz"          # per-variant cache (resumable runs)
        if vpath.exists():
            zc = np.load(vpath)
            for k in ("atk", "val", "test"):
                out[f"p_{name}_{k}"] = zc[k]
            times[name] = float(zc["t"])
            continue
        kw = dict(rank=v["rank"], poll=v["poll"], cp=v.get("cp", True), topo=v.get("topo", True))
        if name == "poll_only_extra":      # rate + polling features only (diagnostic of T2-B alone)
            Xs = {k: np.concatenate([F["feats"][k]["rate"], F["feats"][k]["poll"]], 1) for k in sets}
        else:
            Xs = {k: P.assemble_x(F, k, **kw) for k in sets}
        tv = C.Timer()
        oof = np.zeros((len(sets["atk"]), CA.N_CLASSES))
        for f in range(int(fold.max()) + 1):
            tr = fold != f
            clf = P.fit_hgb(np.concatenate([Xs["train"], Xs["atk"][tr]]), np.concatenate([ytr_n, yatk[tr]]), seed)
            pr = np.zeros((int((~tr).sum()), CA.N_CLASSES))
            pr[:, clf.classes_] = clf.predict_proba(Xs["atk"][~tr])
            oof[~tr] = pr
        clf = P.fit_hgb(np.concatenate([Xs["train"], Xs["atk"]]), np.concatenate([ytr_n, yatk]), seed)
        for k in ("val", "test"):
            pr = np.zeros((len(sets[k]), CA.N_CLASSES))
            pr[:, clf.classes_] = clf.predict_proba(Xs[k])
            out[f"p_{name}_{k}"] = pr
        out[f"p_{name}_atk"] = oof
        times[name] = tv.lap()
        np.savez_compressed(vpath, atk=oof, val=out[f"p_{name}_val"], test=out[f"p_{name}_test"], t=times[name])
        yb = yatk > 0
        al = oof.argmax(1) > 0
        C.log(f"  seed {seed} {name:16s} LOCO single-tier F1={CA.f1_from(CA.counts(yb, al))['f1']:.3f} "
              f"two-tier F1={CA.f1_from(CA.counts(yb, al & (out['z_atk'] > thr[QS.index(90)])))['f1']:.3f} "
              f"({times[name]:.0f}s)")
    np.savez_compressed(C.CACHE / f"r1t2_s{seed}.npz", **out)
    C.save_json(dict(seed=seed, r_orig=r_orig, rank_selection_all=sel_all, rank_grid=grid, ranks=ranks,
                     variants=variants, fit_time_s=times, t_extend_s=F["t_extend_s"], wall_s=tm.lap(),
                     env=C.env_info()), C.CACHE / f"r1t2_s{seed}.json")
    C.log(f"seed {seed} done in {tm.lap():.0f}s")


if __name__ == "__main__":
    main()
