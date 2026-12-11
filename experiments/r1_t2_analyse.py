"""Round R1, track T2 - selection on validation and development report.

Consumes results/cache/r1t2_s<seed>.npz/.json (experiments/r1_t2_fit.py, seeds 0-2) and
  * T2-rank: LOCO F1 of every evaluated CP rank; R*(lambda, c) for the original and the scale-normalised
    criterion; (form, lambda, c) chosen by the pre-registered rule on LOCO; CORCONDIA and validation-chosen rank;
  * T2-B / T2-killchain: baseline cascade, single tier, KC-a (risk-adaptive gate), KC-b (+ lowered stage
    threshold), KC-c (kill-chain HMM filter), each on base and base+polling posteriors; grids searched on LOCO
    (attack-train day, out-of-fold) + validation day;
  * reports the chosen configurations on the development test period (seeds 0-2; NOT used for choosing).
Selection rule (pre-registered in results/ROUNDS_T2.md): maximise pooled LOCO F1 subject to LOCO FPR <= 0.025
and validation-day FPR <= 0.025.
Output: results/r1_t2.json.   Run: python experiments/r1_t2_analyse.py
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import d2common as C
C.setup_threads(2)

import numpy as np

import campaign as CA
import testbed as tb

SEEDS = [0, 1, 2]
FPR_MAX = 0.025
OUT = "r1_t2.json"


def load(seed):
    pth = C.CACHE / f"r1t2_s{seed}.npz"
    if pth.exists():
        return dict(np.load(pth)), C.load_json(C.CACHE / f"r1t2_s{seed}.json")
    # partial run (--kc-only): rebuild the shared arrays and read the per-variant caches
    import pipeline as P
    ds = tb.get_dataset(seed)
    F = P.build_variant(seed, "meta", ds)
    sets = {k: np.asarray(F["feats"][k]["steps"]) for k in ("val", "atk", "test")}
    zz = np.load(C.CACHE / f"t1_s{seed}.npz")["z_meta"]
    zv = P.tier1_window_scores(zz, np.arange(sets["val"][0] - 5, sets["val"][-1] + 1))
    qs = (0, 50, 70, 80, 90, 95, 99)
    z = dict(steps_atk=sets["atk"], steps_val=sets["val"], steps_test=sets["test"], fold=CA.loco_folds(ds, sets["atk"]),
             thr=np.array([float(np.percentile(zv, q)) if q > 0 else -1e18 for q in qs]), qs=np.array(qs),
             **{f"z_{k}": P.tier1_window_scores(zz, sets[k]) for k in sets})
    for f in sorted(C.CACHE.glob(f"r1t2_s{seed}_*.npz")):
        v = f.stem.split(f"r1t2_s{seed}_", 1)[1]
        zc = np.load(f)
        for k in ("atk", "val", "test"):
            z[f"p_{v}_{k}"] = zc[k]
    r_orig = int(F["rank_selection"]["r_star"])
    return z, dict(r_orig=r_orig, partial=True)


def thr_of(z, q):
    return float(z["thr"][list(z["qs"]).index(q)])


# ------------------------------------------------------------------------------------------------
def run_method(z, var, split, method, prm):
    """Apply one cascade method to one split ('atk' | 'val' | 'test'); returns alarm, stage, gate."""
    zz = z[f"z_{split}"]
    p = z[f"p_{var}_{split}"]
    hi = thr_of(z, prm.get("q_hi", 90))
    if method == "base":
        return CA.cascade_base(zz, hi, p)
    lo = thr_of(z, prm["q_lo"])
    if method in ("kca", "kcb"):
        return CA.cascade_threat(zz, hi, lo, p, prm["tau"], theta_low=prm.get("theta_low"))
    if method == "kcc":
        Tm = CA.transition_matrix(prm["eps"], prm["r_skip"], prm["d_s"], prm["d_g"])
        a, s, g, _ = CA.cascade_hmm(zz, hi, lo, p, Tm, gamma=prm["gamma"], theta=prm["theta"])
        return a, s, g
    raise ValueError(method)


GRIDS = {
    "base": [dict(q_hi=90)],
    "single": [dict(q_hi=0)],
    "kca": [dict(tau=t, q_lo=q) for t in (15, 30, 60, 120) for q in (0, 50, 80)],
    "kcb": [dict(tau=t, q_lo=q, theta_low=th) for t in (15, 30, 60, 120) for q in (0, 50, 80) for th in (0.2, 0.35)],
    "kcc": [dict(eps=e, r_skip=r, d_s=ds_, d_g=dg, gamma=g, theta=th, q_lo=q)
            for e, r, ds_, dg, g, th, q in itertools.product((1e-3, 1e-2), (0.2, 1.0), (15, 30), (10, 30), (0.5, 1.0),
                                                            (0.3, 0.5, 0.7), (0, 50))],
}


def method_of(name):
    return "base" if name == "single" else name


def val_counts(D, var, name, prm):
    """Pooled counts over seeds: LOCO (attack-train day, out-of-fold) and validation day."""
    c_loco, c_val, gate_frac = np.zeros(4), np.zeros(4), []
    per_seed = []
    for s in SEEDS:
        z, ds = D[s]["z"], D[s]["ds"]
        a, st, g = run_method(z, var, "atk", method_of(name), prm)
        cl = CA.counts(ds["lab_step"][z["steps_atk"]], a)
        av, _, gv = run_method(z, var, "val", method_of(name), prm)
        cv = CA.counts(ds["lab_step"][z["steps_val"]], av)
        c_loco += cl
        c_val += cv
        gate_frac.append(float(g.mean()))
        per_seed.append(CA.f1_from(cl)["f1"])
    r = CA.f1_from(c_loco)
    return dict(loco_f1=r["f1"], loco_precision=r["precision"], loco_recall=r["recall"], loco_fpr=r["fpr"],
                val_fpr=CA.f1_from(c_val)["fpr"], loco_frac_tier2=float(np.mean(gate_frac)),
                loco_f1_per_seed=per_seed)


def admissible(v):
    return v["loco_fpr"] <= FPR_MAX and v["val_fpr"] <= FPR_MAX


def loco_detail(D, var, name, prm):
    """Per-seed LOCO segment metrics (stage recall, FPR in maintenance, campaigns without A)."""
    rows = {}
    for s in SEEDS:
        z, ds = D[s]["z"], D[s]["ds"]
        a, st, g = run_method(z, var, "atk", method_of(name), prm)
        camps = [c for c in ds["meta"]["campaigns"] if c["split"] == "train"]
        rows[s] = CA.evaluate_segment(ds, z["steps_atk"], a, st, g, camps)
        av, sv, gv = run_method(z, var, "val", method_of(name), prm)
        rows[s]["val"] = CA.evaluate_segment(ds, z["steps_val"], av, sv, gv, [])
    return rows


def test_detail(D, var, name, prm):
    rows = {}
    for s in SEEDS:
        z, ds = D[s]["z"], D[s]["ds"]
        a, st, g = run_method(z, var, "test", method_of(name), prm)
        camps = [c for c in ds["meta"]["campaigns"] if c["split"] == "test"]
        rows[s] = CA.evaluate_segment(ds, z["steps_test"], a, st, g, camps)
    return rows


KEYS = ["f1", "precision", "recall", "fpr", "fpr_maintenance", "fpr_outside_maintenance", "recall_stage1",
        "recall_stage2", "recall_stage3", "recall_stage4", "stage_macro_f1", "frac_tier2",
        "campaign_detection_rate", "campaign_early_rate", "recall_campaigns_without_A",
        "detection_campaigns_without_A"]


def agg(rows):
    out = {}
    for k in KEYS:
        vals = [rows[s][k] for s in rows if rows[s].get(k) is not None and np.isfinite(rows[s][k])]
        if vals:
            mu, sd = C.mean_std(vals)
            out[k] = dict(mean=mu, std=sd, n=len(vals))
    return out


# ------------------------------------------------------------------------------------------------
def rank_analysis(D):
    infos = {s: D[s]["info"] for s in SEEDS}
    ranks = sorted(set.intersection(*[set(infos[s]["ranks"]) for s in SEEDS]))
    per_rank = {}
    for r in ranks:
        per_rank[r] = {nm: val_counts(D, f"R{r}", nm, GRIDS[nm][0]) for nm in ("base", "single")}
    # (form, lambda, c) -> per-seed rank -> pooled LOCO two-tier F1
    grid_rows = []
    keys = {(g["form"], g["lam"], g["c"]) for g in infos[0]["rank_grid"]}
    for key in sorted(keys):
        rs = {}
        for s in SEEDS:
            rs[s] = [g["r"] for g in infos[s]["rank_grid"] if (g["form"], g["lam"], g["c"]) == key][0]
        if not all(rs[s] in infos[s]["ranks"] for s in SEEDS):
            continue
        c_loco, c_val = np.zeros(4), np.zeros(4)
        for s in SEEDS:
            z, ds = D[s]["z"], D[s]["ds"]
            a, _, _ = run_method(z, f"R{rs[s]}", "atk", "base", dict(q_hi=90))
            c_loco += CA.counts(ds["lab_step"][z["steps_atk"]], a)
            av, _, _ = run_method(z, f"R{rs[s]}", "val", "base", dict(q_hi=90))
            c_val += CA.counts(ds["lab_step"][z["steps_val"]], av)
        r = CA.f1_from(c_loco)
        grid_rows.append(dict(form=key[0], lam=key[1], c=key[2], ranks=[rs[s] for s in SEEDS], loco_f1=r["f1"],
                              loco_fpr=r["fpr"], val_fpr=CA.f1_from(c_val)["fpr"]))
    adm = [g for g in grid_rows if g["loco_fpr"] <= FPR_MAX and g["val_fpr"] <= FPR_MAX] or grid_rows
    best = max(adm, key=lambda g: (round(g["loco_f1"], 4), -g["lam"]))
    vc = max(ranks, key=lambda r: (round(per_rank[r]["base"]["loco_f1"], 4), -r))
    return dict(ranks=ranks, per_rank=per_rank, grid=grid_rows, chosen=best, validation_chosen_rank=vc,
                r_orig={s: infos[s]["r_orig"] for s in SEEDS},
                r_cc={s: infos[s]["rank_selection_all"]["r_cc"] for s in SEEDS})


def rank_stability(chosen, size=120):
    """R* of the chosen criterion vs original R* and CORCONDIA on consecutive 6-h chunks of seed 0
    (normal training period, then the development test period) - same chunks as E3."""
    import pickle
    import tier2 as T2
    with open(C.CACHE / "t2_s0_meta.pkl", "rb") as fh:
        F = pickle.load(fh)
    rows = []
    for Xl, pl, tag in ((F["train_X"], F["feats"]["train"]["p1top"], "train"),
                        (F["test_X_sub"], F["feats"]["test"]["p1top"][::3], "test")):
        for c in range(len(Xl) // size):
            sl = slice(c * size, (c + 1) * size)
            sel, _ = T2.select_rank(np.concatenate(Xl[sl], 0), pl[sl].mean(0), n_iter=60)
            rel, s_t, pi_t = (np.asarray(sel[k]) for k in ("relerr", "s_tilde", "pi_tilde"))
            pen = np.cumsum((s_t - chosen["c"] * pi_t) ** 2)
            if chosen["form"] == "orig":
                J = rel + chosen["lam"] * pen
            else:
                J = rel / rel[0] + chosen["lam"] * pen / max(pen[-1], 1e-12)
            rows.append(dict(period=tag, chunk=c, r_star_orig=sel["r_star"], r_cc=sel["r_cc"],
                             r_star_chosen=int(np.argmin(J)) + 1))
            C.log(f"  stability {tag} {c}: R*orig={sel['r_star']} R_cc={sel['r_cc']} R*chosen={rows[-1]['r_star_chosen']}")
    return rows


def main():
    tm = C.Timer()
    D = {}
    for s in SEEDS:
        z, info = load(s)
        D[s] = dict(z=z, info=info, ds=tb.get_dataset(s))
    res = dict(fpr_max=FPR_MAX, seeds=SEEDS)
    kc_only = "--kc-only" in sys.argv
    # ---------------- T2-rank
    if not kc_only:
        rk = rank_analysis(D)
        res["rank"] = rk
        C.log(f"T2-rank: chosen {rk['chosen']}  validation-chosen rank {rk['validation_chosen_rank']}")
        for r in rk["ranks"]:
            b = rk["per_rank"][r]["base"]
            C.log(f"  rank {r:2d}: LOCO two-tier F1={b['loco_f1']:.3f} FPR={b['loco_fpr']:.4f} "
                  f"val FPR={b['val_fpr']:.4f} | single F1={rk['per_rank'][r]['single']['loco_f1']:.3f}")
    # ---------------- cascade / kill-chain / polling
    r_orig = {s: D[s]["info"]["r_orig"] for s in SEEDS}
    assert len(set(r_orig.values())) == 1, r_orig
    base_var = f"R{r_orig[0]}"
    variants = {"base": base_var, "poll": "poll"}
    search = {}
    for fv, var in variants.items():
        for name, grid in GRIDS.items():
            rows = []
            for prm in grid:
                v = val_counts(D, var, name, prm)
                rows.append(dict(params=prm, **v))
            adm = [r for r in rows if admissible(r)]
            best = max(adm, key=lambda r: (round(r["loco_f1"], 4), -r["loco_frac_tier2"])) if adm else None
            search[f"{fv}/{name}"] = dict(n_configs=len(rows), n_admissible=len(adm), best=best,
                                          best_unconstrained=max(rows, key=lambda r: r["loco_f1"]),
                                          all=rows if len(rows) <= 24 else None)
            b = best or {}
            C.log(f"  {fv:5s}/{name:6s}: {len(adm)}/{len(rows)} admissible; best LOCO F1={b.get('loco_f1', float('nan')):.3f}"
                  f" FPR={b.get('loco_fpr', float('nan')):.4f} valFPR={b.get('val_fpr', float('nan')):.4f}"
                  f" T2 load={b.get('loco_frac_tier2', float('nan')):.2f} params={b.get('params')}")
    res["search"] = search
    # ---------------- details (LOCO segments + development test) for the best of each family
    det = {}
    for key, s_ in search.items():
        if s_["best"] is None:
            continue
        fv, name = key.split("/")
        prm = s_["best"]["params"]
        lo = loco_detail(D, variants[fv], name, prm)
        te = test_detail(D, variants[fv], name, prm)
        det[key] = dict(params=prm, loco=agg(lo), loco_val=agg({s: lo[s]["val"] for s in lo}), test_dev=agg(te),
                        test_dev_per_seed=te)
        t = det[key]["test_dev"]
        C.log(f"  DEV TEST {key:12s}: F1={t['f1']['mean']:.3f} FPR={t['fpr']['mean']:.4f} "
              f"FPR(R2)={t.get('fpr_maintenance', {}).get('mean', float('nan')):.4f} "
              f"recB={t['recall_stage2']['mean']:.3f} mF1={t['stage_macro_f1']['mean']:.3f} "
              f"T2={t['frac_tier2']['mean']:.2f} noA rec={t.get('recall_campaigns_without_A', {}).get('mean', float('nan')):.3f}")
    res["details"] = det
    # overall choice among families (pre-registered rule)
    fam = [(k, v["best"]) for k, v in search.items() if v["best"] is not None]
    k_best, b_best = max(fam, key=lambda kv: (round(kv[1]["loco_f1"], 4), -kv[1]["loco_frac_tier2"]))
    res["chosen"] = dict(key=k_best, params=b_best["params"], loco_f1=b_best["loco_f1"])
    C.log(f"R1 chosen cascade: {k_best} {b_best['params']} LOCO F1={b_best['loco_f1']:.3f}")
    if "--stability" in sys.argv and not kc_only:
        res["rank_stability"] = rank_stability(rk["chosen"])
    res["wall_s"] = tm.lap()
    res["env"] = C.env_info()
    res["note"] = ("SYNTHETIC testbed, development seeds 0-2. Selection on LOCO (attack-train day, out-of-fold) + "
                   "validation day only; test_dev = development test period, reported but not used for choosing.")
    C.save_json(res, C.RESULTS / (OUT.replace(".json", "_kc_partial.json") if kc_only else OUT))
    C.log("R1 T2 analysis done")


if __name__ == "__main__":
    main()
