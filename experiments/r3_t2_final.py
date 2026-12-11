"""Round R3, track T2 - FINAL run on fresh testbed seeds (3-7) with the frozen configurations.

Reads results/FROZEN_CONFIG.json (section "T2"); refuses to run without it.  For each seed:
  1. generates the testbed (tb.get_dataset), Tier 1:
       * original O4 meta window: results/cache/t1_s<seed>.npz (z_meta, w_meta); if missing it is produced with
         the E2 procedure (experiments/e2_tier1.run_seed, unchanged);
       * refined Tier 1 (frozen by track T1): file given by --t1ref (default results/cache/t1r_s<seed>.npz with
         arrays z_ref, w_ref); if absent the refined-T1 variants are skipped and this is logged;
  2. Tier-2 features (unchanged extractor) for the original window and, if available, the refined window;
  3. HGB trained on normal-train + attack-train day (as in E3) for the original and the refined feature sets;
  4. cascades: ORIGINAL = E3 (R* from the O5 criterion, gate q90, argmax); REFINED_T2 = frozen T2 refinements on
     the original Tier 1; REFINED_ALL = frozen T2 refinements on the refined Tier 1; single tier and the gate
     sweep for the accuracy / Tier-2-load trade-off;
  5. per-seed metrics (window F1, three FPR definitions, per-stage recall, Tier-2 load, campaigns, campaigns
     without stage A, FPR during R2) -> results/r3_t2_s<seed>.json.
Aggregation with paired bootstrap CIs: python experiments/r3_t2_final.py --aggregate  -> results/r3_t2.json
Run (only after the freeze and the coordinator's go):  python experiments/r3_t2_final.py --seed 3 --go
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C
C.setup_threads(2)

import numpy as np

import campaign as CA
import evalmetrics as M
import pipeline as P
import testbed as tb
import tier2 as T2

FINAL_SEEDS = (3, 4, 5, 6, 7)
QS = (0, 50, 70, 80, 90, 95, 99)


CONFIG = {"path": None}


def frozen():
    p = CONFIG["path"] or C.RESULTS / "FROZEN_CONFIG.json"
    if not p.exists():
        raise SystemExit("results/FROZEN_CONFIG.json not found: the final run is only allowed after the freeze")
    cfg = C.load_json(p)
    if "T2" not in cfg:
        raise SystemExit("FROZEN_CONFIG.json has no T2 section")
    return cfg["T2"]


def tier1_original(seed):
    p = C.CACHE / f"t1_s{seed}.npz"
    if not p.exists():
        import e2_tier1 as E2
        import tier1 as T1
        E2.run_seed(seed, dict(T1.DEFAULT_CFG))
    z = np.load(p)
    return dict(z=z["z_meta"], w=z["w_meta"])


def tier1_refined(seed, pattern):
    p = Path(pattern.format(seed=seed))
    if not p.is_absolute():
        p = C.ROOT / p
    if not p.exists():
        C.log(f"  refined Tier-1 file {p} not found: refined-T1 variants skipped")
        return None
    z = np.load(p)
    return dict(z=z["z_ref"], w=z["w_ref"])


def thresholds(z, sets):
    zv = P.tier1_window_scores(z, np.arange(sets["val"][0] - 5, sets["val"][-1] + 1))
    return {q: (float(np.percentile(zv, q)) if q > 0 else -1e18) for q in QS}


def features(F, ds, w, poll_version, rank, with_poll):
    sets = {k: np.asarray(F["feats"][k]["steps"]) for k in ("train", "val", "atk", "test")}
    if with_poll and poll_version == 2:
        pc = T2.PollingConformance(ds["tx"], robust=True)
        for k, st in sets.items():
            F["feats"][k]["poll"] = pc.features((st + 1) * tb.STEP, 3 * 0.5 * np.maximum(w[st], 1.0) * tb.STEP)
    return {k: P.assemble_x(F, k, rank=rank, poll=with_poll) for k in sets}, sets


def fit_predict(X, sets, ds, seed):
    ytr = np.concatenate([P.labels(ds, sets["train"]), P.labels(ds, sets["atk"])])
    clf = P.fit_hgb(np.concatenate([X["train"], X["atk"]]), ytr, seed)
    pr = np.zeros((len(sets["test"]), CA.N_CLASSES))
    pr[:, clf.classes_] = clf.predict_proba(X["test"])
    return pr


def cascade(z_test, thr, proba, spec):
    fam = spec["family"]
    if fam in ("base", "single"):
        return CA.cascade_base(z_test, thr[spec.get("q_hi", 90 if fam == "base" else 0)], proba)
    if fam in ("kca", "kcb"):
        return CA.cascade_threat(z_test, thr[spec.get("q_hi", 90)], thr[spec["q_lo"]], proba, spec["tau"],
                                 theta_low=spec.get("theta_low"))
    if fam == "kcc":
        Tm = CA.transition_matrix(spec["eps"], spec["r_skip"], spec["d_s"], spec["d_g"])
        a, s, g, _ = CA.cascade_hmm(z_test, thr[spec.get("q_hi", 90)], thr[spec["q_lo"]], proba, Tm,
                                    gamma=spec["gamma"], theta=spec["theta"])
        return a, s, g
    raise ValueError(fam)


def run_seed(seed, t1ref_pattern, dev_check=False):
    fz = frozen()
    C.seed_all(seed)
    ds = tb.get_dataset(seed)
    tokpack = P.tokenize(ds)
    camps = [c for c in ds["meta"]["campaigns"] if c["split"] == "test"]
    out = dict(seed=seed, variants={}, campaigns=camps)
    t1o = tier1_original(seed)
    t1r = tier1_refined(seed, t1ref_pattern)
    windows = {"orig": t1o}
    if t1r is not None:
        windows["ref"] = t1r
    for wk, t1 in windows.items():
        gvar = "meta" if wk == "orig" else "t1ref"
        t1d = {"w_meta": t1["w"]} if wk == "orig" else {"w_ref": t1["w"]}
        F = P.extend_variant(seed, gvar, ds, tokpack, t1=t1d)
        w = P.t1_window(seed, "meta" if wk == "orig" else "ref", t1d)
        sets = {k: np.asarray(F["feats"][k]["steps"]) for k in ("train", "val", "atk", "test")}
        zt = P.tier1_window_scores(t1["z"], sets["test"])
        thr = thresholds(t1["z"], sets)
        cfgs = {}
        if wk == "orig":                       # E3-style gate file (used by the certification script)
            if not dev_check:
                np.savez_compressed(C.CACHE / f"e3_s{seed}_preds.npz", steps=sets["test"], gate=zt > thr[90])
            cfgs["original"] = dict(rank=int(F["rank_selection"]["r_star"]), poll=False, cascade=fz["original"]["cascade"])
            cfgs["original_single"] = dict(rank=int(F["rank_selection"]["r_star"]), poll=False,
                                           cascade=dict(family="single", q_hi=0))
        tag = "refined_t2" if wk == "orig" else "refined_all"
        rf = fz["refined"]
        cfgs[tag] = dict(rank=rf["rank"], poll=rf["poll"], cascade=rf["cascade"])
        cfgs[tag + "_single"] = dict(rank=rf["rank"], poll=rf["poll"], cascade=dict(family="single", q_hi=0))
        if wk == "orig":                       # pre-registered ablations (secondary): which part of the change helps
            r0 = int(F["rank_selection"]["r_star"])
            cfgs["abl_cascade_only"] = dict(rank=r0, poll=False, cascade=rf["cascade"])
            cfgs["abl_features_only"] = dict(rank=rf["rank"], poll=rf["poll"], cascade=fz["original"]["cascade"])
            if rf["rank"] not in (None, r0):
                cfgs["abl_original_rank"] = dict(rank=r0, poll=rf["poll"], cascade=rf["cascade"])
        probs = {}
        for name, c in cfgs.items():
            key = (c["rank"], c["poll"])
            if key not in probs:
                X, _ = features(F, ds, w, rf.get("poll_version", 2), c["rank"], c["poll"])
                probs[key] = fit_predict(X, sets, ds, seed)
            a, st, g = cascade(zt, thr, probs[key], c["cascade"])
            r = CA.evaluate_segment(ds, sets["test"], a, st, g, camps, w=w)
            r["campaign_rows"] = M.campaign_metrics(camps, (sets["test"] + 1) * tb.STEP, a)["rows"]
            out["variants"][name] = r
            C.log(f"  seed {seed} {name:22s} F1={r['f1']:.3f} FPR={r['fpr']:.4f} FPRout={r['fpr_outside_spans']:.4f} "
                  f"recB={r['recall_stage2']:.3f} T2={r['frac_tier2']:.2f}")
        # gate sweep (trade-off) for the original and the refined features
        for name, c in cfgs.items():
            if name.endswith("_single") or name.startswith("abl_"):
                continue
            sw = []
            for q in QS:
                a, st, g = CA.cascade_base(zt, thr[q], probs[(c["rank"], c["poll"])])
                r = CA.evaluate_segment(ds, sets["test"], a, st, g, camps, w=w)
                sw.append(dict(q=q, f1=r["f1"], fpr=r["fpr"], fpr_outside_spans=r["fpr_outside_spans"],
                               frac_tier2=r["frac_tier2"]))
            out["variants"][name]["gate_sweep"] = sw
    C.save_json(out, (C.CACHE / f"r3_t2_devcheck_s{seed}.json") if dev_check else (C.RESULTS / f"r3_t2_s{seed}.json"))
    return out


def bootstrap_diff(a, b, n=10000, seed=0):
    """Paired bootstrap over units (seeds or campaigns): mean(b - a) and 95 % CI."""
    d = np.asarray(b, float) - np.asarray(a, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    rng = np.random.default_rng(seed)
    bs = rng.choice(d, (n, len(d)), replace=True).mean(1)
    return dict(mean=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=len(d))


def aggregate(seeds):
    per = {s: C.load_json(C.RESULTS / f"r3_t2_s{s}.json") for s in seeds if (C.RESULTS / f"r3_t2_s{s}.json").exists()}
    keys = ["f1", "precision", "recall", "fpr", "fpr_outside_spans", "fpr_clean_support", "fpr_maintenance",
            "recall_stage1", "recall_stage2", "recall_stage3", "recall_stage4", "stage_macro_f1", "frac_tier2",
            "campaign_detection_rate", "campaign_early_rate", "recall_campaigns_without_A"]
    names = sorted({n for s in per for n in per[s]["variants"]})
    summ = {n: {k: dict(zip(("mean", "std"), C.mean_std([per[s]["variants"][n][k] for s in per
                                                          if n in per[s]["variants"]
                                                          and np.isfinite(per[s]["variants"][n].get(k, np.nan))])))
                for k in keys} for n in names}
    paired = {}
    for ref, new in (("original", "refined_t2"), ("original", "refined_all"), ("refined_t2", "refined_all"),
                     ("original_single", "refined_t2_single"), ("original", "abl_cascade_only"),
                     ("original", "abl_features_only"), ("abl_original_rank", "refined_t2"),
                     ("refined_t2_single", "refined_t2")):
        ss = [s for s in per if ref in per[s]["variants"] and new in per[s]["variants"]]
        if not ss:
            continue
        paired[f"{new}_vs_{ref}"] = {k: bootstrap_diff([per[s]["variants"][ref][k] for s in ss],
                                                       [per[s]["variants"][new][k] for s in ss]) for k in keys}
        # campaign-level: detection and delay paired over campaigns
        dr, dd = [], []
        for s in ss:
            ra = {r["cid"]: r for r in per[s]["variants"][ref]["campaign_rows"]}
            for r in per[s]["variants"][new]["campaign_rows"]:
                dr.append((float(ra[r["cid"]]["detected"]), float(r["detected"])))
                if ra[r["cid"]]["detected"] and r["detected"]:
                    dd.append((ra[r["cid"]]["delay_min"], r["delay_min"]))
        paired[f"{new}_vs_{ref}"]["campaign_detected"] = bootstrap_diff(*zip(*dr)) if dr else None
        paired[f"{new}_vs_{ref}"]["campaign_delay_min"] = bootstrap_diff(*zip(*dd)) if dd else None
    C.save_json(dict(seeds=list(per), summary=summ, paired=paired, frozen=frozen(), env=C.env_info(),
                     note="FINAL run on fresh SYNTHETIC testbed seeds; frozen configurations; paired bootstrap "
                          "95 % CIs over seeds (window metrics) and over campaigns (detection, delay)."),
                C.RESULTS / "r3_t2.json")
    C.log("R3 T2 aggregation done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--go", action="store_true", help="confirm that the configuration is frozen and the final run is cleared")
    ap.add_argument("--t1ref", default="results/cache/t1r_s{seed}.npz")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--dev-check", action="store_true",
                    help="code check on a development seed (0-2) with a provisional config; output in results/cache")
    ap.add_argument("--config", default=None, help="config file (default results/FROZEN_CONFIG.json)")
    a = ap.parse_args()
    if a.config:
        CONFIG["path"] = Path(a.config) if Path(a.config).is_absolute() else C.ROOT / a.config
    if a.dev_check:
        assert a.seed in (0, 1, 2), "--dev-check is for development seeds only"
        run_seed(a.seed, a.t1ref, dev_check=True)
        return
    if a.aggregate:
        aggregate(FINAL_SEEDS)
        return
    if not a.go or a.seed not in FINAL_SEEDS:
        raise SystemExit("final run: needs --go and --seed in 3..7")
    frozen()
    run_seed(a.seed, a.t1ref)


if __name__ == "__main__":
    main()
