"""R3 / T1 FINAL: frozen Tier-1 configurations on fresh testbed seeds 3-7 (run once, after the freeze and the
coordinator's go).  Reads the T1 part of results/FROZEN_CONFIG.json and refuses to run without it or without --go.

Per seed:
  1. original Tier 1 = E2 procedure, unchanged (experiments/e2_tier1.run_seed): writes results/cache/t1_s<seed>.npz
     (z_/w_ for meta, nometa, heuristic, fixed25, fixed100, fixed200) - also read by the T2 final run;
     skipped if the file already exists (identical procedure);
  2. frozen T1 variants from the same pretrained encoder: best fixed window, refined O4 (and the primary Tier-1
     configuration if it is neither), trained and scored exactly as during development;
  3. scores calibrated on the validation split (99th percentile threshold); metrics on the test period (FINAL) and
     on the attack-train day; campaign detection and delay;
  4. writes results/cache/t1r_s<seed>.npz (z_ref, w_ref) = PRIMARY Tier-1 configuration (for T2's refined_all) and
     results/cache/t1r_o4_s<seed>.npz (z_ref, w_ref) = refined O4, both on the step grid of t1_s<seed>.npz;
     per-seed metrics -> results/r3_t1_s<seed>.json.
Aggregation (paired bootstrap 95 % CIs over seeds and over campaigns): --aggregate -> results/r3_t1.json
Run:  python experiments/r3_tier1_final.py --seed 3 --go   (seeds 3..7);  then --aggregate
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
import torch

import evalmetrics as M
import testbed as tb
import tier1 as T1
import tier1_meta as TM

FINAL_SEEDS = [3, 4, 5, 6, 7]


def frozen(dev=False):
    fp = C.RESULTS / "FROZEN_CONFIG.json"
    if fp.exists() and "T1" in C.load_json(fp):
        return C.load_json(fp)["T1"]
    if dev and (C.CACHE / "t1_frozen_provisional.json").exists():      # dev-check before the freeze
        return C.load_json(C.CACHE / "t1_frozen_provisional.json")
    raise SystemExit("results/FROZEN_CONFIG.json has no T1 part: the final run is not allowed")


def metrics_all(z, w, thr, ds, sb):
    import r1_tier1_common as RC
    meta = ds["meta"]
    out = {}
    for name in ("atk", "test"):
        lo, hi = sb[name]
        r3 = meta["regimes"].get("r3")
        out[name] = RC.eval_range(z, w, thr, ds["lab_step"], RC.benign_onsets(meta, lo, hi), lo, hi,
                                  r3_step=int(r3 / tb.STEP) if (r3 and name == "test") else None)
    lo, hi = sb["test"]
    camps = [c for c in meta["campaigns"] if c["split"] == "test"]
    steps = np.arange(lo, hi)
    cm = M.campaign_metrics(camps, (steps + 1) * tb.STEP, np.nan_to_num(z[lo:hi], nan=-1e9) > thr)
    out["test"]["campaign_detection_rate"] = cm["detection_rate"]
    out["test"]["campaign_mean_delay_min"] = cm["mean_delay_min"]
    out["test"]["campaign_rows"] = cm["rows"]
    out["thr99"] = float(thr)
    return out


def run_seed(seed, fz, dev_check=False):
    import e2_tier1 as E2
    import r2_tier1_variants as R2          # full variant table (R1 + R2 specs)
    R1 = R2.R1
    cfg = dict(T1.DEFAULT_CFG)
    p_orig = C.CACHE / f"t1_s{seed}.npz"
    if not p_orig.exists():
        C.log(f"seed {seed}: original Tier 1 (E2 procedure)")
        E2.run_seed(seed, cfg)
    ds, X, Xs, sb, st = E2.prepare(seed)
    S = T1.Stream(Xs, cfg["lh"])
    enc0 = T1.Encoder(Xs.shape[1], cfg["hidden"])
    enc0.load_state_dict(torch.load(str(C.CACHE / f"t1_s{seed}_pretrained_enc.pt")))
    us = tuple(C.load_json(C.CACHE / f"t1_s{seed}_prep.json")["u_stats"])
    res = dict(seed=seed, variants={})
    orig = np.load(p_orig)
    for v in ("meta", "nometa", "heuristic", "fixed25", "fixed100", "fixed200"):
        thr = C.load_json(C.CACHE / f"t1_s{seed}_{v}.json")["thr"]
        thr = float(thr["99"] if "99" in thr else thr[99])
        res["variants"][v] = metrics_all(orig[f"z_{v}"], orig[f"w_{v}"], thr, ds, sb)
    todo = []
    for v in [fz["best_fixed_on_val"], fz["refined_o4"]["variant"], fz["primary_tier1"]["variant"]] + \
            fz.get("extra_final_variants", []):
        if v not in todo and v not in res["variants"]:
            todo.append(v)
    zw = {}
    for v in todo:
        tm = C.Timer()
        if v.startswith("fixed"):
            enc, rule = T1.train_variant("fixed", enc0, S, sb["train"], cfg, seed, w_fixed=float(v[5:]), passes=3,
                                         u_stats=us, log=C.log)
            out = T1.score_variant(enc, rule, S, (0, S.N))
        elif v.startswith("T1-e"):
            raise SystemExit("T1-e needs the Tier-2 threat of the final seeds; not part of this run")
        else:
            if R1.SPEC[v].get("mu") is None and v in ("acd", "ad", "cd"):
                R1.SPEC[v]["mu"] = float(fz["refined_o4"]["mu_star"])
            fa_base = None
            if R1.SPEC[v].get("mu") is not None:
                cal0 = TM.fit_zfn(enc0, S, sb["val"], cfg, w=50.0)
                c1, c2, tau = TM.fa_constants(enc0, S, sb["train"], cfg, cal0, w=50.0)
                fa_base = dict(zfn=TM.ZFn(cal0), tau=tau, c1=c1, c2=c2)
            enc, pol, _ = R1.train_new(v, enc0, S, Xs, sb, st, cfg, seed, us, fa_base)
            out = TM.score_policy(enc, S, (0, S.N), pol, cfg, us, P=16)
            torch.save(pol.state_dict(), C.CACHE / f"r3t1_s{seed}_{v}_pol.pt")
        torch.save(enc.state_dict(), C.CACHE / f"r3t1_s{seed}_{v}_enc.pt")
        cal = T1.ScoreCalibrator().fit(out["err"][sb["val"][0]:sb["val"][1]])
        z = cal.score(out["err"]).astype(np.float32)
        zw[v] = (z, out["w"].astype(np.float32))
        res["variants"][v] = metrics_all(z, out["w"], cal.thr[99], ds, sb)
        res["variants"][v]["t_s"] = tm.lap()
        t = res["variants"][v]["test"]
        C.log(f"seed {seed} {v}: FINAL test AUROC={t['auroc']:.3f} AUPRC={t['auprc']:.3f} FPR={t['fpr']:.3f} "
              f"campaigns {t['campaign_detection_rate']:.2f}")
    prim, ref = fz["primary_tier1"]["variant"], fz["refined_o4"]["variant"]
    for name, v in (("t1r", prim), ("t1r_o4", ref)):
        z, w = zw[v] if v in zw else (orig[f"z_{v}"], orig[f"w_{v}"])
        assert len(z) == len(orig["z_meta"])
        np.savez_compressed(C.CACHE / (f"{name}_s{seed}_devcheck.npz" if dev_check else f"{name}_s{seed}.npz"),
                            z_ref=z, w_ref=w)
    res["primary"], res["refined_o4"] = prim, ref
    C.save_json(res, (C.CACHE / f"r3_t1_devcheck_s{seed}.json") if dev_check else (C.RESULTS / f"r3_t1_s{seed}.json"))


def bootstrap_diff(a, b, n=10000, seed=0):
    d = np.asarray(b, float) - np.asarray(a, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    bs = np.random.default_rng(seed).choice(d, (n, len(d)), replace=True).mean(1)
    return dict(mean=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=len(d))


def aggregate(seeds, fz):
    per = {s: C.load_json(C.RESULTS / f"r3_t1_s{s}.json") for s in seeds if (C.RESULTS / f"r3_t1_s{s}.json").exists()}
    ss = list(per)
    keys = ["auroc", "auprc", "f1", "fpr", "fpr_drift", "fpr_post_r3", "auroc_stage1", "auroc_stage2",
            "auroc_stage3", "auroc_stage4", "campaign_detection_rate", "campaign_mean_delay_min", "w_mean", "w_std"]
    variants = list(per[ss[0]]["variants"])
    summ = {}
    for v in variants:
        summ[v] = {}
        for k in keys:
            vals = [per[s]["variants"][v]["test"].get(k) for s in ss]
            if all(isinstance(x, (int, float)) for x in vals):
                m, sd = C.mean_std(vals)
                summ[v][k] = dict(mean=m, std=sd, per_seed=vals)
    prim, ref, bf = fz["primary_tier1"]["variant"], fz["refined_o4"]["variant"], fz["best_fixed_on_val"]
    pairs = [(ref, "meta"), (ref, "heuristic"), (ref, bf), (bf, "meta"), (bf, "heuristic"), ("heuristic", "meta")]
    if prim not in (bf, ref):
        pairs += [(prim, bf), (prim, "meta"), (prim, "heuristic")]
    paired = {}
    for new, old in pairs:
        if new not in variants or old not in variants:
            continue
        pk = f"{new}_vs_{old}"
        paired[pk] = {k: bootstrap_diff([per[s]["variants"][old]["test"][k] for s in ss],
                                        [per[s]["variants"][new]["test"][k] for s in ss]) for k in
                      ("auroc", "auprc", "f1", "fpr", "fpr_drift")}
        dr, dd = [], []
        for s in ss:
            ra = {r["cid"]: r for r in per[s]["variants"][old]["test"]["campaign_rows"]}
            for r in per[s]["variants"][new]["test"]["campaign_rows"]:
                dr.append((float(ra[r["cid"]]["detected"]), float(r["detected"])))
                if ra[r["cid"]]["detected"] and r["detected"]:
                    dd.append((ra[r["cid"]]["delay_min"], r["delay_min"]))
        paired[pk]["campaign_detected"] = bootstrap_diff(*zip(*dr)) if dr else None
        paired[pk]["campaign_delay_min"] = bootstrap_diff(*zip(*dd)) if dd else None
    C.save_json(dict(seeds=ss, primary=prim, refined_o4=ref, best_fixed=bf, summary=summ, paired=paired,
                     env=C.env_info(),
                     note="FINAL run on fresh SYNTHETIC testbed seeds 3-7 with the frozen T1 configurations; test "
                          "period metrics; paired bootstrap 95 % CIs over seeds (window metrics) and over campaigns "
                          "(detection, delay)."), C.RESULTS / "r3_t1.json")
    C.log("R3 T1 aggregation done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--dev-check", type=int, default=None,
                    help="run the final procedure on a development seed (0-2) to check that it reproduces R2")
    a = ap.parse_args()
    fz = frozen(dev=a.dev_check is not None)
    if a.aggregate:
        aggregate(FINAL_SEEDS, fz)
        return
    if a.dev_check is not None:
        assert a.dev_check in (0, 1, 2)
        run_seed(a.dev_check, fz, dev_check=True)
        return
    if a.seed not in FINAL_SEEDS or not a.go:
        raise SystemExit("final run: --seed in 3..7 and --go (only after the coordinator's go)")
    run_seed(a.seed, fz)
    C.log(f"r3_tier1_final seed {a.seed} done")


if __name__ == "__main__":
    main()
