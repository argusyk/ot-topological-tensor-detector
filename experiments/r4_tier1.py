"""R4 / T1: sealed benign stress test R4 (coordinator; specification _coordinator/R4_spec.md, implementation
_coordinator/r4/IMPLEMENTATION.md). EVALUATION ONLY, one run, after the final T1 run; no frozen choice changes.

The R4 datasets data/testbed_s<s>_r4.npz (seeds 3-7) are built by src/testbed_r4.py, a separate copy; the frozen
src/testbed.py is untouched. They are identical to the standard datasets before t4 = 102.5 h (test day 4, 06:30).
From t4 to the end of the record there are three benign changes, all labelled normal: a network path change, a
new benign historian client, and three in-range set-point writes.

Per seed (no retraining, no new choice):
  1. Dataset loading is redirected to testbed_r4.get_dataset(seed, r4=True) at run time: E2.prepare runs with
     testbed.get_dataset patched. Checks against the standard run:
       - the dataset sha256 matches the coordinator's table;
       - features before t4, labels, splits, regimes and campaigns are identical;
       - the standardiser is identical.
  2. The ALREADY TRAINED final models are loaded:
       - the six E2 variants (results/cache/t1_s<s>_<v>_enc/pol.pt);
       - fixed 2, fixed 10 and a + c (r3t1_s<s>_<v>_enc/pol.pt).
     Calibrators are refit on the validation split. Its data are identical, and the refit is checked against the
     frozen calibrator or threshold. Alarms use the frozen 99th-percentile thresholds.
  3. Check: the scores before t4 equal the saved standard scores. Score index k is the error of predicting
     X[k + 1], so the first score that sees R4 data is index t4_step - 1. The check covers [0, t4_step - 1), and
     the R4 window on the score grid is [t4_step - 1, end of the test period).
  4. Metrics with and without R4, paired by seed:
       - the standard scores are the saved final streams;
       - fixed 10 has no saved stream, so it is re-scored on the standard dataset with the same model and checked
         against results/r3_t1_s<s>.json.
Outputs:
  - results/cache/t1_s<s>_r4.npz: z_/w_ of the six E2 variants, same format as t1_s<s>.npz;
  - t1r_s<s>_r4.npz: primary, fixed w = 2;
  - t1r_o4_s<s>_r4.npz: refined O4, a + c;
  - r4t1_s<s>_fixed10.npz;
  - results/r4_t1_s<s>.json;
  - with --aggregate: results/r4_t1.json (paired bootstrap 95 % CIs over seeds).
Run:  python experiments/r4_tier1.py --seeds 3 4 5 6 7 ; python experiments/r4_tier1.py --aggregate
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C
C.setup_threads(2)

import numpy as np
import torch

import campaign as CA
import testbed as tb
import testbed_r4 as tb4
import tier1 as T1
import tier1_meta as TM

SEEDS = [3, 4, 5, 6, 7]
E2V = ["meta", "nometa", "heuristic", "fixed25", "fixed100", "fixed200"]
R3V = ["fixed2", "fixed10", "ac"]
ORDER = ["meta", "heuristic", "fixed2", "fixed10", "ac", "nometa", "fixed25", "fixed100", "fixed200"]
# sha256 of data/testbed_s<s>_r4.npz from _coordinator/r4/IMPLEMENTATION.md
R4_SHA = {3: "5d05d17e1ff03ae890452c93ec6c037bd11a938178659e70a538f2b180e47595",
          4: "aeb7002f52fb811c0aea86ad4ad77212234d0e950343a6465048221882b1dcdb",
          5: "260fcf458f3f04e87b349dbdcc40d623be39751eb9378085b45f9ad90f358c2e",
          6: "c90768d95737e4b27ec949f367e576a1a866455f284a20a8fcd83319c9571e1d",
          7: "8c521f8f044d6bec2953ba1a663085d606901c1491c66df70933129acd37f8b7"}
WIN_KEYS = ["fpr_r4win", "fpr_r4win_outside_maint", "fpr_r4win_maint", "fpr_pre_r4", "recall_r4win",
            "recall_r4win_stage1", "recall_r4win_stage2", "recall_r4win_stage3", "recall_r4win_stage4", "w_r4win"]
TEST_KEYS = ["auroc", "auprc", "f1", "precision", "recall", "fpr", "fpr_drift", "fpr_post_r3", "recall_stage1",
             "recall_stage2", "recall_stage3", "recall_stage4", "auroc_stage1", "auroc_stage2", "auroc_stage3",
             "auroc_stage4", "campaign_detection_rate", "campaign_mean_delay_min"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def prepare_r4(seed):
    import e2_tier1 as E2
    orig = tb.get_dataset
    tb.get_dataset = lambda s, *a, **k: tb4.get_dataset(s, r4=True)
    try:
        return E2.prepare(seed)
    finally:
        tb.get_dataset = orig


def maxdiff(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return float("inf")
    both = np.isnan(a) & np.isnan(b)
    if (np.isnan(a) ^ np.isnan(b)).any():
        return float("inf")
    d = np.abs(a - b)[~both]
    return float(d.max()) if d.size else 0.0


def score(seed, v, S, cfg, us, d):
    import e2_tier1 as E2
    if v in E2V:
        enc, rule = E2.load_models(seed, v, d, cfg)
        return T1.score_variant(enc, rule, S, (0, S.N))
    enc = T1.Encoder(d, cfg["hidden"])
    enc.load_state_dict(torch.load(str(C.CACHE / f"r3t1_s{seed}_{v}_enc.pt")))
    if v.startswith("fixed"):
        rule = T1.WindowRule("fixed", cfg, None, w_fixed=float(v[5:]))
        rule.u_stats = us
        return T1.score_variant(enc, rule, S, (0, S.N))
    import r2_tier1_variants as R2
    pol = R2.R1.make_policy(R2.R1.SPEC[v], cfg, seed)[0]
    pol.load_state_dict(torch.load(str(C.CACHE / f"r3t1_s{seed}_{v}_pol.pt")))
    return TM.score_policy(enc, S, (0, S.N), pol, cfg, us, P=16)


def window_metrics(z, w, thr, ds, sb, t4s):
    lo, hi = sb["test"]
    y = ds["lab_step"]
    al = np.nan_to_num(z, nan=-1e9) > thr
    steps = np.arange(t4s, hi)
    yw, aw = y[t4s:hi], al[t4s:hi]
    norm = yw == 0
    mm = CA.maintenance_mask(ds, steps)
    out = dict(fpr_r4win=float(aw[norm].mean()),
               fpr_r4win_outside_maint=float(aw[norm & ~mm].mean()),
               fpr_r4win_maint=float(aw[norm & mm].mean()) if (norm & mm).any() else float("nan"),
               fpr_pre_r4=float(al[lo:t4s][y[lo:t4s] == 0].mean()),
               recall_r4win=float(aw[yw > 0].mean()) if (yw > 0).any() else float("nan"),
               n_normal_r4win=int(norm.sum()), n_attack_r4win=int((yw > 0).sum()), n_maint_r4win=int((norm & mm).sum()),
               w_r4win=float(np.nanmean(w[t4s:hi])) if w is not None else float("nan"))
    for s in (1, 2, 3, 4):
        m = yw == s
        out[f"recall_r4win_stage{s}"] = float(aw[m].mean()) if m.any() else float("nan")
    return out


def r4_campaign_rows(rows, camps, t4):
    start = {c["cid"]: min(s[1] for s in c["stages"]) for c in camps}
    return [r for r in rows if start[r["cid"]] >= t4]


def run_seed(seed):
    import e2_tier1 as E2
    import r3_tier1_final as R3
    cfg = dict(T1.DEFAULT_CFG)
    p4 = Path(tb4.__file__).resolve().parents[1] / "data" / f"testbed_s{seed}_r4.npz"
    chk = dict(r4_dataset_sha256=sha256(p4))
    chk["r4_dataset_sha_ok"] = chk["r4_dataset_sha256"] == R4_SHA[seed]
    if not chk["r4_dataset_sha_ok"]:
        raise SystemExit(f"seed {seed}: R4 dataset hash differs from the coordinator's table")
    ds0, X0, Xs0, sb0, st0 = E2.prepare(seed)
    ds4, X4, Xs4, sb4, st4 = prepare_r4(seed)
    t4 = float(ds4["meta"]["regimes"]["r4"])
    t4s = int(np.ceil(t4 / tb.STEP))
    first_diff = np.flatnonzero(~np.all((X0 == X4) | (np.isnan(X0) & np.isnan(X4)), 1)) if X0.shape == X4.shape else [0]
    if len(first_diff) and first_diff[0] == t4s - 1:                # boundary step that contains t4 itself
        t4s = int(first_diff[0])
    chk.update(t4_h=t4 / 3600, t4_step=t4s, splits_equal=sb0 == sb4, shape_equal=X0.shape == X4.shape,
               first_feature_diff_step=int(first_diff[0]) if len(first_diff) else None,
               features_equal_before_t4=bool(len(first_diff) == 0 or first_diff[0] >= t4s),
               labels_equal=bool(np.array_equal(ds0["lab_step"], ds4["lab_step"])),
               regimes_r1_r2_r3_equal=all(ds0["meta"]["regimes"][k] == ds4["meta"]["regimes"][k] for k in ("r1", "r2", "r3")),
               campaigns_equal=ds0["meta"]["campaigns"] == ds4["meta"]["campaigns"],
               standardiser_equal=bool(np.array_equal(st0.mu, st4.mu) and np.array_equal(st0.sd, st4.sd)))
    for k in ("splits_equal", "shape_equal", "features_equal_before_t4", "labels_equal", "regimes_r1_r2_r3_equal",
              "campaigns_equal", "standardiser_equal"):
        if not chk[k]:
            raise SystemExit(f"seed {seed}: check {k} failed: {chk}")
    # score index k is the error of predicting X[k + 1] (Stream.batch), so the first score whose input contains R4
    # data is t4s - 1; the R4 window on the score grid is [t4s - 1, end of test) and the check runs on [0, t4s - 1)
    zs = t4s - 1
    chk["first_r4_score_index"] = zs
    C.log(f"seed {seed}: R4 data checks passed (t4 = {t4 / 3600:.1f} h = step {t4s}; first changed feature step "
          f"{chk['first_feature_diff_step']})")
    Xs4 = st0.transform(X4)                                         # frozen standardiser (identical anyway)
    S4 = T1.Stream(Xs4, cfg["lh"])
    d = Xs4.shape[1]
    us = tuple(C.load_json(C.CACHE / f"t1_s{seed}_prep.json")["u_stats"])
    r3 = C.load_json(C.RESULTS / f"r3_t1_s{seed}.json")["variants"]
    orig = np.load(C.CACHE / f"t1_s{seed}.npz")
    std = {v: (orig[f"z_{v}"], orig[f"w_{v}"]) for v in E2V}
    for name, v in (("t1r", "fixed2"), ("t1r_o4", "ac")):
        o = np.load(C.CACHE / f"{name}_s{seed}.npz")
        std[v] = (o["z_ref"], o["w_ref"])
    res = dict(seed=seed, checks=chk, variants={})
    zw4 = {}
    sb = sb0
    va, vb = sb["val"]
    for v in E2V + R3V:
        tm = C.Timer()
        out = score(seed, v, S4, cfg, us, d)
        cal = T1.ScoreCalibrator().fit(out["err"][va:vb])
        if v in E2V:
            info = C.load_json(C.CACHE / f"t1_s{seed}_{v}.json")
            thr = float(info["thr"]["99"])
            cchk = dict(thr_diff=abs(cal.thr[99] - thr), med_diff=abs(float(cal.med) - info["med"]),
                        mad_diff=abs(float(cal.mad) - info["mad"]),
                        scale_diff=float(np.max(np.abs(np.asarray(cal.scale, float) - np.asarray(info["scale"])))))
        else:
            thr = float(r3[v]["thr99"])
            cchk = dict(thr_diff=abs(cal.thr[99] - thr))
        z = cal.score(out["err"]).astype(np.float32)
        w = np.asarray(out["w"], np.float32)
        if v == "fixed10":                                          # standard stream not saved: re-score it
            S0 = T1.Stream(Xs0, cfg["lh"])
            o0 = score(seed, v, S0, cfg, us, d)
            cal0 = T1.ScoreCalibrator().fit(o0["err"][va:vb])
            std[v] = (cal0.score(o0["err"]).astype(np.float32), np.asarray(o0["w"], np.float32))
            m0 = R3.metrics_all(std[v][0], std[v][1], thr, ds0, sb)["test"]
            cchk["std_rescore_vs_r3_json"] = max(abs(m0[k] - r3[v]["test"][k]) for k in ("auroc", "auprc", "fpr", "f1"))
            np.savez_compressed(C.CACHE / f"r4t1_s{seed}_fixed10.npz", z_r4=z, w_r4=w, z_std=std[v][0], w_std=std[v][1])
        cchk["z_maxdiff_before_t4"] = maxdiff(z[:zs], std[v][0][:zs])
        cchk["w_maxdiff_before_t4"] = maxdiff(w[:zs], std[v][1][:zs])
        if cchk["z_maxdiff_before_t4"] > 1e-4 or cchk["thr_diff"] > 1e-6:
            raise SystemExit(f"seed {seed} {v}: R4 scores differ from the standard run before t4: {cchk}")
        zw4[v] = (z, w)
        rv = dict(checks=cchk, thr99=thr)
        for cond, (zz, ww, dd) in (("std", (std[v][0], std[v][1], ds0)), ("r4", (z, w, ds4))):
            m = R3.metrics_all(zz, ww, thr, dd, sb)["test"]
            m.update(window_metrics(zz, ww, thr, dd, sb, zs))
            camps = [c for c in dd["meta"]["campaigns"] if c["split"] == "test"]
            rows = r4_campaign_rows(m["campaign_rows"], camps, t4)
            m["r4win_campaign_rows"] = rows
            m["r4win_campaigns_detected"] = int(sum(r["detected"] for r in rows))
            m["r4win_campaigns_n"] = len(rows)
            rv[cond] = m
        res["variants"][v] = rv
        C.log(f"seed {seed} {v}: FPR in R4 window std {rv['std']['fpr_r4win']:.4f} -> R4 {rv['r4']['fpr_r4win']:.4f} | "
              f"test FPR {rv['std']['fpr']:.4f} -> {rv['r4']['fpr']:.4f} AUPRC {rv['std']['auprc']:.3f} -> "
              f"{rv['r4']['auprc']:.3f} | check z<t4 {cchk['z_maxdiff_before_t4']:.1e} ({tm.lap():.0f} s)")
    np.savez_compressed(C.CACHE / f"t1_s{seed}_r4.npz",
                        **{f"z_{v}": zw4[v][0] for v in E2V}, **{f"w_{v}": zw4[v][1] for v in E2V})
    for name, v in (("t1r", "fixed2"), ("t1r_o4", "ac")):
        assert len(zw4[v][0]) == len(orig["z_meta"])
        np.savez_compressed(C.CACHE / f"{name}_s{seed}_r4.npz", z_ref=zw4[v][0], w_ref=zw4[v][1])
    C.save_json(res, C.RESULTS / f"r4_t1_s{seed}.json")
    C.log(f"r4_tier1 seed {seed} done")


def boot(a, b, n=10000, seed=0):
    d = np.asarray(b, float) - np.asarray(a, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    bs = np.random.default_rng(seed).choice(d, (n, len(d)), replace=True).mean(1)
    return dict(mean=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=len(d))


def aggregate(seeds):
    per = {s: C.load_json(C.RESULTS / f"r4_t1_s{s}.json") for s in seeds}
    keys = TEST_KEYS + WIN_KEYS
    summ, paired = {}, {}
    for v in ORDER:
        summ[v], paired[v] = {}, {}
        for k in keys:
            a = [per[s]["variants"][v]["std"].get(k, float("nan")) for s in seeds]
            b = [per[s]["variants"][v]["r4"].get(k, float("nan")) for s in seeds]
            fa, fb = np.asarray(a, float), np.asarray(b, float)
            summ[v][k] = dict(std=float(np.nanmean(fa)), r4=float(np.nanmean(fb)), std_per_seed=a, r4_per_seed=b)
            paired[v][k] = boot(a, b)
        dr = [(r0["detected"], r1["detected"]) for s in seeds
              for r0, r1 in zip(per[s]["variants"][v]["std"]["r4win_campaign_rows"],
                                per[s]["variants"][v]["r4"]["r4win_campaign_rows"])]
        dd = [(r0["delay_min"], r1["delay_min"]) for s in seeds
              for r0, r1 in zip(per[s]["variants"][v]["std"]["r4win_campaign_rows"],
                                per[s]["variants"][v]["r4"]["r4win_campaign_rows"])
              if r0["detected"] and r1["detected"]]
        summ[v]["r4win_campaigns"] = dict(n=len(dr), detected_std=sum(a for a, _ in dr), detected_r4=sum(b for _, b in dr),
                                          mean_delay_std=float(np.mean([a for a, _ in dd])) if dd else float("nan"),
                                          mean_delay_r4=float(np.mean([b for _, b in dd])) if dd else float("nan"))
        paired[v]["r4win_campaign_delay_min"] = boot(*zip(*dd)) if dd else None
    # between-variant: R4 effect on the FPR in the R4 window, a + c and the original O4 against the primary
    eff = lambda v: [per[s]["variants"][v]["r4"]["fpr_r4win"] - per[s]["variants"][v]["std"]["fpr_r4win"] for s in seeds]
    cross = {f"{b}_vs_{a}": boot(eff(a), eff(b)) for a, b in
             [("fixed2", "ac"), ("fixed2", "meta"), ("fixed2", "heuristic"), ("heuristic", "ac"), ("meta", "ac")]}
    checks = {s: dict(per[s]["checks"], max_z_diff_before_t4=max(per[s]["variants"][v]["checks"]["z_maxdiff_before_t4"]
                                                                  for v in ORDER),
                      fixed10_std_rescore_vs_r3=per[s]["variants"]["fixed10"]["checks"]["std_rescore_vs_r3_json"])
              for s in seeds}
    C.save_json(dict(seeds=seeds, summary=summ, paired_r4_minus_std=paired, r4_effect_between_variants=cross,
                     checks=checks,
                     note="Sealed benign stress test R4 (coordinator). Frozen final Tier-1 models of seeds 3-7, no "
                          "retraining, frozen thresholds; 'std' = standard final run, 'r4' = R4 dataset; paired over "
                          "seeds; R4 window = [t4 = 102.5 h, end of test period). All R4 traffic is labelled normal."),
                C.RESULTS / "r4_t1.json")
    for v in ORDER:
        S = summ[v]
        C.log(f"{v:10s} FPR R4win {S['fpr_r4win']['std']:.4f} -> {S['fpr_r4win']['r4']:.4f} | FPR {S['fpr']['std']:.4f} -> "
              f"{S['fpr']['r4']:.4f} | AUPRC {S['auprc']['std']:.3f} -> {S['auprc']['r4']:.3f} | AUROC "
              f"{S['auroc']['std']:.3f} -> {S['auroc']['r4']:.3f} | F1 {S['f1']['std']:.3f} -> {S['f1']['r4']:.3f}")
    C.log("r4_tier1 aggregation done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if not (C.RESULTS / "FROZEN_CONFIG.json").exists() or "T1" not in C.load_json(C.RESULTS / "FROZEN_CONFIG.json"):
        raise SystemExit("R4 is evaluated only after the freeze")
    if a.aggregate:
        aggregate(a.seeds)
        return
    for s in a.seeds:
        if s not in SEEDS:
            raise SystemExit("R4 exists only for the final seeds 3-7")
        run_seed(s)


if __name__ == "__main__":
    main()
