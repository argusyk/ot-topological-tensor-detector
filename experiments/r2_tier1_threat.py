"""R2 / T1-e: risk-coupled Tier-1 window (synthetic testbed, development seeds 0-2 only).

Added after R1 on the coordinator's request; pre-registered in results/ROUNDS_T1.md, section 2.4.
The threat level T(t) per Tier-1 step comes from Tier 2 (file results/r2_threat_seed<s>.npz written by the T2
agent: keys t_step, threat_val (attack-train day, out-of-fold LOCO, causal), threat_devtest (dev-test period,
causal)).  While the threat is on (hysteresis theta_on / theta_on/2) the scoring window is held at w_hi; otherwise
the base rule is used (src/tier1_meta.threat_gate / threat_coupled).  Bases: the best fixed window after R2 phase 1
(e_fix) and a + c from R1 (e_ac); both use their own fine-tuned encoders from the R1/R2 caches.
Steps:
  --prep       score each base and the same encoder at w_hi in {100, 200}; caches error streams
               (results/cache/r2t1_s<seed>_thr_<base>.npz); needs no threat file
  (default)    evaluate the grid theta_on x w_hi for every seed -> results/cache/r2t1_s<seed>_threat.json
  --aggregate  choose one setting per base on validation (mean AUPRC), paired decisions -> results/r2_tier1_threat.json
Run:  python experiments/r2_tier1_threat.py --prep --seeds 0 1 2 [--fixed-base fixed10]
      python experiments/r2_tier1_threat.py --seeds 0 1 2;  python experiments/r2_tier1_threat.py --aggregate
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_tier1_common as RC  # noqa: E402
import r1_tier1_variants as R1  # noqa: E402
import d2common as C

import numpy as np
import torch

import tier1 as T1
import tier1_meta as TM

THETAS = [0.25, 0.5, 0.75]
W_HI = [100.0, 200.0]


def best_fixed_base():
    p = C.RESULTS / "r2_tier1_variants.json"
    if p.exists():
        return C.load_json(p)["best_fixed_on_val"]
    return C.load_json(C.RESULTS / "r1_tier1_variants.json")["best_fixed_on_val"]


def base_path(seed, v):
    for rnd in ("r2", "r1"):
        p = C.CACHE / f"{rnd}t1_s{seed}_{v}"
        if Path(str(p) + "_enc.pt").exists():
            return p
    raise FileNotFoundError(f"no cached encoder for seed {seed} variant {v}")


def prep(seed, bases, cfg):
    ds, Xs, sb, st = RC.prepare(seed)
    S = T1.Stream(Xs, cfg["lh"])
    _, us = RC.pretrained(seed, S, sb, cfg, Xs.shape[1])
    for v in bases:
        if (C.CACHE / f"r2t1_s{seed}_thr_{v}.npz").exists():
            C.log(f"seed {seed} base {v}: cached error streams found, skipped")
            continue
        p = base_path(seed, v)
        enc = T1.Encoder(Xs.shape[1], cfg["hidden"])
        enc.load_state_dict(torch.load(str(p) + "_enc.pt"))
        enc.eval()
        if v.startswith("fixed"):
            out = T1.score_variant(enc, T1.WindowRule("fixed", cfg, w_fixed=float(v[5:])), S, (0, S.N))
        else:
            pol, _ = R1.make_policy(R1.SPEC[v], cfg, seed)
            pol.load_state_dict(torch.load(str(p) + "_pol.pt"))
            out = TM.score_policy(enc, S, (0, S.N), pol, cfg, us, P=16)
        # check against the cached run of the same variant
        z, _, m = RC.evaluate_scores(out["err"], out["w"], ds, sb)
        ref = C.load_json(str(p) + ".json")
        C.log(f"seed {seed} base {v}: atk AUPRC {m['atk']['auprc']:.4f} (cached {ref['atk']['auprc']:.4f})")
        hi = {}
        for wh in W_HI:
            o = T1.score_variant(enc, T1.WindowRule("fixed", cfg, w_fixed=wh), S, (0, S.N))
            hi[f"err_hi{int(wh)}"] = o["err"].astype(np.float32)
        np.savez_compressed(C.CACHE / f"r2t1_s{seed}_thr_{v}.npz", err=out["err"].astype(np.float32),
                            w=out["w"].astype(np.float32), **hi)


def load_threat(seed, sb, N):
    """Threat level per Tier-1 step over the whole stream: T2's arrays on the attack-train day and the dev-test
    period, 0 elsewhere (incl. the validation split, see ROUNDS_T1.md 2.4 caveat i)."""
    d = np.load(C.RESULTS / f"r2_threat_seed{seed}.npz", allow_pickle=False)
    t = np.asarray(d["t_step"]).astype(int)
    tv, td = np.asarray(d["threat_val"], float), np.asarray(d["threat_devtest"], float)
    T = np.zeros(N)
    if "t_step_val" in d.files and "t_step_devtest" in d.files:   # explicit per-split step indices
        T[:] = np.nan
        T[np.asarray(d["t_step_val"]).astype(int)] = tv
        T[np.asarray(d["t_step_devtest"]).astype(int)] = td
        out = np.ones(N, bool)
        for k in ("atk", "test"):
            out[sb[k][0]:sb[k][1]] = False
        T[out] = 0.0                                      # validation split etc.: T = 0 (caveat i)
    elif len(t) == len(tv) == len(td):                    # full-length arrays aligned at t_step
        a = np.full(N, np.nan)
        b = np.full(N, np.nan)
        a[t], b[t] = tv, td
        lo, hi = sb["atk"]
        T[lo:hi] = a[lo:hi]
        lo, hi = sb["test"]
        T[lo:hi] = b[lo:hi]
    elif len(t) == len(tv) + len(td):                     # t_step = [steps of threat_val, steps of threat_devtest]
        T[t[:len(tv)]] = tv
        T[t[len(tv):]] = td
    else:
        raise ValueError(f"unexpected threat file layout: t_step {len(t)}, val {len(tv)}, devtest {len(td)}")
    cov = {k: float(np.isfinite(T[sb[k][0]:sb[k][1]]).mean()) for k in ("atk", "test")}
    T = np.nan_to_num(T, nan=0.0)
    if np.nanmin(T) < 0 or np.nanmax(T) > 1 + 1e-9:
        raise ValueError("threat level outside [0, 1]")
    return T, cov


def evaluate(seed, bases, cfg):
    ds, Xs, sb, st = RC.prepare(seed)
    N = Xs.shape[0]
    T, cov = load_threat(seed, sb, N)
    lab = ds["lab_step"]
    res = dict(seed=seed, coverage=cov, runs={})
    for v in bases:
        f = np.load(C.CACHE / f"r2t1_s{seed}_thr_{v}.npz")
        z, _, m0 = RC.evaluate_scores(f["err"], f["w"], ds, sb)
        res["runs"][f"{v}|base"] = m0
        for wh in W_HI:
            for th in THETAS:
                on = TM.threat_gate(T, th)
                err, w = TM.threat_coupled(f["err"], f["w"], f[f"err_hi{int(wh)}"], wh, on)
                _, _, m = RC.evaluate_scores(err, w, ds, sb)
                for k in ("atk", "test"):
                    lo, hi = sb[k]
                    y = lab[lo:hi] > 0
                    m[k]["share_on_normal"] = float(on[lo:hi][~y].mean())
                    m[k]["share_on_attack"] = float(on[lo:hi][y].mean()) if y.any() else None
                res["runs"][f"{v}|th{th}|w{int(wh)}"] = m
                a = m["atk"]
                C.log(f"seed {seed} {v} th={th} w_hi={wh:.0f}: VAL AUROC={a['auroc']:.3f} AUPRC={a['auprc']:.3f} "
                      f"FPR={a['fpr']:.3f} on(normal)={a['share_on_normal']:.3f} on(attack)={a['share_on_attack']:.3f}"
                      f" | dev-test AUPRC={m['test']['auprc']:.3f} FPR={m['test']['fpr']:.3f}")
    C.save_json(res, C.CACHE / f"r2t1_s{seed}_threat.json")


def aggregate(seeds, bases):
    per = {s: C.load_json(C.CACHE / f"r2t1_s{s}_threat.json") for s in seeds}

    def met(s, key, split="atk"):
        return per[s]["runs"][key][split]

    def paired(key, ref):
        out = {}
        for k in ("auprc", "auroc", "fpr"):
            d = [met(s, key)[k] - met(s, ref)[k] for s in seeds]
            out[k] = dict(mean=float(np.mean(d)), per_seed=d, n_pos=int(sum(x > 0 for x in d)))
        out["helps"] = bool(out["auprc"]["mean"] > 0 and out["auprc"]["n_pos"] >= 2 and out["auroc"]["mean"] >= -0.01
                            and out["fpr"]["mean"] <= 0.01)
        return out

    keys = list(per[seeds[0]]["runs"].keys())
    summ = {}
    for key in keys:
        summ[key] = {}
        for split in ("atk", "test"):
            summ[key][split] = {}
            for k in ("auroc", "auprc", "f1", "fpr", "fpr_drift", "share_on_normal", "share_on_attack",
                      "auroc_stage1", "auroc_stage2", "auroc_stage3", "auroc_stage4"):
                vals = [met(s, key, split).get(k) for s in seeds]
                if all(isinstance(x, (int, float)) for x in vals):
                    mm, sd = C.mean_std(vals)
                    summ[key][split][k] = dict(mean=mm, std=sd, per_seed=vals)
    chosen, comp = {}, {}
    fixed_base = [b for b in bases if b.startswith("fixed")][0]
    for b in bases:
        cand = [k for k in keys if k.startswith(b + "|th")]
        best = max(cand, key=lambda k: summ[k]["atk"]["auprc"]["mean"])
        chosen[b] = best
        comp[best] = dict(vs_base=paired(best, f"{b}|base"), vs_best_fixed=paired(best, f"{fixed_base}|base"))
        if b != "ac" and f"ac|base" in keys:
            comp[best]["vs_ac"] = paired(best, "ac|base")
    out = dict(seeds=seeds, bases=bases, fixed_base=fixed_base, thetas=THETAS, w_hi=W_HI, chosen_on_val=chosen,
               summary=summ, paired=comp, coverage={s: per[s]["coverage"] for s in seeds},
               note="SYNTHETIC testbed. 'atk' = attack-train day (validation; threat out-of-fold LOCO from Tier 2); "
                    "'test' = dev-test period of seeds 0-2 (development data, NOT final). T = 0 on the validation "
                    "split, so the threshold equals that of the base rule.")
    C.save_json(out, C.RESULTS / "r2_tier1_threat.json")
    for b, k in chosen.items():
        s = summ[k]["atk"]
        C.log(f"{b}: chosen {k}: VAL AUPRC {s['auprc']['mean']:.3f} AUROC {s['auroc']['mean']:.3f} FPR "
              f"{s['fpr']['mean']:.3f}; " + "; ".join(f"{r}: dAUPRC {c['auprc']['mean']:+.3f} helps={c['helps']}"
                                                       for r, c in comp[k].items()))
    return out


def posthoc_percal(seeds, bases):
    """POST-HOC sensitivity check (not used for any selection): the w_hi error stream is calibrated with its own
    calibrator (fitted on its validation-split errors) instead of the base calibrator, so that the scores under
    threat are on their own robust-z scale; threshold = base threshold (T = 0 on the validation split)."""
    import testbed as tb
    res = {}
    for s in seeds:
        ds, Xs, sb, st = RC.prepare(s)
        T, _ = load_threat(s, sb, Xs.shape[0])
        va, vb = sb["val"]
        meta = ds["meta"]
        for v in bases:
            f = np.load(C.CACHE / f"r2t1_s{s}_thr_{v}.npz")
            cb = T1.ScoreCalibrator().fit(f["err"][va:vb])
            zb = cb.score(f["err"])
            for wh in W_HI:
                eh = f[f"err_hi{int(wh)}"]
                zh = T1.ScoreCalibrator().fit(eh[va:vb]).score(eh)
                for th in THETAS:
                    on = TM.threat_gate(T, th)
                    z = np.where(on, zh, zb)
                    w = np.where(on, np.float32(wh), f["w"])
                    m = {}
                    for name in ("atk", "test"):
                        lo, hi = sb[name]
                        r3 = meta["regimes"].get("r3")
                        m[name] = RC.eval_range(z, w, cb.thr[99], ds["lab_step"], RC.benign_onsets(meta, lo, hi),
                                                lo, hi, r3_step=int(r3 / tb.STEP) if (r3 and name == "test") else None)
                    res.setdefault(f"{v}|th{th}|w{int(wh)}", {})[s] = m
    summ = {}
    for k, per in res.items():
        summ[k] = {split: {mk: float(np.mean([per[s][split][mk] for s in seeds])) for mk in ("auroc", "auprc", "fpr")}
                   for split in ("atk", "test")}
    out = C.load_json(C.RESULTS / "r2_tier1_threat.json")
    out["posthoc_per_window_calibration"] = dict(
        note="POST-HOC sensitivity check, not used for selection: w_hi scores calibrated with their own validation "
             "calibrator.", summary=summ)
    C.save_json(out, C.RESULTS / "r2_tier1_threat.json")
    for k, m in summ.items():
        C.log(f"post-hoc {k}: VAL AUROC {m['atk']['auroc']:.3f} AUPRC {m['atk']['auprc']:.3f} FPR {m['atk']['fpr']:.3f}"
              f" | dev-test AUPRC {m['test']['auprc']:.3f} FPR {m['test']['fpr']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=RC.SEEDS_DEV)
    ap.add_argument("--fixed-base", default=None, help="fixed-window base (default: best fixed on validation)")
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--posthoc-percal", action="store_true", help="post-hoc per-window calibration check")
    a = ap.parse_args()
    cfg = dict(T1.DEFAULT_CFG)
    bases = [a.fixed_base or best_fixed_base(), "ac"]
    C.log(f"T1-e bases: {bases}")
    if a.prep:
        for s in a.seeds:
            prep(s, bases, cfg)
    elif a.aggregate:
        aggregate(a.seeds, bases)
    elif a.posthoc_percal:
        posthoc_percal(a.seeds, bases)
    else:
        for s in a.seeds:
            evaluate(s, bases, cfg)
    C.log("r2_tier1_threat done")


if __name__ == "__main__":
    main()
