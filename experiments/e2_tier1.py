"""E2 - Tier 1 under benign drift: meta-learned adaptive window (O4, multivariate) vs fixed windows
W in {25,100,200}, heuristic CUSUM-reset window and the 'no meta-loss' policy, 3 seeds.

Outputs: results/e2_tier1.json, results/cache/t1_s<seed>.npz (+ models), figures e2_window_trajectory_*,
e2_tier1_bars_*.
Run (from the repository root):  python experiments/e2_tier1.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import d2common as C
C.setup_threads(2)

import numpy as np
import torch

import evalmetrics as M
import testbed as tb
import tier1 as T1

VARIANTS = ["meta", "nometa", "heuristic", "fixed25", "fixed100", "fixed200"]
SEEDS = [0, 1, 2]


def onsets_steps(meta, lo, hi):
    reg = meta["regimes"]
    on = [t / tb.STEP for t in reg["r1"]]
    for s, e in reg["r2"]:
        on += [s / tb.STEP, e / tb.STEP]
    if reg.get("r3"):
        on.append(reg["r3"] / tb.STEP)
    return [o for o in on if lo <= o < hi]


def prepare(seed, log=C.log):
    ds = tb.get_dataset(seed)
    X = T1.stream_features(ds)
    sb = tb.split_bounds(ds["meta"])
    st = T1.Standardizer().fit(X[sb["train"][0]:sb["train"][1]], T1.TRAFFIC_COUNT_IDX)
    Xs = st.transform(X)
    return ds, X, Xs, sb, st


def load_models(seed, variant, d, cfg):
    p = C.CACHE / f"t1_s{seed}_{variant}"
    enc = T1.Encoder(d, cfg["hidden"])
    enc.load_state_dict(torch.load(str(p) + "_enc.pt"))
    info = C.load_json(str(p) + ".json")
    mode = info["mode"]
    pol = None
    if mode in ("meta", "nometa"):
        pol = T1.Policy(cfg["pol_hidden"], cfg["w_max"])
        pol.load_state_dict(torch.load(str(p) + "_pol.pt"))
    rule = T1.WindowRule(mode, cfg, pol, w_fixed=info["w_fixed"])
    rule.u_stats = tuple(info["u_stats"])
    return enc, rule


def eval_variant(z, w, thr, ds, sb, meta):
    a, b = sb["test"]
    y = ds["lab_step"][a:b]
    zt = np.nan_to_num(z[a:b], nan=-1e9)
    wt = w[a:b]
    on = onsets_steps(meta, a, b)
    near = M.near_mask(b - a, on, 60, offset=a)          # +-10 min (60 steps of 10 s)
    r3 = meta["regimes"].get("r3")
    post_r3 = np.zeros(b - a, bool)
    if r3:
        post_r3[int(r3 / tb.STEP) - a:] = True
    alarm = zt > thr
    res = dict(auroc=M.auroc(y > 0, zt), auprc=M.auprc(y > 0, zt))
    res.update({k: v for k, v in M.prf(y > 0, alarm).items()})
    norm = y == 0
    res["fpr_drift"] = float(alarm[norm & near].mean())
    res["fpr_stationary"] = float(alarm[norm & ~near & ~post_r3].mean())
    res["fpr_post_r3"] = float(alarm[norm & post_r3 & ~near].mean()) if r3 else float("nan")
    for s in (1, 2, 3, 4):
        m = y == s
        res[f"recall_stage{s}"] = float(alarm[m].mean()) if m.any() else float("nan")
        res[f"auroc_stage{s}"] = M.auroc(np.r_[np.zeros(norm.sum()), np.ones(m.sum())], np.r_[zt[norm], zt[m]])
    res["best_f1_oracle"] = M.best_f1(y > 0, zt)["f1"]
    res["w_mean"] = float(np.nanmean(wt))
    res["w_std"] = float(np.nanstd(wt))
    res["w_near_shift"] = float(np.nanmean(wt[near]))
    res["w_far"] = float(np.nanmean(wt[~near]))
    res["w_attack"] = float(np.nanmean(wt[y > 0]))
    res["w_normal"] = float(np.nanmean(wt[norm]))
    return res


def run_seed(seed, cfg, n_pre=1200, passes=3):
    C.seed_all(seed)
    ds, X, Xs, sb, st = prepare(seed)
    S = T1.Stream(Xs, cfg["lh"])
    torch.manual_seed(seed)
    enc0 = T1.Encoder(Xs.shape[1], cfg["hidden"])
    tm = C.Timer()
    T1.pretrain(enc0, S, sb["train"], cfg, n_updates=n_pre, seed=seed, log=C.log)
    t_pre = tm.lap()
    us = T1.loss_stats(enc0, S, sb["train"], cfg)
    torch.save(enc0.state_dict(), C.CACHE / f"t1_s{seed}_pretrained_enc.pt")
    outs, per = {}, {}
    for v in VARIANTS:
        mode = v if not v.startswith("fixed") else "fixed"
        wf = float(v[5:]) if v.startswith("fixed") else 100.0
        C.log(f"seed {seed} variant {v}")
        tm.lap()
        enc, rule = T1.train_variant(mode, enc0, S, sb["train"], cfg, seed, w_fixed=wf, passes=passes,
                                     u_stats=us, log=C.log)
        t_train = tm.lap()
        out = T1.score_variant(enc, rule, S, (0, S.N))
        t_score = tm.lap()
        cal = T1.ScoreCalibrator().fit(out["err"][sb["val"][0]:sb["val"][1]])
        z = cal.score(out["err"])
        p = C.CACHE / f"t1_s{seed}_{v}"
        torch.save(enc.state_dict(), str(p) + "_enc.pt")
        if rule.policy is not None:
            torch.save(rule.policy.state_dict(), str(p) + "_pol.pt")
        C.save_json(dict(mode=mode, w_fixed=wf, u_stats=us, thr=cal.thr, scale=cal.scale.tolist(), med=cal.med,
                         mad=cal.mad, t_train_s=t_train, t_score_s=t_score), str(p) + ".json")
        outs[f"z_{v}"] = z.astype(np.float32)
        outs[f"w_{v}"] = out["w"].astype(np.float32)
        r = eval_variant(z, out["w"], cal.thr[99], ds, sb, ds["meta"])
        r["thr99"] = cal.thr[99]
        r["t_train_s"], r["t_score_s"] = t_train, t_score
        per[v] = r
        C.log(f"  {v}: AUROC={r['auroc']:.3f} AUPRC={r['auprc']:.3f} F1={r['f1']:.3f} FPR={r['fpr']:.3f} "
              f"FPRdrift={r['fpr_drift']:.3f} w={r['w_mean']:.1f}+-{r['w_std']:.1f}")
    np.savez_compressed(C.CACHE / f"t1_s{seed}.npz", **outs)
    C.save_json(dict(mu=st.mu.tolist(), sd=st.sd.tolist(), u_stats=us, t_pretrain_s=t_pre),
                C.CACHE / f"t1_s{seed}_prep.json")
    return per


def summarize(all_res):
    keys = [k for k in next(iter(all_res.values()))["meta"].keys()]
    table = {}
    for v in VARIANTS:
        table[v] = {}
        for k in keys:
            vals = [all_res[s][v][k] for s in all_res]
            if all(isinstance(x, (int, float)) and x is not None for x in vals):
                m, sd = C.mean_std(vals)
                table[v][k] = dict(mean=m, std=sd, per_seed=vals)
    return table


def figures(seed=0):
    import matplotlib.pyplot as plt
    import plotting as PL
    ds = tb.get_dataset(seed)
    z = np.load(C.CACHE / f"t1_s{seed}.npz")
    sb = tb.split_bounds(ds["meta"])
    a, b = sb["test"]
    reg = ds["meta"]["regimes"]
    # segment: from 2 h before R3 onset to 14 h after (covers R3 and campaigns)
    r3 = int(reg["r3"] / tb.STEP)
    lo, hi = max(a, r3 - 720), min(b, r3 + 720 * 7)
    th = (np.arange(lo, hi) * tb.STEP) / 3600.0
    lab = ds["lab_step"][lo:hi]
    on = onsets_steps(ds["meta"], lo, hi)
    kinds = {}
    for t in reg["r1"]:
        kinds[t / tb.STEP] = "r1"
    for s, e in reg["r2"]:
        kinds[s / tb.STEP] = "r2"
        kinds[e / tb.STEP] = "r2"
    kinds[reg["r3"] / tb.STEP] = "r3"
    ls = {"r1": ":", "r2": "--", "r3": "-."}

    def mk(lang):
        fig, axs = plt.subplots(2, 1, figsize=(7.2, 5.0), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1]))
        for v in ["meta", "heuristic", "nometa", "fixed100"]:
            axs[0].plot(th, z[f"w_{v}"][lo:hi], lw=0.9, color=PL.METHOD_COLORS[v], label=PL.L(lang, v))
        axs[1].plot(th, np.clip(z["z_meta"][lo:hi], -5, 60), lw=0.6, color=PL.METHOD_COLORS["meta"],
                    label=PL.L(lang, "meta"))
        cal = C.load_json(C.CACHE / f"t1_s{seed}_meta.json")
        axs[1].axhline(cal["thr"]["99"], color="k", lw=0.7, ls="--", label=PL.L(lang, "threshold"))
        for ax in axs:
            PL.shade_stages(ax, th, lab, lang=lang, legend=(ax is axs[1]))
            seen = set()
            for o in on:
                k = kinds.get(o, "r1")
                ax.axvline(o * tb.STEP / 3600, color="0.3", lw=0.8, ls=ls[k],
                           label=PL.L(lang, k) if (ax is axs[0] and k not in seen) else None)
                seen.add(k)
        axs[0].set_ylabel(PL.L(lang, "window"))
        axs[1].set_ylabel(PL.L(lang, "score"))
        axs[1].set_xlabel(PL.L(lang, "time_h"))
        axs[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.32), frameon=False)
        axs[1].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32), frameon=False)
        fig.tight_layout()
        return fig

    PL.save_both(mk, "e2_window_trajectory")
    res = C.load_json(C.RESULTS / "e2_tier1.json")["summary"]

    def mk2(lang):
        fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
        for ax, k in zip(axs, ["auroc", "f1", "fpr_drift"]):
            ms = [res[v][k]["mean"] for v in VARIANTS]
            ss = [res[v][k]["std"] for v in VARIANTS]
            ax.bar(range(len(VARIANTS)), ms, yerr=ss, color=[PL.METHOD_COLORS[v] for v in VARIANTS], capsize=2)
            ax.set_xticks(range(len(VARIANTS)))
            ax.set_xticklabels([PL.L(lang, v) for v in VARIANTS], rotation=55, ha="right", fontsize=7)
            ax.set_ylabel(PL.L(lang, k))
        fig.tight_layout()
        return fig

    PL.save_both(mk2, "e2_tier1_bars")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs-only", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    a = ap.parse_args()
    if not a.figs_only:
        cfg = dict(T1.DEFAULT_CFG)
        tm = C.Timer()
        all_res = {}
        for s in a.seeds:
            all_res[s] = run_seed(s, cfg)
        out = dict(per_seed=all_res, summary=summarize(all_res), cfg=cfg, seeds=a.seeds, env=C.env_info(),
                   wall_s=tm.lap(), note="SYNTHETIC testbed; test = days 3-5 with R1/R2/R3; threshold = 99th "
                                         "percentile of validation (normal) scores; drift = +-10 min around onsets")
        C.save_json(out, C.RESULTS / "e2_tier1.json")
    figures(0)
    C.log("E2 done")


if __name__ == "__main__":
    main()
