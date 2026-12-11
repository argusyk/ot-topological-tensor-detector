"""E3 - Tier 2 / full two-tier pipeline vs baselines (window-level P/R/F1/FPR, stage macro-F1, campaign
detection, early detection, delay) + CP rank stability (R* vs CORCONDIA over time).

Requires E2 caches (results/cache/t1_s<seed>.npz).  Builds and caches Tier-2 features for all graph
variants used in E3/E4 (results/cache/t2_s<seed>_<variant>.pkl).
Outputs: results/e3_pipeline.json, results/cache/e3_s<seed>_preds.npz, figures e3_*.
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

import pipeline as P
import testbed as tb
import tier1 as T1
import tier2 as T2

SEEDS = [0, 1, 2]
METHODS = ["two_tier_meta", "two_tier_meta_unsup", "single_tier_meta", "o5_fixed_single", "tier1_only_meta",
           "lstm_ae", "iforest"]


def t1_thresholds(z, sets, span=6):
    zv = P.tier1_window_scores(z, np.arange(sets["val"][0] - 5, sets["val"][-1] + 1), span)
    return {q: float(np.percentile(zv, q)) for q in (90, 95, 99)}


def run_seed(seed, log=C.log):
    ds = tb.get_dataset(seed)
    tokpack = P.tokenize(ds)
    t1 = np.load(C.CACHE / f"t1_s{seed}.npz")
    F = {}
    F["meta"] = P.build_variant(seed, "meta", ds, tokpack, t1, keep_test_X=(seed == 0))
    sel = F["meta"]["rank_selection"]
    for g in ("fixed100", "heuristic"):
        F[g] = P.build_variant(seed, g, ds, tokpack, t1)
    for g in ("meta_notemp", "meta_nosrc"):
        F[g] = P.build_variant(seed, g, ds, tokpack, t1, rank_from=sel)
    sets = {k: np.asarray(v) for k, v in F["meta"]["sets"].items()}
    st = sets["test"]
    y = P.labels(ds, st)
    out, preds = {}, {}
    # ---------------- Tier-1 window-level scores and gates
    zw, thr = {}, {}
    for v in ("meta", "fixed100", "heuristic"):
        zw[v] = P.tier1_window_scores(t1[f"z_{v}"], st)
        thr[v] = t1_thresholds(t1[f"z_{v}"], sets)
    gate = zw["meta"] > thr["meta"][90]
    # ---------------- (1) Tier-1 alone
    out["tier1_only_meta"] = P.evaluate(ds, st, zw["meta"] > thr["meta"][99])
    # ---------------- (2) two-tier, supervised HGB on full features
    Xtr, ytr = P.train_sets(F["meta"], ds, "full")
    tm = C.Timer()
    hgb = P.fit_hgb(Xtr, ytr, seed)
    t_fit = tm.lap()
    Xte = P.assemble(F["meta"], "test", "full")
    proba = hgb.predict_proba(Xte)
    pred = hgb.classes_[np.argmax(proba, 1)]
    stage2 = np.where(gate, pred, 0)
    out["two_tier_meta"] = P.evaluate(ds, st, stage2 > 0, stage2, gated=gate)
    out["two_tier_meta"]["t_fit_hgb_s"] = t_fit
    # ---------------- (3) two-tier, unsupervised Tier-2 score
    us = P.unsup_scorer(F["meta"])
    u_val = us("val")
    tau_u = float(np.percentile(u_val, 99))
    out["two_tier_meta_unsup"] = P.evaluate(ds, st, gate & (us("test") > tau_u), gated=gate)
    # ---------------- (4) single tier: Tier 2 (meta-coupled) on every window
    out["single_tier_meta"] = P.evaluate(ds, st, pred > 0, pred)
    # ---------------- (5) O5-style fixed-window Tier 2 alone (W=100, all windows)
    Xtr5, ytr5 = P.train_sets(F["fixed100"], ds, "full")
    h5 = P.fit_hgb(Xtr5, ytr5, seed)
    p5 = h5.predict(P.assemble(F["fixed100"], "test", "full"))
    out["o5_fixed_single"] = P.evaluate(ds, st, p5 > 0, p5)
    # ---------------- (6) Isolation Forest on 10-min bag-of-tokens counts
    sc_if, thr_if = P.iforest_baseline(ds, tokpack[1], sets, seed)
    out["iforest"] = P.evaluate(ds, st, sc_if > thr_if)
    # ---------------- (7) LSTM-AE fixed window (W = 30 steps) on the Tier-1 stream
    X = T1.stream_features(ds)
    sb = tb.split_bounds(ds["meta"])
    stz = T1.Standardizer().fit(X[sb["train"][0]:sb["train"][1]], T1.TRAFFIC_COUNT_IDX)
    Xs = stz.transform(X)
    ae = T1.train_lstm_ae(Xs, sb["train"], W=30, n_updates=800, seed=seed)
    err = T1.score_lstm_ae(ae, Xs, W=30)
    cal = T1.ScoreCalibrator().fit(err[sb["val"][0]:sb["val"][1]])
    zae = cal.score(err)
    out["lstm_ae"] = P.evaluate(ds, st, P.tier1_window_scores(zae, st) > t1_thresholds(zae, sets)[99])
    preds = dict(steps=st, y=y, gate=gate, proba=proba, classes=hgb.classes_, zw_meta=zw["meta"],
                 thr_meta=np.array([thr["meta"][90], thr["meta"][99]]), pred=pred)
    np.savez_compressed(C.CACHE / f"e3_s{seed}_preds.npz", **preds)
    for k, r in out.items():
        log(f"  seed {seed} {k:22s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} "
            f"FPR={r['fpr']:.3f} drift={r['fpr_drift']:.3f} camp={r['campaign_detection_rate']:.2f} "
            f"early={r['campaign_early_rate']:.2f} mF1={r.get('stage_macro_f1', float('nan')):.3f}")
    info = dict(rank_selection=sel, frac_tier2=float(gate.mean()), thr_t1=thr,
                n_windows=F["meta"]["n_windows"], t_features_s={g: F[g]["t_total_s"] for g in F})
    return out, info, F


def rank_stability(F, ds, log=C.log):
    """R* vs CORCONDIA on consecutive 6-h chunks (normal train period, then test period incl. R3/attacks)."""
    Xtr = F["train_X"]
    ptr = F["feats"]["train"]["p1top"]
    Xte = F["test_X_sub"]
    pte = F["feats"]["test"]["p1top"][::3]
    steps_tr = F["feats"]["train"]["steps"]
    steps_te = F["feats"]["test"]["steps"][::3]
    rows = []
    for Xl, pl, stp, tag in ((Xtr, ptr, steps_tr, "train"), (Xte, pte, steps_te, "test")):
        n = len(Xl)
        size = 120
        for c in range(n // size):
            sl = slice(c * size, (c + 1) * size)
            X = np.concatenate(Xl[sl], 0)
            prof = pl[sl].mean(0)
            sel, _ = T2.select_rank(X, prof, n_iter=60)
            J = np.asarray(sel["relerr"]) + np.asarray([[l * p for p in sel["penalty"]] for l in (1.0, 10.0)])
            rows.append(dict(period=tag, chunk=c, t_start_h=float(stp[sl][0] * tb.STEP / 3600),
                             r_star=sel["r_star"], r_cc=sel["r_cc"],
                             r_star_lam1=int(np.argmin(J[0])) + 1, r_star_lam10=int(np.argmin(J[1])) + 1))
            log(f"  rank chunk {tag} {c}: R*={sel['r_star']} R_cc={sel['r_cc']} "
                f"R*(lam=1)={rows[-1]['r_star_lam1']} R*(lam=10)={rows[-1]['r_star_lam10']}")
    return rows


def summarize(per_seed):
    keys = ["precision", "recall", "f1", "fpr", "fpr_drift", "fpr_post_r3", "fpr_stationary", "stage_macro_f1",
            "stage_macro_f1_attack", "recall_stage1", "recall_stage2", "recall_stage3", "recall_stage4",
            "campaign_detection_rate", "campaign_early_rate", "campaign_mean_delay_min", "frac_tier2"]
    tab = {}
    for m in METHODS:
        tab[m] = {}
        for k in keys:
            vals = [per_seed[s][m].get(k) for s in per_seed]
            if all(v is not None for v in vals):
                mu, sd = C.mean_std(vals)
                tab[m][k] = dict(mean=mu, std=sd, per_seed=vals)
    return tab


def figures(res):
    import matplotlib.pyplot as plt
    import plotting as PL
    tab = res["summary"]
    names = {"en": {"two_tier_meta": "Two-tier (ours)", "two_tier_meta_unsup": "Two-tier, unsup. T2",
                    "single_tier_meta": "Tier 2 on all windows", "o5_fixed_single": "O5-style fixed W=100",
                    "tier1_only_meta": "Tier 1 alone", "lstm_ae": "LSTM-AE", "iforest": "Isolation Forest"},
             "uk": {"two_tier_meta": "Дворівневий (наш)", "two_tier_meta_unsup": "Дворівневий, без учителя",
                    "single_tier_meta": "Рівень 2 на всіх вікнах", "o5_fixed_single": "O5, фікс. W=100",
                    "tier1_only_meta": "Лише рівень 1", "lstm_ae": "LSTM-АК", "iforest": "Ізолюючий ліс"}}

    def mk(lang):
        fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.8))
        for ax, k in zip(axs, ["f1", "fpr", "fpr_drift", "campaign_detection_rate"]):
            ms = [tab[m][k]["mean"] for m in METHODS]
            ss = [tab[m][k]["std"] for m in METHODS]
            ax.bar(range(len(METHODS)), ms, yerr=ss, capsize=2,
                   color=["#1f77b4", "#aec7e8", "#9467bd", "#8c564b", "#2ca02c", "#7f7f7f", "#bcbd22"])
            ax.set_xticks(range(len(METHODS)))
            ax.set_xticklabels([names[lang][m] for m in METHODS], rotation=60, ha="right", fontsize=6.5)
            lab = {"campaign_detection_rate": {"en": "Campaign detection rate", "uk": "Частка виявлених кампаній"}}
            ax.set_ylabel(lab.get(k, {}).get(lang, PL.L(lang, k)))
        fig.tight_layout()
        return fig

    PL.save_both(mk, "e3_pipeline_bars")
    rows = res.get("rank_stability")
    if rows:
        def mk2(lang):
            fig, ax = plt.subplots(figsize=(6.4, 2.8))
            x = np.arange(len(rows))
            ax.plot(x, [r["r_star"] for r in rows], "o-", color="#1f77b4", label=PL.L(lang, "r_star") + (" (λ=0.1)" if lang == "en" else " (λ=0,1)"))
            ax.plot(x, [r["r_star_lam10"] for r in rows], "s--", color="#17becf", label=PL.L(lang, "r_star") + " (λ=10)")
            ax.plot(x, [r["r_cc"] for r in rows], "^-", color="#d62728", label=PL.L(lang, "r_cc"))
            ntr = sum(1 for r in rows if r["period"] == "train")
            ax.axvline(ntr - 0.5, color="0.4", ls=":", lw=0.8)
            ax.plot(x, [r["r_star_lam1"] for r in rows], "d:", color="#9467bd", ms=4, label=PL.L(lang, "r_star") + " (λ=1)")
            ax.text(ntr / 2 - 0.5, 12.6, "train (normal)" if lang == "en" else "навчання (норма)", ha="center",
                    fontsize=7, color="0.3")
            ax.text(ntr + (len(rows) - ntr) / 2 - 0.5, 12.6, "test (R3, attacks)" if lang == "en" else
                    "тест (R3, атаки)", ha="center", fontsize=7, color="0.3")
            ax.set_xlabel(PL.L(lang, "chunk"))
            ax.set_ylabel(PL.L(lang, "rank"))
            ax.set_ylim(0, 13.5)
            ax.legend(frameon=False, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.22))
            fig.tight_layout()
            return fig
        PL.save_both(mk2, "e3_rank_stability")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--figs-only", action="store_true")
    a = ap.parse_args()
    if a.figs_only:
        figures(C.load_json(C.RESULTS / "e3_pipeline.json"))
        return
    tm = C.Timer()
    per_seed, infos = {}, {}
    rank_rows = None
    for s in a.seeds:
        C.seed_all(s)
        out, info, F = run_seed(s)
        per_seed[s], infos[s] = out, info
        if s == 0:
            rank_rows = rank_stability(F["meta"], None)
    res = dict(per_seed=per_seed, info=infos, summary=summarize(per_seed), rank_stability=rank_rows,
               env=C.env_info(), wall_s=tm.lap(),
               note="SYNTHETIC testbed; window-level evaluation on test windows (stride 1 min); Tier-1 gate = 90th "
                    "percentile of validation window scores; Tier-1-alone/LSTM-AE/IF thresholds = 99th percentile "
                    "of validation; HGB trained on labelled attack-train day + normal train windows.")
    C.save_json(res, C.RESULTS / "e3_pipeline.json")
    figures(C.load_json(C.RESULTS / "e3_pipeline.json"))
    C.log("E3 done")


if __name__ == "__main__":
    main()
