"""E6 - Adversarial analysis (C4):
  A1 volatility injection before stage C (testbed variant with identical campaigns): Tier-1 recall of
     stage C / FPR without and with defences (rate limit, floor W_min, dual window, all).
  A2 bridging-token injection into attack windows with budgets {1,5,10,20} % of window transactions:
     two-tier recall vs budget; empirical ||delta a||_inf and ||delta landscape||_inf (Tier-1 window frozen).
  Certification of a logistic regression on unfiltered H1 landscapes (dense distance matrix, absent edge d=1,
     1-Lipschitz soft edge threshold, no persistence noise filter): certified accuracy vs eps.
Uses E2/E3 caches.  Output: results/e6_adversarial.json, figures e6_*.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C
C.setup_threads(2)

import numpy as np

import adversarial as ADV
import evalmetrics as M
import pipeline as P
import testbed as tb
import tier1 as T1
import tier2 as T2
from e2_tier1 import load_models

SEEDS = [0, 1, 2]
BUDGETS = [0.0, 0.01, 0.05, 0.10, 0.20]
EPS = [0.0, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1]
DEFENCES = {"none": dict(), "rate": dict(rate=0.1), "floor": dict(floor=30.0), "dual": dict(dual=True),
            "all": dict(rate=0.1, floor=30.0, dual=True)}


def a1_part(seed, cfg, variant="meta"):
    out = {}
    enc, rule = load_models(seed, variant, 24, cfg)
    for tag, a1 in (("without_a1", False), ("with_a1", True)):
        ds = tb.get_dataset(seed, a1=a1)
        X = T1.stream_features(ds)
        sb = tb.split_bounds(ds["meta"])
        st = T1.Standardizer().fit(X[sb["train"][0]:sb["train"][1]], T1.TRAFFIC_COUNT_IDX)
        S = T1.Stream(st.transform(X), cfg["lh"])
        v0, v1 = sb["val"]
        a, b = sb["test"]
        y = ds["lab_step"][a:b]
        long = T1.score_variant(enc, rule, S, (0, S.N), w_fixed=cfg["w_max"])
        cal_l = T1.ScoreCalibrator().fit(long["err"][v0:v1])
        z_long = cal_l.score(long["err"])
        # A1 injection intervals (label 2 inside [C - a1_dur, C)) in test
        inj = np.zeros(b - a, bool)
        for c in ds["meta"]["campaigns"]:
            if c["split"] == "test" and c.get("a1_dur", 0) > 0:
                for s_, ca, cb in c["stages"]:
                    if s_ == 3:
                        inj[int((ca - c["a1_dur"]) / tb.STEP) - a: int(ca / tb.STEP) - a] = True
        res = {}
        for name, d in DEFENCES.items():
            o = T1.score_variant(enc, rule, S, (0, S.N), rate=d.get("rate"), floor=d.get("floor"))
            cal = T1.ScoreCalibrator().fit(o["err"][v0:v1])
            z = cal.score(o["err"])
            if d.get("dual"):
                z = ADV.dual_window_score(z, z_long)
                thr = float(np.nanpercentile(z[v0:v1], 99))
            else:
                thr = cal.thr[99]
            zt = np.nan_to_num(z[a:b], nan=-1e9)
            al = zt > thr
            w = o["w"][a:b]
            r = dict(recall_C=float(al[y == 3].mean()), recall_all=float(al[y > 0].mean()),
                     fpr=float(al[y == 0].mean()), auroc=M.auroc(y > 0, zt),
                     auroc_C=M.auroc(np.r_[np.zeros((y == 0).sum()), np.ones((y == 3).sum())],
                                     np.r_[zt[y == 0], zt[y == 3]]),
                     w_mean_normal=float(np.nanmean(w[y == 0])), w_mean_C=float(np.nanmean(w[y == 3])),
                     w_mean_injection=float(np.nanmean(w[inj])) if inj.any() else None,
                     recall_injection=float(al[inj].mean()) if inj.any() else None)
            # first 10 min of each stage C (early part, the most sensitive to window contraction)
            early = np.zeros(b - a, bool)
            for c in ds["meta"]["campaigns"]:
                if c["split"] == "test":
                    for s_, ca, cb in c["stages"]:
                        if s_ == 3:
                            early[int(ca / tb.STEP) - a: int(ca / tb.STEP) - a + 60] = True
            r["recall_C_first10min"] = float(al[early & (y == 3)].mean())
            res[name] = r
            C.log(f"  A1 {variant} seed {seed} {tag:10s} {name:6s} recallC={r['recall_C']:.3f} C10={r['recall_C_first10min']:.3f} "
                  f"FPR={r['fpr']:.3f} wInj={r['w_mean_injection']} wC={r['w_mean_C']:.1f}")
        out[tag] = res
    return out


def a2_and_cert(seed):
    if not (C.CACHE / f"e3_s{seed}_preds.npz").exists():
        raise FileNotFoundError("E6 needs the E2 and E3 caches: run experiments/e2_tier1.py and e3_pipeline.py first")
    ds = tb.get_dataset(seed)
    tokz, tok, fcg = P.tokenize(ds)
    F = P.build_variant(seed, "meta", ds)
    with open(C.CACHE / f"t2_s{seed}_meta_ext.pkl", "rb") as fh:
        ex = pickle.load(fh)
    pr = np.load(C.CACHE / f"e3_s{seed}_preds.npz")
    t1 = np.load(C.CACHE / f"t1_s{seed}.npz")
    w = np.nan_to_num(t1["w_meta"], nan=float(np.nanmean(t1["w_meta"])))
    ext = T2.Tier2(tok, ds["tx"]["t"], fcg)
    ext.pers_thr = ex["pers_thr"]
    ext.set_cp(ex["models"][ex["r_star"]])
    Xtr, ytr = P.train_sets(F, ds, "full")
    hgb = P.fit_hgb(Xtr, ytr, seed)
    cert = P.certified_lr(F, ds, seed)
    steps = F["feats"]["test"]["steps"]
    assert np.array_equal(np.asarray(steps), pr["steps"])
    y = P.labels(ds, steps)
    gate = pr["gate"]
    # ---------------- certification on all test windows
    L1raw = F["feats"]["test"]["L1raw"]
    logits = L1raw @ cert["w"] + cert["b"]
    w_l1 = float(np.abs(cert["w"]).sum())
    yb = y > 0
    cert_curve = ADV.certified_accuracy(logits, yb, w_l1, EPS)
    lr_pred = logits > 0
    hgb_bin = hgb.predict(P.assemble(F, "test", "full")) > 0
    clean = dict(lr_accuracy=float((lr_pred == yb).mean()),
                 lr_balanced_accuracy=float(0.5 * (lr_pred[yb].mean() + (~lr_pred[~yb]).mean())),
                 lr_f1=M.prf(yb, lr_pred)["f1"], lr_recall=float(lr_pred[yb].mean()), lr_fpr=float(lr_pred[~yb].mean()),
                 hgb_accuracy=float((hgb_bin == yb).mean()),
                 hgb_balanced_accuracy=float(0.5 * (hgb_bin[yb].mean() + (~hgb_bin[~yb]).mean())),
                 hgb_f1=M.prf(yb, hgb_bin)["f1"], w_l1=w_l1,
                 median_cert_radius_correct=float(np.median((np.abs(logits) / w_l1)[lr_pred == yb])))
    # ---------------- A2 bridging injection on attack windows
    rng = np.random.default_rng(seed)
    att = np.flatnonzero(yb)
    rows = {b_: dict(two_tier_hits=0, hgb_hits=0, lr_hits=0, n=0, da=[], dL=[], cert_ok=0) for b_ in BUDGETS}
    stage = ds["tx"]["stage"]
    radius = np.abs(logits) / w_l1
    for i in att:
        s = steps[i]
        t_end = (s + 1) * tb.STEP
        g0 = ext.graph(t_end, w[s])
        A0 = g0["A"]
        L1_0 = T2.landscape(ext.persistence(A0, g0["counts"] > 0)[1]).ravel()
        for b_ in BUDGETS:
            extra, k = (None, 0) if b_ == 0 else ADV.bridging_records(ext, stage, t_end, w[s], b_, rng)
            g = ext.graph(t_end, w[s], extra) if extra is not None else g0
            h0, h1 = ext.persistence(g["A"], g["counts"] > 0)
            L0 = T2.landscape(P._filt(h0, ext.pers_thr[0])).ravel()
            L1 = T2.landscape(P._filt(h1, ext.pers_thr[1])).ravel()
            L1r = T2.landscape(h1).ravel()
            f = np.concatenate([[np.log(g["rate"] + 1e-3)], ext.cp_features(g["X"]),
                                P._topo_stats(h0, h1, ext.pers_thr), L0, L1])
            ph = hgb.predict(f[None, :])[0]
            lg = float(L1r @ cert["w"] + cert["b"])
            r = rows[b_]
            r["n"] += 1
            r["hgb_hits"] += int(ph > 0)
            r["two_tier_hits"] += int(gate[i] and ph > 0)
            r["lr_hits"] += int(lg > 0)
            da = float(np.abs(g["A"] - A0).max())
            r["da"].append(da)
            r["dL"].append(float(np.abs(L1r - L1_0).max()))
            r["cert_ok"] += int((logits[i] > 0) and da < radius[i])
    a2 = []
    for b_ in BUDGETS:
        r = rows[b_]
        a2.append(dict(budget=b_, n_windows=r["n"], recall_two_tier=r["two_tier_hits"] / r["n"],
                       recall_hgb_all_windows=r["hgb_hits"] / r["n"], recall_lr_landscape=r["lr_hits"] / r["n"],
                       da_inf_median=float(np.median(r["da"])), da_inf_p90=float(np.percentile(r["da"], 90)),
                       dL_inf_median=float(np.median(r["dL"])), dL_inf_max=float(np.max(r["dL"])),
                       frac_dL_le_da=float(np.mean(np.asarray(r["dL"]) <= np.asarray(r["da"]) + 1e-12)),
                       frac_attack_windows_certified_at_actual_da=r["cert_ok"] / r["n"]))
        C.log(f"  A2 seed {seed} budget {b_:.2f}: two-tier recall {a2[-1]['recall_two_tier']:.3f} "
              f"LR recall {a2[-1]['recall_lr_landscape']:.3f} |da|med {a2[-1]['da_inf_median']:.4f} "
              f"|dL|med {a2[-1]['dL_inf_median']:.4f}")
    return dict(cert_curve=cert_curve, clean=clean, a2=a2)


def summarize(per_seed):
    out = {}
    # A1
    a1 = {}
    for tag in ("without_a1", "with_a1"):
        a1[tag] = {}
        for d in DEFENCES:
            a1[tag][d] = {}
            for k in per_seed[SEEDS[0]]["a1"][tag][d]:
                vals = [per_seed[s]["a1"][tag][d][k] for s in per_seed]
                if all(v is not None for v in vals):
                    m, sd = C.mean_std(vals)
                    a1[tag][d][k] = dict(mean=m, std=sd)
    out["a1"] = a1
    out["a2"] = []
    for i, b_ in enumerate(BUDGETS):
        row = dict(budget=b_)
        for k in per_seed[SEEDS[0]]["a2"][i]:
            if k == "budget":
                continue
            m, sd = C.mean_std([per_seed[s]["a2"][i][k] for s in per_seed])
            row[k] = dict(mean=m, std=sd)
        out["a2"].append(row)
    out["cert"] = []
    for i, e in enumerate(EPS):
        m, sd = C.mean_std([per_seed[s]["cert_curve"][i]["certified_accuracy"] for s in per_seed])
        out["cert"].append(dict(eps=e, certified_accuracy=dict(mean=m, std=sd)))
    out["clean"] = {k: dict(zip(("mean", "std"), C.mean_std([per_seed[s]["clean"][k] for s in per_seed])))
                    for k in per_seed[SEEDS[0]]["clean"]}
    return out


def figures(res):
    import matplotlib.pyplot as plt
    import plotting as PL
    sm = res["summary"]

    def mk(lang):
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
        ds_ = list(DEFENCES)
        x = np.arange(len(ds_))
        for j, (tag, col) in enumerate((("without_a1", "#7f7f7f"), ("with_a1", "#d62728"))):
            axs[0].bar(x + (j - 0.5) * 0.38, [sm["a1"][tag][d]["recall_C"]["mean"] for d in ds_], 0.38,
                       yerr=[sm["a1"][tag][d]["recall_C"]["std"] for d in ds_], color=col, capsize=2,
                       label=PL.L(lang, tag))
            axs[1].bar(x + (j - 0.5) * 0.38, [sm["a1"][tag][d]["fpr"]["mean"] for d in ds_], 0.38,
                       yerr=[sm["a1"][tag][d]["fpr"]["std"] for d in ds_], color=col, capsize=2)
        for ax, k in zip(axs, ("recall", "fpr")):
            ax.set_xticks(x)
            ax.set_xticklabels([PL.L(lang, f"defence_{d}") for d in ds_], rotation=30, ha="right", fontsize=7)
        axs[0].set_ylabel(PL.L(lang, "recall") + (" (stage C)" if lang == "en" else " (стадія C)"))
        axs[1].set_ylabel(PL.L(lang, "fpr"))
        axs[0].legend(frameon=False, fontsize=7)
        fig.tight_layout()
        return fig

    PL.save_both(mk, "e6_a1_defences")

    def mk2(lang):
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
        b = [100 * r["budget"] for r in sm["a2"]]
        for k, col, nm in (("recall_two_tier", "#1f77b4", {"en": "Two-tier (HGB)", "uk": "Дворівневий (HGB)"}),
                           ("recall_lr_landscape", "#ff7f0e", {"en": "LR on H1 landscapes", "uk": "ЛР на ландшафтах H1"})):
            axs[0].errorbar(b, [r[k]["mean"] for r in sm["a2"]], yerr=[r[k]["std"] for r in sm["a2"]], marker="o",
                            color=col, capsize=2, label=nm[lang])
        axs[0].set_xlabel(PL.L(lang, "budget"))
        axs[0].set_ylabel(PL.L(lang, "recall"))
        axs[0].legend(frameon=False, fontsize=7)
        e = [r["eps"] for r in sm["cert"]][1:]
        axs[1].errorbar(e, [r["certified_accuracy"]["mean"] for r in sm["cert"]][1:],
                        yerr=[r["certified_accuracy"]["std"] for r in sm["cert"]][1:], marker="o", color="#2ca02c",
                        capsize=2, label="LR, standardised" if lang == "en" else "ЛР, стандартизовані")
        cv_p = C.RESULTS / "e6_cert_variants.json"
        if cv_p.exists():
            cv = C.load_json(cv_p)["summary"]
            for name, col, nm in (("raw_l2_C1", "#9467bd", {"en": "LR, raw, L2", "uk": "ЛР, сирі, L2"}),
                                  ("raw_l1_C100", "#8c564b", {"en": "LR, raw, L1", "uk": "ЛР, сирі, L1"})):
                cc = cv[name]["certified_accuracy"][1:]
                axs[1].errorbar([r["eps"] for r in cc], [r["mean"] for r in cc], yerr=[r["std"] for r in cc],
                                marker="s", ms=3, color=col, capsize=2, label=nm[lang])
        axs[1].axhline(sm["cert"][0]["certified_accuracy"]["mean"], color="0.5", ls=":", lw=0.8,
                       label=PL.L(lang, "clean_acc"))
        da1 = sm["a2"][1]["da_inf_median"]["mean"]
        axs[1].axvline(da1, color="#d62728", ls="--", lw=0.8,
                       label="median ‖Δa‖∞, 1 % budget" if lang == "en" else "медіана ‖Δa‖∞, бюджет 1 %")
        axs[1].set_xscale("log")
        axs[1].xaxis._keep_fmt = True
        axs[1].set_xlabel("ε")
        axs[1].set_ylabel(PL.L(lang, "cert_acc"))
        axs[1].legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        fig.tight_layout()
        return fig

    PL.save_both(mk2, "e6_a2_certification")


def a1_only(variant):
    """A1 analysis for another Tier-1 window rule (e.g. the heuristic CUSUM-reset window, which does contract)."""
    cfg = dict(T1.DEFAULT_CFG)
    per = {s: dict(a1=a1_part(s, cfg, variant)) for s in SEEDS}
    sm = {}
    for tag in ("without_a1", "with_a1"):
        sm[tag] = {}
        for d in DEFENCES:
            sm[tag][d] = {}
            for k in per[SEEDS[0]]["a1"][tag][d]:
                vals = [per[s]["a1"][tag][d][k] for s in per]
                if all(v is not None for v in vals):
                    m, sd = C.mean_std(vals)
                    sm[tag][d][k] = dict(mean=m, std=sd)
    C.save_json(dict(variant=variant, per_seed=per, summary=dict(a1=sm), defences=DEFENCES, env=C.env_info()),
                C.RESULTS / f"e6_a1_{variant}.json")
    C.log(f"E6 A1-only ({variant}) done")


CERT_VARIANTS = {"std_l2_C1": ("std", "l2", 1.0), "raw_l2_C1": ("raw", "l2", 1.0), "raw_l2_C100": ("raw", "l2", 100.0),
                 "raw_l1_C100": ("raw", "l1", 100.0)}


def cert_variants():
    """Certified accuracy vs eps for several landscape-only logistic regressions (accuracy / radius trade-off):
    standardised features (main E6 variant; the certificate uses w/s, which is large for near-constant
    coordinates) vs raw (unstandardised) features with L2 or L1 penalties."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    out = {}
    for seed in SEEDS:
        ds = tb.get_dataset(seed)
        F = P.build_variant(seed, "meta", ds)
        Xtr = np.concatenate([F["feats"]["train"]["L1raw"], F["feats"]["atk"]["L1raw"]], 0)
        ytr = np.concatenate([P.labels(ds, F["feats"]["train"]["steps"]), P.labels(ds, F["feats"]["atk"]["steps"])]) > 0
        Xte = F["feats"]["test"]["L1raw"]
        yte = P.labels(ds, F["feats"]["test"]["steps"]) > 0
        out[seed] = {}
        for name, (sc_kind, pen, Cr) in CERT_VARIANTS.items():
            if sc_kind == "std":
                sc = StandardScaler().fit(Xtr)
                lr = LogisticRegression(C=Cr, max_iter=3000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
                w = lr.coef_[0] / sc.scale_
                b = lr.intercept_[0] - (lr.coef_[0] * sc.mean_ / sc.scale_).sum()
            else:
                lr = LogisticRegression(penalty=pen, C=Cr, solver="liblinear", max_iter=5000,
                                        class_weight="balanced").fit(Xtr, ytr)
                w, b = lr.coef_[0], lr.intercept_[0]
            lg = Xte @ w + b
            w1 = float(np.abs(w).sum())
            pred = lg > 0
            out[seed][name] = dict(accuracy=float((pred == yte).mean()),
                                   balanced_accuracy=float(0.5 * (pred[yte].mean() + (~pred[~yte]).mean())),
                                   w_l1=w1, curve=ADV.certified_accuracy(lg, yte, w1, EPS))
    summ = {}
    for name in CERT_VARIANTS:
        row = {k: dict(zip(("mean", "std"), C.mean_std([out[s][name][k] for s in SEEDS])))
               for k in ("accuracy", "balanced_accuracy", "w_l1")}
        row["certified_accuracy"] = [dict(eps=e, **dict(zip(("mean", "std"), C.mean_std(
            [out[s][name]["curve"][i]["certified_accuracy"] for s in SEEDS])))) for i, e in enumerate(EPS)]
        summ[name] = row
    C.save_json(dict(per_seed=out, summary=summ, eps=EPS, variants=CERT_VARIANTS,
                     note="SYNTHETIC; dense distance matrix (absent edge d=1), soft edge threshold, unfiltered H1 "
                          "landscapes (L1raw), Tier-1 window frozen; certified iff correct and eps*||w||_1 < |logit| "
                          "with w in the unstandardised landscape space."),
                C.RESULTS / "e6_cert_variants.json")
    for name, r in summ.items():
        C.log(f"  cert {name}: acc={r['accuracy']['mean']:.3f} bacc={r['balanced_accuracy']['mean']:.3f} "
              f"|w|1={r['w_l1']['mean']:.1f} cert@1e-3={r['certified_accuracy'][4]['mean']:.3f}")


def main():
    if "--cert-only" in sys.argv:
        cert_variants()
        figures(C.load_json(C.RESULTS / "e6_adversarial.json"))
        return
    if "--figs-only" in sys.argv:
        figures(C.load_json(C.RESULTS / "e6_adversarial.json"))
        return
    if "--a1-only" in sys.argv:
        a1_only(sys.argv[sys.argv.index("--a1-only") + 1])
        return
    cfg = dict(T1.DEFAULT_CFG)
    per_seed = {}
    for s in SEEDS:
        r = a2_and_cert(s)
        r["a1"] = a1_part(s, cfg)
        per_seed[s] = r
    res = dict(per_seed=per_seed, summary=summarize(per_seed), budgets=BUDGETS, eps=EPS, defences=DEFENCES,
               env=C.env_info(),
               note="SYNTHETIC. A1: Tier-1 step-level recall at the validation 99th-percentile threshold; rate limit "
                    "r=0.1 per block of 8 steps; floor W_min=30 steps; dual = max(z_adaptive, z_W=200). A2: Tier-1 "
                    "gate and window frozen (computed on clean traffic). Certification: eps bounds ||a-a'||_inf "
                    "(cosine-normalised edge weights), see the accompanying paper.")
    C.save_json(res, C.RESULTS / "e6_adversarial.json")
    figures(C.load_json(C.RESULTS / "e6_adversarial.json"))
    C.log("E6 done")


if __name__ == "__main__":
    main()
