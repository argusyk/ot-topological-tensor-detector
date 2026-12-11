"""E4 - Ablations (3 seeds, uses the Tier-2 feature caches built by E3):
  (a) window coupling of the pipeline: meta-learned vs fixed W=100 vs heuristic (gate + graph kernel)
  (b) Tier-2 features: full / no topology / no CP / CP rank R_cc (CORCONDIA) / fixed ranks 2, 4, 8, 12
  (c) no temporal edges in the token graph
  (d) no src-role token (label-leakage check)
  (e) single-tier (Tier 2 on every window) vs two-tier; latency from results/e3_latency.json
Output: results/e4_ablations.json, figures e4_ablation_bars_*, e4_accuracy_latency_*.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C
C.setup_threads(2)

import numpy as np

import pipeline as P
import testbed as tb
from e3_pipeline import t1_thresholds

SEEDS = [0, 1, 2]


def two_and_single(F, ds, seed, gate, kind="full", rank=None):
    Xtr, ytr = P.train_sets(F, ds, kind, rank)
    hgb = P.fit_hgb(Xtr, ytr, seed)
    pred = hgb.predict(P.assemble(F, "test", kind, rank))
    st = F["feats"]["test"]["steps"]
    two = np.where(gate, pred, 0)
    return P.evaluate(ds, st, two > 0, two, gated=gate), P.evaluate(ds, st, pred > 0, pred)


def run_seed(seed):
    ds = tb.get_dataset(seed)
    t1 = np.load(C.CACHE / f"t1_s{seed}.npz")
    F = {g: P.build_variant(seed, g, ds) for g in P.GRAPH_VARIANTS}
    sets = {k: np.asarray(v) for k, v in F["meta"]["sets"].items()}
    st = sets["test"]
    gates = {}
    for v in ("meta", "fixed100", "heuristic"):
        thr = t1_thresholds(t1[f"z_{v}"], sets)
        gates[v] = P.tier1_window_scores(t1[f"z_{v}"], st) > thr[90]
    res = {}
    # (a) coupling: each pipeline uses its own Tier-1 gate and its own graph kernel window
    for v in ("meta", "fixed100", "heuristic"):
        two, single = two_and_single(F[v], ds, seed, gates[v])
        res[f"coupling_{v}_two_tier"], res[f"coupling_{v}_single"] = two, single
    # (b) features (meta pipeline)
    r_star = F["meta"]["rank_selection"]["r_star"]
    r_cc = F["meta"]["rank_selection"]["r_cc"]
    for kind in ("no_topo", "no_cp"):
        res[f"feat_{kind}_two_tier"], res[f"feat_{kind}_single"] = two_and_single(F["meta"], ds, seed, gates["meta"], kind)
    for R in sorted(set(P.RANKS_KEEP) | {r_cc}):
        if R == r_star:
            continue
        res[f"rank_{R}_two_tier"], res[f"rank_{R}_single"] = two_and_single(F["meta"], ds, seed, gates["meta"],
                                                                          "rank", R)
    # (c) no temporal edges, (d) no src-role token
    for g in ("meta_notemp", "meta_nosrc"):
        res[f"{g}_two_tier"], res[f"{g}_single"] = two_and_single(F[g], ds, seed, gates["meta"])
    # (e) gate-threshold sweep of the meta two-tier pipeline (fraction of windows sent to Tier 2 vs accuracy)
    zv = P.tier1_window_scores(t1["z_meta"], np.arange(sets["val"][0] - 5, sets["val"][-1] + 1))
    zt = P.tier1_window_scores(t1["z_meta"], st)
    Xtr, ytr = P.train_sets(F["meta"], ds, "full")
    pred = P.fit_hgb(Xtr, ytr, seed).predict(P.assemble(F["meta"], "test", "full"))
    for q in (0, 50, 70, 80, 90, 95, 99):
        g = zt > (np.percentile(zv, q) if q > 0 else -np.inf)
        two = np.where(g, pred, 0)
        res[f"gate_q{q}"] = P.evaluate(ds, st, two > 0, two, gated=g)
    for k, r in res.items():
        r.pop("campaign_rows", None)
    res["_r_star"], res["_r_cc"] = r_star, r_cc
    for k in sorted(res):
        if not k.startswith("_"):
            r = res[k]
            C.log(f"  seed {seed} {k:32s} F1={r['f1']:.3f} FPR={r['fpr']:.3f} mF1={r.get('stage_macro_f1', float('nan')):.3f} "
                  f"camp={r['campaign_detection_rate']:.2f}")
    return res


def summarize(per_seed):
    keys = ["precision", "recall", "f1", "fpr", "fpr_drift", "fpr_post_r3", "stage_macro_f1", "stage_macro_f1_attack",
            "campaign_detection_rate", "campaign_early_rate", "campaign_mean_delay_min", "frac_tier2",
            "recall_stage1", "recall_stage2", "recall_stage3", "recall_stage4"]
    names = [k for k in per_seed[SEEDS[0]] if not k.startswith("_")]
    tab = {}
    for n in names:
        tab[n] = {}
        for k in keys:
            vals = [per_seed[s][n].get(k) for s in per_seed if n in per_seed[s]]
            if vals and all(v is not None for v in vals):
                m, sd = C.mean_std(vals)
                tab[n][k] = dict(mean=m, std=sd, per_seed=vals)
    return tab


def figures(res):
    import matplotlib.pyplot as plt
    import plotting as PL
    tab = res["summary"]
    rows = [("coupling_meta_two_tier", {"en": "Full (meta-coupled)", "uk": "Повна (метавікно)"}),
            ("coupling_fixed100_two_tier", {"en": "Fixed W=100 coupling", "uk": "Фіксоване W=100"}),
            ("coupling_heuristic_two_tier", {"en": "Heuristic coupling", "uk": "Евристичне вікно"}),
            ("feat_no_topo_two_tier", {"en": "No topology", "uk": "Без топології"}),
            ("feat_no_cp_two_tier", {"en": "No CP", "uk": "Без CP"}),
            ("rank_2_two_tier", {"en": "CP rank 2", "uk": "Ранг CP 2"}),
            ("rank_4_two_tier", {"en": "CP rank 4", "uk": "Ранг CP 4"}),
            ("meta_notemp_two_tier", {"en": "No temporal edges", "uk": "Без часових ребер"}),
            ("meta_nosrc_two_tier", {"en": "No src-role token", "uk": "Без токена ролі джерела"})]
    rows = [r for r in rows if r[0] in tab]

    def mk(lang):
        fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True)
        y = np.arange(len(rows))
        for ax, k in zip(axs, ["f1", "stage_macro_f1", "fpr"]):
            ms = [tab[r][k]["mean"] for r, _ in rows]
            ss = [tab[r][k]["std"] for r, _ in rows]
            ax.barh(y, ms, xerr=ss, color="#1f77b4", alpha=0.8, capsize=2)
            ax.set_xlabel(PL.L(lang, k))
            ax.invert_yaxis()
        axs[0].set_yticks(y)
        axs[0].set_yticklabels([n[lang] for _, n in rows], fontsize=7)
        fig.tight_layout()
        return fig

    PL.save_both(mk, "e4_ablation_bars")
    qs = [q for q in (0, 50, 70, 80, 90, 95, 99) if f"gate_q{q}" in tab]
    if qs:
        def mk3(lang):
            fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
            fx = [tab[f"gate_q{q}"]["frac_tier2"]["mean"] for q in qs]
            for ax, k, col in ((axs[0], "f1", "#1f77b4"), (axs[1], "fpr", "#d62728")):
                ax.errorbar(fx, [tab[f"gate_q{q}"][k]["mean"] for q in qs],
                            yerr=[tab[f"gate_q{q}"][k]["std"] for q in qs], marker="o", color=col, capsize=2)
                for q, xx in zip(qs, fx):
                    ax.annotate(f"q{q}", (xx, tab[f"gate_q{q}"][k]["mean"]), fontsize=6, xytext=(3, 3),
                                textcoords="offset points")
                ax.set_xlabel(PL.L(lang, "tier2_frac"), fontsize=8)
                ax.set_ylabel(PL.L(lang, k))
            fig.tight_layout()
            return fig
        PL.save_both(mk3, "e4_gate_sweep")
    lat = res.get("latency")
    if lat:
        pts = [("two_tier", tab["coupling_meta_two_tier"]["f1"]["mean"], lat["e2e_ms_per_window_two_tier"],
                {"en": "Two-tier (ours)", "uk": "Дворівневий (наш)"}),
               ("single", tab["coupling_meta_single"]["f1"]["mean"], lat["e2e_ms_per_window_single_tier_meta"],
                {"en": "Tier 1 + Tier 2 on all windows", "uk": "Рівень 1 + рівень 2 на всіх вікнах"}),
               ("o5", res["e3_o5_f1"], lat["e2e_ms_per_window_o5_fixed100_single"],
                {"en": "O5-style fixed W=100, all windows", "uk": "O5, фікс. W=100, усі вікна"}),
               ("t1", res["e3_t1_f1"], lat["t1_ms_per_window"], {"en": "Tier 1 alone", "uk": "Лише рівень 1"})]

        def mk2(lang):
            fig, ax = plt.subplots(figsize=(4.6, 3.0))
            for key, f1, ms, nm in pts:
                ax.scatter(ms, f1, s=30)
                ax.annotate(nm[lang], (ms, f1), fontsize=7, xytext=(4, 3), textcoords="offset points")
            xs = [p_[2] for p_ in pts]
            ax.set_xlim(0, max(xs) * 1.6)
            ax.set_xlabel(PL.L(lang, "latency"))
            ax.set_ylabel(PL.L(lang, "f1"))
            fig.tight_layout()
            return fig
        PL.save_both(mk2, "e4_accuracy_latency")


def main():
    if "--figs-only" in sys.argv:          # re-draw (e.g. after e3_latency.json exists)
        res = C.load_json(C.RESULTS / "e4_ablations.json")
        lat_p = C.RESULTS / "e3_latency.json"
        if lat_p.exists():
            res["latency"] = C.load_json(lat_p)
            C.save_json(res, C.RESULTS / "e4_ablations.json")
        figures(res)
        return
    tm = C.Timer()
    per_seed = {s: run_seed(s) for s in SEEDS}
    res = dict(per_seed=per_seed, summary=summarize(per_seed), env=C.env_info(),
               note="SYNTHETIC testbed; same protocol as E3 (test windows at 1-min stride; HGB, 5 classes).")
    lat_p = C.RESULTS / "e3_latency.json"
    if lat_p.exists():
        res["latency"] = C.load_json(lat_p)
    e3 = C.load_json(C.RESULTS / "e3_pipeline.json")["summary"]
    res["e3_o5_f1"] = e3["o5_fixed_single"]["f1"]["mean"]
    res["e3_t1_f1"] = e3["tier1_only_meta"]["f1"]["mean"]
    res["wall_s"] = tm.lap()
    C.save_json(res, C.RESULTS / "e4_ablations.json")
    figures(C.load_json(C.RESULTS / "e4_ablations.json"))
    C.log("E4 done")


if __name__ == "__main__":
    main()
