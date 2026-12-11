"""Round R2, track T2 - selection with the R2 rule and development report.

Posterior sets (results/cache/r1t2_s<seed>_<variant>.npz or the combined R1 file):
  R12 (= E3 features, original R*), R4 (validation-chosen rank), poll (v1 polling features, R1),
  poll2 (v2 polling features), poll2_R4 (v2 + R = 4).
Cascade families and grids as in R1 (E3 cascade, single tier, KC-a, KC-b, KC-c).
R2 rule (pre-registered in results/ROUNDS_T2.md): maximise pooled LOCO F1 subject to validation-day FPR <= 0.01
and LOCO FPR on normal windows outside campaign spans (first stage start .. last stage end + 10 min) <= 0.01.
The R1 rule's choice is reported as well.  Output: results/r2_t2.json.   Run: python experiments/r2_t2_analyse.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C
C.setup_threads(2)

import numpy as np

import campaign as CA
import pipeline as P
import r1_t2_analyse as RA
import testbed as tb

SEEDS = RA.SEEDS
FEATS = {"base": "R12", "R4": "R4", "poll": "poll", "poll2": "poll2", "poll2_R4": "poll2_R4"}
FPR_VAL, FPR_OUT, SPAN_AFTER_S = 0.01, 0.01, 600


def load_all(seed):
    z, info = RA.load(seed)
    for v in FEATS.values():                     # R2 variants live in per-variant caches
        f = C.CACHE / f"r1t2_s{seed}_{v}.npz"
        if f"p_{v}_atk" not in z and f.exists():
            zc = np.load(f)
            for k in ("atk", "val", "test"):
                z[f"p_{v}_{k}"] = zc[k]
    return z, info


def span_mask(ds, steps, split="train"):
    t = (np.asarray(steps) + 1) * tb.STEP
    m = np.zeros(len(t), bool)
    for c in ds["meta"]["campaigns"]:
        if c["split"] != split:
            continue
        a = min(s[1] for s in c["stages"])
        b = max(s[2] for s in c["stages"]) + SPAN_AFTER_S
        m |= (t >= a) & (t <= b)
    return m


def val_counts2(D, var, name, prm):
    c_loco, c_val, c_out, gate_frac, per_seed = np.zeros(4), np.zeros(4), np.zeros(2), [], []
    for s in SEEDS:
        z, ds = D[s]["z"], D[s]["ds"]
        a, st, g = RA.run_method(z, var, "atk", RA.method_of(name), prm)
        y = ds["lab_step"][z["steps_atk"]]
        cl = CA.counts(y, a)
        out = (y == 0) & ~D[s]["span"]
        c_out += [(a & out).sum(), out.sum()]
        av, _, _ = RA.run_method(z, var, "val", RA.method_of(name), prm)
        c_val += CA.counts(ds["lab_step"][z["steps_val"]], av)
        c_loco += cl
        gate_frac.append(float(g.mean()))
        per_seed.append(CA.f1_from(cl)["f1"])
    r = CA.f1_from(c_loco)
    return dict(loco_f1=r["f1"], loco_precision=r["precision"], loco_recall=r["recall"], loco_fpr=r["fpr"],
                loco_fpr_outside_spans=float(c_out[0] / max(c_out[1], 1)), val_fpr=CA.f1_from(c_val)["fpr"],
                loco_frac_tier2=float(np.mean(gate_frac)), loco_f1_per_seed=per_seed)


KEYS2 = RA.KEYS + ["fpr_outside_spans", "fpr_inside_spans", "fpr_clean_support", "fpr_malicious_support",
                   "frac_inspan_normal_with_malicious_support", "frac_normal_with_malicious_support"]


def agg2(rows):
    out = {}
    for k in KEYS2:
        vals = [rows[s][k] for s in rows if rows[s].get(k) is not None and np.isfinite(rows[s][k])]
        if vals:
            mu, sd = C.mean_std(vals)
            out[k] = dict(mean=mu, std=sd, n=len(vals))
    return out


def detail(D, var, name, prm, split):
    rows = {}
    for s in SEEDS:
        z, ds = D[s]["z"], D[s]["ds"]
        a, st, g = RA.run_method(z, var, split, RA.method_of(name), prm)
        camps = [c for c in ds["meta"]["campaigns"] if c["split"] == {"atk": "train", "test": "test"}.get(split, "-")]
        rows[s] = CA.evaluate_segment(ds, z[f"steps_{split}"], a, st, g, camps, w=D[s]["w"])
    return rows


QS = (0, 50, 70, 80, 90, 95, 99)


def pareto(D, var, kcb):
    """Accuracy vs Tier-2 load: E3 cascade with gate quantile q (q = 0 is the single tier) and KC-b with the
    chosen tau / theta_low and q_lo in {0, 50, 80} - on LOCO and on the development test period."""
    pts = []
    cfgs = [("gate", dict(q_hi=q), "base") for q in QS]
    if kcb is not None:
        cfgs += [("kcb", dict(kcb, q_lo=q), "kcb") for q in (0, 50, 80)]
    for fam, prm, meth in cfgs:
        row = dict(family=fam, params=prm)
        for split in ("atk", "test"):
            rr = detail(D, var, meth if meth != "base" else "base", prm, split)
            g = agg2(rr)
            row[split] = {k: g[k]["mean"] for k in ("f1", "fpr", "fpr_outside_spans", "frac_tier2", "recall_stage2")
                          if k in g}
            row[split + "_std"] = {k: g[k]["std"] for k in ("f1", "frac_tier2") if k in g}
        pts.append(row)
    return pts


def adm_r2(v):
    return v["val_fpr"] <= FPR_VAL and v["loco_fpr_outside_spans"] <= FPR_OUT


def adm_r1(v):
    return v["loco_fpr"] <= RA.FPR_MAX and v["val_fpr"] <= RA.FPR_MAX


def pick(rows, rule):
    adm = [r for r in rows if rule(r)]
    return max(adm, key=lambda r: (round(r["loco_f1"], 4), -r["loco_frac_tier2"])) if adm else None


def figures(res):
    """Accuracy vs Tier-2 load (Pareto view) for the original features and the chosen refined features."""
    import matplotlib.pyplot as plt
    import plotting as PL
    par = res.get("pareto")
    if not par:
        return
    chosen = res["chosen"]["key"].split("/")[0]
    desc = {"en": {"poll2_R4": "CP rank 4 + polling conformance", "poll2": "polling conformance", "R4": "CP rank 4",
                   "poll": "polling conformance v1"},
            "uk": {"poll2_R4": "ранг CP 4 + відповідність циклу опитування", "poll2": "відповідність циклу опитування",
                   "R4": "ранг CP 4", "poll": "відповідність циклу опитування v1"}}
    names = {lg: {"base": ("original features (E3)" if lg == "en" else "початкові ознаки (E3)"),
                  chosen: ("refined features" if lg == "en" else "уточнені ознаки")
                  + (f" ({desc[lg][chosen]})" if chosen in desc[lg] else "")} for lg in ("en", "uk")}
    cols = {"base": "#7f7f7f", chosen: "#1f77b4"}

    def mk(lang):
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
        for ax, split, ttl in ((axs[0], "atk", {"en": "validation (LOCO)", "uk": "валідація (LOCO)"}),
                               (axs[1], "test", {"en": "development test", "uk": "тест розробки"})):
            for fv, pts in par.items():
                g = [p for p in pts if p["family"] == "gate"]
                ax.plot([p[split]["frac_tier2"] for p in g], [p[split]["f1"] for p in g], "o-", color=cols[fv], ms=3.5,
                        label=names[lang][fv] + (", gate sweep" if lang == "en" else ", зміна порогу шлюзу"))
                for p in g:
                    q = p["params"]["q_hi"]
                    if q in (0, 90, 99):
                        up = fv != "base"
                        ax.annotate(f"q{q}", (p[split]["frac_tier2"], p[split]["f1"]), fontsize=6,
                                    xytext=(-4 if up else 3, 5 if up else -9), textcoords="offset points",
                                    color=cols[fv], ha="right" if up else "left")
                k = [p for p in pts if p["family"] == "kcb"]
                if k:
                    ax.plot([p[split]["frac_tier2"] for p in k], [p[split]["f1"] for p in k], "s", color=cols[fv],
                            mfc="white", ms=5, label=names[lang][fv] + (", risk-adaptive gate (KC-b)" if lang == "en"
                                                                         else ", ризик-адаптивний шлюз (KC-b)"))
            ax.text(0.02, 0.97, ttl[lang], transform=ax.transAxes, va="top", fontsize=8, color="0.3")
            ax.set_xlabel(PL.L(lang, "tier2_frac"))
            ax.set_xlim(0, 1.05)
        axs[0].set_ylabel("F1")
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        return fig

    PL.save_both(mk, "r2_t2_pareto")


def main():
    if "--figs-only" in sys.argv:
        figures(C.load_json(C.RESULTS / "r2_t2.json"))
        return
    tm = C.Timer()
    D = {}
    for s in SEEDS:
        z, info = load_all(s)
        ds = tb.get_dataset(s)
        D[s] = dict(z=z, info=info, ds=ds, span=span_mask(ds, z["steps_atk"]), w=P.t1_window(s, "meta"))
    feats = {k: v for k, v in FEATS.items() if all(f"p_{v}_atk" in D[s]["z"] for s in SEEDS)}
    C.log(f"feature sets available: {list(feats)}")
    res = dict(rule=dict(fpr_val=FPR_VAL, fpr_outside_spans=FPR_OUT, span_after_s=SPAN_AFTER_S), seeds=SEEDS,
               features=feats)
    search = {}
    for fv, var in feats.items():
        for name, grid in RA.GRIDS.items():
            rows = [dict(params=prm, **val_counts2(D, var, name, prm)) for prm in grid]
            b2, b1 = pick(rows, adm_r2), pick(rows, adm_r1)
            search[f"{fv}/{name}"] = dict(n_configs=len(rows), n_admissible_r2=sum(adm_r2(r) for r in rows),
                                          best=b2, best_r1_rule=b1,
                                          best_unconstrained=max(rows, key=lambda r: r["loco_f1"]))
            b = b2 or {}
            C.log(f"  {fv:8s}/{name:6s}: {search[f'{fv}/{name}']['n_admissible_r2']}/{len(rows)} adm.; "
                  f"best LOCO F1={b.get('loco_f1', float('nan')):.3f} FPRout={b.get('loco_fpr_outside_spans', float('nan')):.4f}"
                  f" valFPR={b.get('val_fpr', float('nan')):.4f} load={b.get('loco_frac_tier2', float('nan')):.2f} {b.get('params')}")
    res["search"] = search
    det = {}
    for key, s_ in search.items():
        if s_["best"] is None:
            continue
        fv, name = key.split("/")
        prm = s_["best"]["params"]
        lo = detail(D, feats[fv], name, prm, "atk")
        va = detail(D, feats[fv], name, prm, "val")
        te = detail(D, feats[fv], name, prm, "test")
        det[key] = dict(params=prm, loco=agg2(lo), val_day=agg2(va), test_dev=agg2(te), test_dev_per_seed=te)
        t = det[key]["test_dev"]
        C.log(f"  DEV TEST {key:15s}: F1={t['f1']['mean']:.3f}±{t['f1']['std']:.3f} FPR={t['fpr']['mean']:.4f} "
              f"FPR(R2)={t.get('fpr_maintenance', {}).get('mean', float('nan')):.4f} "
              f"rec A/B/C/D={t['recall_stage1']['mean']:.2f}/{t['recall_stage2']['mean']:.2f}/"
              f"{t['recall_stage3']['mean']:.2f}/{t['recall_stage4']['mean']:.2f} mF1={t['stage_macro_f1']['mean']:.3f} "
              f"T2={t['frac_tier2']['mean']:.2f} noA rec={t.get('recall_campaigns_without_A', {}).get('mean', float('nan')):.3f} "
              f"FPRout={t['fpr_outside_spans']['mean']:.4f} FPRclean={t['fpr_clean_support']['mean']:.4f}")
    res["details"] = det
    fam = [(k, v["best"]) for k, v in search.items() if v["best"] is not None]
    k_best, b_best = max(fam, key=lambda kv: (round(kv[1]["loco_f1"], 4), -kv[1]["loco_frac_tier2"]))
    fam1 = [(k, v["best_r1_rule"]) for k, v in search.items() if v["best_r1_rule"] is not None]
    k1, b1 = max(fam1, key=lambda kv: (round(kv[1]["loco_f1"], 4), -kv[1]["loco_frac_tier2"]))
    res["chosen"] = dict(key=k_best, params=b_best["params"], loco_f1=b_best["loco_f1"])
    res["chosen_r1_rule"] = dict(key=k1, params=b1["params"], loco_f1=b1["loco_f1"])
    for tag, key, prm in (("chosen_r1_rule", k1, b1["params"]),):
        if key not in det or det[key]["params"] != prm:
            fv, name = key.split("/")
            res[tag]["test_dev"] = agg2(detail(D, feats[fv], name, prm, "test"))
    # accuracy / Tier-2-load trade-off for the original and the chosen feature set
    fv_c, name_c = k_best.split("/")
    kcb = search.get(f"{fv_c}/kcb", {}).get("best")
    kcb_p = {k: v for k, v in kcb["params"].items() if k != "q_lo"} if kcb else None
    res["pareto"] = {fv: pareto(D, feats[fv], kcb_p) for fv in dict.fromkeys(["base", fv_c])}
    # gap-window labelling artefact (attack-train day and development test, all seeds)
    art = {}
    for split, cs in (("atk", "train"), ("test", "test")):
        rows = []
        for s in SEEDS:
            z, ds = D[s]["z"], D[s]["ds"]
            st = z[f"steps_{split}"]
            y = ds["lab_step"][st]
            camps = [c for c in ds["meta"]["campaigns"] if c["split"] == cs]
            sp = CA.span_mask(ds, st, camps)
            mal = CA.malicious_in_support(ds, st, D[s]["w"]) > 0
            n = y == 0
            rows.append(dict(frac_normal_in_spans=float((n & sp).sum() / n.sum()),
                             frac_inspan_normal_with_malicious_support=float(mal[n & sp].mean()),
                             frac_outspan_normal_with_malicious_support=float(mal[n & ~sp].mean()),
                             frac_normal_with_malicious_support=float(mal[n].mean())))
        art[split] = {k: dict(zip(("mean", "std"), C.mean_std([r[k] for r in rows]))) for k in rows[0]}
    res["labelling_artefact"] = art
    C.log(f"artefact: {art}")
    C.log(f"R2 chosen (R2 rule): {k_best} {b_best['params']} LOCO F1={b_best['loco_f1']:.3f}")
    C.log(f"R2 chosen (R1 rule): {k1} {b1['params']} LOCO F1={b1['loco_f1']:.3f}")
    res["wall_s"] = tm.lap()
    res["env"] = C.env_info()
    res["note"] = ("SYNTHETIC testbed, development seeds 0-2; selection on LOCO + validation day only; test_dev = "
                   "development test period (reported, not used for choosing).")
    C.save_json(res, C.RESULTS / "r2_t2.json")
    figures(C.load_json(C.RESULTS / "r2_t2.json"))
    C.log("R2 T2 analysis done")


if __name__ == "__main__":
    main()
