"""Render markdown tables of the main results from the experiment JSON files (no new computation).
Prints to stdout (UTF-8); redirect to a file if a document needs the tables."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import d2common as C

R = C.RESULTS


def ms(d, k, nd=3, pct=False):
    if k not in d or d[k] is None:
        return "–"
    v = d[k]
    if isinstance(v, dict):
        m, s = v.get("mean"), v.get("std")
        if m is None:
            return "–"
        if pct:
            return f"{100 * m:.{nd - 2}f} ± {100 * (s or 0):.{nd - 2}f}"
        return f"{m:.{nd}f} ± {(s or 0):.{nd}f}"
    if pct:
        return f"{100 * v:.{nd - 2}f}"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def table(rows, cols, head):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, d in rows:
        out.append("| " + name + " | " + " | ".join(ms(d, k, nd, pct) for k, nd, pct in cols) + " |")
    return "\n".join(out)


def e2():
    s = C.load_json(R / "e2_tier1.json")["summary"]
    cols = [("auroc", 3, False), ("auprc", 3, False), ("f1", 3, False), ("best_f1_oracle", 3, False),
            ("fpr", 3, False), ("fpr_drift", 3, False), ("fpr_stationary", 3, False), ("fpr_post_r3", 3, False),
            ("w_mean", 1, False), ("w_std", 1, False)]
    head = ["variant", "AUROC", "AUPRC", "F1@thr99", "best-F1 (oracle)", "FPR", "FPR drift ±10 min",
            "FPR stationary", "FPR after R3", "mean ŵ [steps]", "within-seed sd ŵ"]
    t1 = table([(v, s[v]) for v in s], cols, head)
    cols2 = [(f"auroc_stage{i}", 3, False) for i in (1, 2, 3, 4)] + [(f"recall_stage{i}", 3, False) for i in (1, 2, 3, 4)]
    head2 = ["variant"] + [f"AUROC {x}" for x in "ABCD"] + [f"recall {x}" for x in "ABCD"]
    t2 = table([(v, s[v]) for v in s], cols2, head2)
    cols3 = [("w_near_shift", 1, False), ("w_far", 1, False), ("w_attack", 1, False), ("w_normal", 1, False),
             ("t_train_s", 1, False), ("t_score_s", 1, False)]
    head3 = ["variant", "ŵ near shifts", "ŵ far from shifts", "ŵ attack steps", "ŵ normal steps",
             "train time [s]", "scoring time [s]"]
    t3 = table([(v, s[v]) for v in s if v in ("meta", "nometa", "heuristic")], cols3, head3)
    return t1, t2, t3


def e3():
    d = C.load_json(R / "e3_pipeline.json")
    s = d["summary"]
    cols = [("precision", 3, False), ("recall", 3, False), ("f1", 3, False), ("fpr", 4, False),
            ("fpr_drift", 4, False), ("fpr_post_r3", 4, False), ("stage_macro_f1", 3, False),
            ("campaign_detection_rate", 3, False), ("campaign_early_rate", 3, False),
            ("campaign_mean_delay_min", 1, False), ("frac_tier2", 3, False)]
    head = ["method", "P", "R", "F1", "FPR", "FPR drift", "FPR after R3", "stage macro-F1", "campaign det.",
            "early (before C)", "delay [min]", "frac. to Tier 2"]
    t1 = table([(m, s[m]) for m in s], cols, head)
    cols2 = [(f"recall_stage{i}", 3, False) for i in (1, 2, 3, 4)] + [("stage_macro_f1_attack", 3, False)]
    t2 = table([(m, s[m]) for m in s], cols2, ["method", "recall A", "recall B", "recall C", "recall D",
                                                "macro-F1 (attack stages)"])
    info = d["info"]
    rs = "\n".join(f"- seed {k}: R* = {v['rank_selection']['r_star']}, R_CORCONDIA = {v['rank_selection']['r_cc']}, "
                   f"fraction of test windows to Tier 2 = {v['frac_tier2']:.3f}" for k, v in info.items())
    rows = d.get("rank_stability") or []
    rt = ["| period, 6-h chunk (start [h]) | R* (λ=0.1) | R* (λ=1) | R* (λ=10) | R_CORCONDIA |", "|---|---|---|---|---|"]
    for r in rows:
        rt.append(f"| {r.get('period', '')} {r.get('chunk', '')} ({r.get('t_start_h', 0):.0f}) | {r.get('r_star')} | {r.get('r_star_lam1')} | "
                  f"{r.get('r_star_lam10')} | {r.get('r_cc')} |")
    return t1, t2, rs, "\n".join(rt)


def e4():
    d = C.load_json(R / "e4_ablations.json")
    s = d["summary"]
    cols = [("f1", 3, False), ("precision", 3, False), ("recall", 3, False), ("fpr", 4, False),
            ("stage_macro_f1", 3, False), ("campaign_detection_rate", 3, False), ("campaign_early_rate", 3, False),
            ("frac_tier2", 3, False)]
    head = ["variant", "F1", "P", "R", "FPR", "stage macro-F1", "campaign det.", "early", "frac. to Tier 2"]
    return (table([(k, s[k]) for k in s], cols, head),)


def latency():
    d = C.load_json(R / "e3_latency.json")
    keys = ["t1_encoder_ms_per_step", "t1_policy_ms_per_call", "t1_ms_per_step", "t1_ms_per_window",
            "t2_ms_per_window_meta", "t2_ms_per_window_fixed100", "t2_ms_per_window_fixed200", "frac_windows_tier2",
            "e2e_ms_per_window_two_tier", "e2e_ms_per_window_single_tier_meta", "e2e_ms_per_window_o5_fixed100_single",
            "mean_w_meta_test", "cpu_percent_before", "cpu_percent_after"]
    out = ["| quantity | value |", "|---|---|"] + [f"| {k} | {d[k]:.3f} |" for k in keys if k in d]
    return ("\n".join(out),)


def e5():
    d = C.load_json(R / "e5_risk.json")
    a = d["aggregate_D"]
    out = ["| quantity (test stages D, all seeds) | value |", "|---|---|"] + \
          [f"| {k} | {v:.4f} |" if isinstance(v, float) else f"| {k} | {v} |" for k, v in a.items()]
    rows = ["| seed | campaign | D kind | RS_corr before D | RS_corr during D | RS_orig before D | RS_orig during D | "
            "P_DoS before | P_DoS during |", "|---|---|---|---|---|---|---|---|---|"]
    for sd, lst in d["per_seed"].items():
        for r in lst:
            if "d_rs_corr" in r:
                rows.append(f"| {sd} | {r['cid']} | {r['d_kind']} | {r['rs_corr_before_D']:.3f} | "
                            f"{r['rs_corr_during_D']:.3f} | {r['rs_orig_before_D']:.3f} | {r['rs_orig_during_D']:.3f} | "
                            f"{r['P_dos_before_D']:.3f} | {r['P_dos_during_D']:.3f} |")
    return "\n".join(out), "\n".join(rows)


def e6():
    d = C.load_json(R / "e6_adversarial.json")
    sm = d["summary"]
    cols = [("recall_C", 3, False), ("recall_C_first10min", 3, False), ("recall_all", 3, False), ("fpr", 4, False),
            ("auroc_C", 3, False), ("w_mean_C", 1, False), ("w_mean_injection", 1, False), ("recall_injection", 3, False)]
    head = ["data / defence", "recall C (steps)", "recall C first 10 min", "recall all attack steps", "FPR",
            "AUROC C vs normal", "mean ŵ in C", "mean ŵ in A1 interval", "recall in A1 interval"]
    rows = []
    for tag in ("without_a1", "with_a1"):
        for dfn, v in sm["a1"][tag].items():
            rows.append((f"{tag} / {dfn}", v))
    t1 = table(rows, cols, head)
    cols2 = [("recall_two_tier", 3, False), ("recall_hgb_all_windows", 3, False), ("recall_lr_landscape", 3, False),
             ("da_inf_median", 4, False), ("da_inf_p90", 4, False), ("dL_inf_median", 4, False), ("dL_inf_max", 4, False),
             ("frac_dL_le_da", 3, False), ("frac_attack_windows_certified_at_actual_da", 3, False)]
    head2 = ["budget", "two-tier recall", "HGB recall (all windows)", "LR-landscape recall", "median ‖Δa‖∞",
             "p90 ‖Δa‖∞", "median ‖ΔL1‖∞", "max ‖ΔL1‖∞", "frac. ‖ΔL1‖∞ ≤ ‖Δa‖∞", "frac. certified at measured ‖Δa‖∞"]
    t2 = table([(f"{100 * r['budget']:.0f} %", r) for r in sm["a2"]], cols2, head2)
    t3 = ["| ε | certified accuracy |", "|---|---|"] + [f"| {r['eps']:g} | {ms(r, 'certified_accuracy')} |"
                                                       for r in sm["cert"]]
    t4 = ["| clean metric (test windows, binary) | value |", "|---|---|"] + [f"| {k} | {ms(sm['clean'], k, 4)} |"
                                                                          for k in sm["clean"]]
    out = [t1, t2, "\n".join(t3), "\n".join(t4)]
    for extra, label in (("e6_a1_heuristic.json", "A1 against the heuristic window"),):
        if (R / extra).exists():
            h = C.load_json(R / extra)["summary"]["a1"]
            rows_h = [(f"{tag} / {dfn}", v) for tag in ("without_a1", "with_a1") for dfn, v in h[tag].items()]
            out.append(f"{label}\n\n" + table(rows_h, cols, head))
    if (R / "e6_cert_variants.json").exists():
        cv = C.load_json(R / "e6_cert_variants.json")
        eps = cv["eps"]
        hd = ["certified LR", "accuracy", "balanced acc.", "‖w‖₁"] + [f"cert. acc. ε={e:g}" for e in eps[1:]]
        lines = ["| " + " | ".join(hd) + " |", "|" + "---|" * len(hd)]
        for name, r in cv["summary"].items():
            lines.append(f"| {name} | {ms(r, 'accuracy')} | {ms(r, 'balanced_accuracy')} | {ms(r, 'w_l1', 1)} | "
                         + " | ".join(f"{c['mean']:.3f} ± {c['std']:.3f}" for c in r["certified_accuracy"][1:]) + " |")
        out.append("\n".join(lines))
    return tuple(out)


def e8():
    d = C.load_json(R / "e8_hai.json")
    s = d["summary"]
    cols = [("auroc", 3, False), ("auprc", 3, False), ("f1", 3, False), ("precision", 3, False),
            ("recall", 3, False), ("best_f1_oracle", 3, False), ("fpr", 4, False), ("event_recall", 3, False),
            ("event_mean_delay_s", 1, False), ("w_mean", 1, False), ("w_std", 1, False), ("w_attack", 1, False),
            ("w_normal", 1, False)]
    head = ["method", "AUROC", "AUPRC", "F1@val-thr", "P", "R", "best-F1 (oracle)", "point FPR",
            "event recall (14 events)", "mean delay [s]", "mean ŵ [s]", "within-seed sd ŵ", "ŵ attack", "ŵ normal"]
    rows = [(v, s[v]) for v in s] + [(k + " (single run)", v) for k, v in d["baselines"].items()]
    info = d["data"]
    txt = (f"train {info['n_train']} s, test {info['n_test']} s, tags kept {info['n_tags_kept']}/{info['n_tags_total']}, "
           f"test attack fraction {info['test_attack_frac']:.4f}, events {info['n_events']}; dropped: "
           + ", ".join(info["dropped"]))
    return table(rows, cols, head), txt


def main():
    parts = []
    for name, fn in (("E2", e2), ("E3", e3), ("E3 latency (exclusive)", latency), ("E4", e4), ("E5", e5),
                     ("E6", e6), ("E8 (HAI 23.05, real data)", e8)):
        try:
            res = fn()
        except FileNotFoundError:
            continue
        parts.append(f"## {name}\n")
        parts += [x + "\n" for x in res]
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(parts))


if __name__ == "__main__":
    main()
