"""Print markdown tables of the T1 round results (used for results/ROUNDS_T1.md).
Run:  python experiments/r1_tier1_report.py [--round r1]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import d2common as C


def f(d, k, nd=3):
    if k not in d:
        return "–"
    v = d[k]
    if isinstance(v, dict):
        return f"{v['mean']:.{nd}f} ± {v['std']:.{nd}f}"
    return f"{v:.{nd}f}"


def variants_table(path, split="atk"):
    r = C.load_json(path)
    s = r["summary"]
    print(f"\n### {Path(path).name} — split {split}\n")
    print("| variant | AUROC | AUPRC | F1@thr | FPR | FPR drift | AUROC A | AUROC B | AUROC C | AUROC D | mean ŵ | sd ŵ (within seed) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for v in r["variants"]:
        d = s[v][split]
        print(f"| {v} | {f(d,'auroc')} | {f(d,'auprc')} | {f(d,'f1')} | {f(d,'fpr')} | {f(d,'fpr_drift')} | "
              f"{f(d,'auroc_stage1')} | {f(d,'auroc_stage2')} | {f(d,'auroc_stage3')} | {f(d,'auroc_stage4')} | "
              f"{f(d,'w_mean',1)} | {f(d,'w_std',1)} |")
    if split == "atk":
        print(f"\nbest fixed window on validation: {r['best_fixed_on_val']}\n")
        print("| variant | ΔAUPRC vs O4 meta (per seed) | ΔAUROC | ΔFPR | helps vs meta | ΔAUPRC vs heuristic | helps vs heur. | ΔAUPRC vs best fixed | helps vs best fixed |")
        print("|---|---|---|---|---|---|---|---|---|")
        for v, p in r["paired"].items():
            pm, ph, pf = p.get("vs_meta"), p.get("vs_heuristic"), p.get("vs_best_fixed")
            ps = lambda q: f"{q['auprc']['mean']:+.3f} ({', '.join(f'{x:+.3f}' for x in q['auprc']['per_seed'])})" if q else "–"
            print(f"| {v} | {ps(pm)} | {pm['auroc']['mean']:+.3f} | {pm['fpr']['mean']:+.3f} | {pm['helps']} | "
                  f"{ps(ph)} | {ph['helps']} | {ps(pf)} | {pf['helps']} |" if pm else f"| {v} | – |")


def diag_tables(path):
    r = C.load_json(path)
    s = r["oracle_summary"]
    print("\n### oracle schedules (pretrained encoder)\n")
    print("| schedule | AUROC (val day) | AUPRC (val day) | FPR (val day) | FPR drift | AUROC (dev-test) | AUPRC (dev-test) | FPR (dev-test) |")
    print("|---|---|---|---|---|---|---|---|")
    for k, v in s.items():
        a, t = v["atk"], v["test"]
        print(f"| {k} | {f(a,'auroc')} | {f(a,'auprc')} | {f(a,'fpr')} | {f(a,'fpr_drift')} | {f(t,'auroc')} | "
              f"{f(t,'auprc')} | {f(t,'fpr')} |")
    print("\n### hypergradient (direct path, ∂L_out/∂log w)\n")
    print("| probe | group | n blocks | share of blocks | median abs | mean | frac. negative | share of Σg² | median abs inner path |")
    print("|---|---|---|---|---|---|---|---|---|")
    for key, g in r["hypergrad_summary"].items():
        for gn, v in g.items():
            if gn == "inner_over_direct_med":
                continue
            fm = lambda k, nd=3, e=False: (f"{v[k][0]:.2e} ± {v[k][1]:.1e}" if e else f"{v[k][0]:.{nd}f} ± {v[k][1]:.{nd}f}")
            print(f"| {key} | {gn} | {v['n'][0]:.0f} | {fm('share_blocks')} | {fm('med_abs_direct', e=True)} | "
                  f"{fm('mean_direct', e=True)} | {fm('frac_neg_direct', 2)} | {fm('share_sum_sq')} | "
                  f"{fm('med_abs_inner', e=True)} |")
        io = g["inner_over_direct_med"]
        print(f"| {key} | inner/direct (median abs) | | | {io[0]:.4f} ± {io[1]:.4f} | | | | |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default="r1")
    a = ap.parse_args()
    p = C.RESULTS / f"{a.round}_tier1_diag.json"
    if p.exists():
        diag_tables(p)
    p = C.RESULTS / f"{a.round}_tier1_variants.json"
    if p.exists():
        variants_table(p, "atk")
        variants_table(p, "test")


if __name__ == "__main__":
    main()
