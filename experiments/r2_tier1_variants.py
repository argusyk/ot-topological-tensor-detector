"""R2 / T1: refinement of the R1 components that helped (synthetic testbed, seeds 0-2 only).

Pre-registered in results/ROUNDS_T1.md, section 2.1 (written before any R2 run). Reuses the R1 code
(experiments/r1_tier1_variants.py) with ROUND = "r2"; R1 results (baselines and R1 variants) are read from the
R1 cache for the comparisons.
  fixed5, fixed15   grid-edge check of the best fixed window (w = 10 was the smallest R1 grid value)
  fixed1-3          second grid-edge check (fixed 5 > fixed 10; ROUNDS_T1.md 2.5)
  d10, d30          T1-d with larger false-alarm weight mu = 10 / 30
  acd               a + c + d (episodic meta-CUSUM + FA outer loss, mu = mu* chosen on validation)
  ad                a + d   (episodic meta-training + FA outer loss, mu = mu*)
  cd                c + d   (meta-CUSUM + FA outer loss, mu = mu*)
mu* = argmax of the mean validation AUPRC over d03, d3, d10, d30 (pass with --mu-star after phase 1).
Outputs: results/cache/r2t1_s<seed>_<variant>.*; with --aggregate: results/r2_tier1_variants.json and figures
r2_t1_variants_*.
Run:  phase 1  python experiments/r2_tier1_variants.py --seeds 0 --variants fixed5 fixed15 d10 d30
      phase 2  python experiments/r2_tier1_variants.py --seeds 0 --variants acd ad cd --mu-star <mu*>
      then     python experiments/r2_tier1_variants.py --aggregate
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_tier1_variants as R1  # noqa: E402
import r1_tier1_common as RC  # noqa: E402
import d2common as C

import tier1 as T1

R1.ROUND = "r2"
R2_BASE = ["fixed1", "fixed2", "fixed3", "fixed5", "fixed15"]   # fixed1-3: ROUNDS_T1.md 2.5
R2_NEW = ["d10", "d30", "acd", "ad", "cd"]
R1.BASE.extend(R2_BASE)
R1.SPEC.update({
    "d10": dict(pol="lstm", n_in=2, ep=False, mu=10.0),
    "d30": dict(pol="lstm", n_in=2, ep=False, mu=30.0),
    "acd": dict(pol="mcusum", ep=True, mu=None),           # mu set from --mu-star
    "ad": dict(pol="lstm", n_in=2, ep=True, mu=None),      # mu set from --mu-star
    "cd": dict(pol="mcusum", ep=False, mu=None),           # mu set from --mu-star
})
R1.NAMES["en"].update({"fixed1": "fixed 1", "fixed2": "fixed 2", "fixed3": "fixed 3", "fixed5": "fixed 5", "fixed15": "fixed 15", "d10": "d: FA loss μ=10",
                       "d30": "d: FA loss μ=30", "acd": "a+c+d", "ad": "a+d", "cd": "c+d"})
R1.NAMES["uk"].update({"fixed1": "фікс. 1", "fixed2": "фікс. 2", "fixed3": "фікс. 3", "fixed5": "фікс. 5", "fixed15": "фікс. 15", "d10": "d: FA-втрата μ=10",
                       "d30": "d: FA-втрата μ=30", "acd": "a+c+d", "ad": "a+d", "cd": "c+d"})
# R1 variants shown next to the R2 ones in the aggregate (read from the R1 cache)
R1_SHOWN = ["fixed10", "fixed25", "fixed50", "fixed100", "fixed200", "heuristic", "meta", "nometa", "o4x",
            "a", "d03", "d3", "c", "c_init", "b", "abd", "ac"]


def paired(per, seeds, v, ref):
    """Decision rule of ROUNDS_T1.md section 0 (paired by seed, attack-train day)."""
    import numpy as np
    out = {}
    for k in ("auprc", "auroc", "fpr"):
        d = [per[v][s]["atk"][k] - per[ref][s]["atk"][k] for s in seeds]
        out[k] = dict(mean=float(np.mean(d)), per_seed=d, n_pos=int(sum(x > 0 for x in d)))
    out["helps"] = bool(out["auprc"]["mean"] > 0 and out["auprc"]["n_pos"] >= 2 and out["auroc"]["mean"] >= -0.01
                        and out["fpr"]["mean"] <= 0.01)
    return out


def extra_comparisons(out):
    """R2 comparisons not made by the R1 aggregate: combinations against each of their parts."""
    per, seeds, have = out["per_seed"], out["seeds"], set(out["variants"])
    # JSON round trip turns seed keys into strings
    key = (lambda s: str(s)) if per and isinstance(next(iter(next(iter(per.values())))), str) else (lambda s: s)
    per2 = {v: {s: per[v][key(s)] for s in seeds} for v in per}
    mu_tag = {0.3: "d03", 3.0: "d3", 10.0: "d10", 30.0: "d30"}
    extra = {}
    for v, parts in (("acd", ["ac", "d"]), ("ad", ["a", "d"]), ("cd", ["c", "c_init", "d"])):
        if v not in have:
            continue
        mu = per2[v][seeds[0]].get("spec", {}).get("mu")
        refs = [mu_tag.get(mu, "") if p == "d" else p for p in parts]
        extra[v] = {f"vs_{r}": paired(per2, seeds, v, r) for r in refs if r in have}
        extra[v]["mu_star"] = mu
    # d family against the O4 reference and the best fixed window
    for v in ("d10", "d30"):
        if v in have:
            extra[v] = {"vs_meta": paired(per2, seeds, v, "meta")}
    return extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=RC.SEEDS_DEV)
    ap.add_argument("--variants", nargs="*", default=R2_BASE + ["d10", "d30"])
    ap.add_argument("--mu-star", type=float, default=None, help="FA weight for ad / cd (chosen on validation)")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    cfg = dict(T1.DEFAULT_CFG)
    for v in ("acd", "ad", "cd"):
        if v in a.variants and not a.aggregate:
            if a.mu_star is None:
                ap.error(f"variant {v} needs --mu-star")
            R1.SPEC[v]["mu"] = a.mu_star
    if a.aggregate:
        fixed = sorted(R1_SHOWN[:5] + R2_BASE, key=lambda v: float(v[5:]))
        order = fixed + R1_SHOWN[5:] + R2_NEW
        out = R1.aggregate(a.seeds, order)
        out["paired_r2"] = extra_comparisons(out)
        C.save_json(out, C.RESULTS / "r2_tier1_variants.json")
        C.log(f"aggregated {len(out['variants'])} variants; best fixed on validation: {out['best_fixed_on_val']}")
    else:
        for s in a.seeds:
            R1.run_seed(s, a.variants, cfg)
    C.log("r2_tier1_variants done")


if __name__ == "__main__":
    main()
