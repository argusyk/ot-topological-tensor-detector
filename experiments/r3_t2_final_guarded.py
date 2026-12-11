"""Runtime wrapper: the frozen experiments/r3_t2_final.py with the technical-failure policy installed
(experiments/t2_cp_guard.py; FROZEN_CONFIG "T2.technical_failure_policy").  The frozen script is imported and run
unchanged with the same arguments; the guard only refits non-finite CP fits (random init, same seed) and stops the
run if a refit is still non-finite.  Every refit is logged with seed, graph variant (meta = original Tier-1 window,
used by original / refined_t2 / single tiers / ablations; t1ref = refined Tier-1 window, used by refined_all) and
stage, to results/r3_t2_guard_s<seed>.json.
Run:  python experiments/r3_t2_final_guarded.py --seed 3 --go [--t1ref ...]      (same arguments as r3_t2_final.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C

import t2_cp_guard as G
import pipeline as P

G.install()
_build, _extend = P.build_variant, P.extend_variant
USED_BY = {"meta": ["original", "original_single", "refined_t2", "refined_t2_single", "abl_cascade_only",
                    "abl_features_only", "abl_original_rank"],
           "t1ref": ["refined_all", "refined_all_single"]}


def build_variant(seed, gvar, *a, **k):
    prev = dict(G.CONTEXT)
    G.CONTEXT.update(seed=seed, graph_variant=gvar, stage="build_variant (O5 rank selection, kept CP models)")
    try:
        return _build(seed, gvar, *a, **k)
    finally:
        G.CONTEXT.clear()
        G.CONTEXT.update(prev)


def extend_variant(seed, gvar="meta", *a, **k):
    G.CONTEXT.clear()
    G.CONTEXT.update(seed=seed, graph_variant=gvar, stage="extend_variant (CP models for ranks 1-12)")
    return _extend(seed, gvar, *a, **k)


P.build_variant, P.extend_variant = build_variant, extend_variant

import r3_t2_final as R3


def main():
    seed = None
    if "--seed" in sys.argv:
        seed = int(sys.argv[sys.argv.index("--seed") + 1])
    try:
        R3.main()
    finally:
        if seed is not None and "--aggregate" not in sys.argv:
            per = {}
            for r in G.LOG:
                per.setdefault(r.get("graph_variant", "?"), []).append(r)
            name = (C.CACHE / f"r3_t2_guard_devcheck_s{seed}.json") if "--dev-check" in sys.argv \
                else (C.RESULTS / f"r3_t2_guard_s{seed}.json")
            C.save_json(dict(seed=seed, n_refits=len(G.LOG), refits=G.LOG,
                             n_refits_per_graph_variant={g: len(v) for g, v in per.items()},
                             variants_using_graph_variant=USED_BY,
                             original_pipeline_refit=bool(per.get("meta"))), name)
            C.log(f"guard: {len(G.LOG)} refits {({g: len(v) for g, v in per.items()})}"
                  + ("  << REFIT ON THE ORIGINAL PIPELINE (meta window)" if per.get("meta") else ""))


if __name__ == "__main__":
    main()
