"""POST HOC feature ablation of the frozen SINGLE-TIER refined variants (follow-up to the post hoc cascade ablation
experiments/r3_t2_ablation_posthoc.py; used for no selection).

Question: the cascade ablation (refined_all / refined_t2 with the KC-b cascade NOT re-tuned) cannot separate the
effect of the removed features from the KC-b gate re-opening after false alarms.  Here the same ablations are run for
the single-tier variants of the frozen final pipeline, which have no gate:
  r3_t2_final.run_seed: cfgs[tag + "_single"] = dict(rank=rf["rank"], poll=rf["poll"],
                                                    cascade=dict(family="single", q_hi=0))
  -> r3_t2_final.cascade -> campaign.cascade_base(z, thr[0] = -1e18, proba): Tier 2 (argmax) on every window.
Variants on the final seeds 3-7, each full / no_topo / no_poll:
  refined_all_single (refined Tier-1 window, graph variant t1ref), refined_t2_single (O4-meta window, graph meta).
The per-seed computation IS the existing ablation's run_seed, imported unchanged: same cached features, same polling
v2 recomputation, same feature assembly, same Tier-2 HGB retraining (r3_t2_final.fit_predict) on the reduced set.
The only change, made at run time and only inside this process, is that r3_t2_final.frozen() returns the frozen
refined configuration with its cascade spec replaced by the frozen single-tier spec above.  The unablated single-tier
rows are checked against refined_all_single / refined_t2_single in results/r3_t2_s<seed>.json (all stored keys).
Paired differences ablation - full use the same bootstrap (r3_t2_final.bootstrap_diff) as the cascade ablation.
Secondary (descriptive): per-seed effect difference cascade-ablation-effect - single-tier-ablation-effect, from the
per-seed rows of results/r3_t2_ablation_posthoc.json, with the same bootstrap.
Run:  python experiments/r3_t2_ablation_single_posthoc.py      Output: results/r3_t2_ablation_single_posthoc.json
"""
from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C
C.setup_threads(2)

import numpy as np

import r3_t2_ablation_posthoc as AB      # cascade ablation: run_seed, KEYS (imports r3_t2_final, r3_t2_coupling)
import r3_t2_final as R3

SINGLE = dict(family="single", q_hi=0)   # frozen single-tier spec, r3_t2_final.run_seed (cfgs[tag + "_single"])
BASES = ("refined_all", "refined_t2")
TAGS = ("_no_topo", "_no_poll")
_FROZEN, _LOG = R3.frozen, C.log
_NAME = re.compile(r"\b(refined_all|refined_t2)(?=_no_topo|_no_poll|\s|$)")


def frozen_single():
    """Frozen T2 configuration with the refined cascade spec replaced by the single-tier spec (in memory only)."""
    fz = copy.deepcopy(_FROZEN())
    fz["refined"]["cascade"] = dict(SINGLE)
    return fz


def log_single(msg):
    _LOG(_NAME.sub(r"\1_single", msg))


def single_name(n):
    for b in BASES:
        if n == b or n.startswith(b + "_no_"):
            return b + "_single" + n[len(b):]
    raise KeyError(n)


def num(v):
    """JSON null (NaN saved by d2common.save_json) or a number -> float."""
    return float("nan") if v is None else float(v)


def absdiff(x, y):
    x, y = num(x), num(y)
    if np.isnan(x) and np.isnan(y):
        return 0.0
    return abs(x - y) if np.isfinite(x) and np.isfinite(y) else float("inf")


def run_seed(seed):
    R3.frozen, C.log = frozen_single, log_single
    try:
        res = AB.run_seed(seed)          # its own "check" compares with the CASCADE rows and is discarded here
    finally:
        R3.frozen, C.log = _FROZEN, _LOG
    rows = {single_name(n): r for n, r in res["rows"].items()}
    prim = C.load_json(C.RESULTS / f"r3_t2_s{seed}.json")["variants"]
    check, checked = {}, {}
    for b in BASES:
        n = b + "_single"
        ks = [k for k in AB.KEYS if k in prim[n]]
        check[n] = max(absdiff(rows[n][k], prim[n][k]) for k in ks)
        checked[n] = ks
    for n, r in rows.items():
        assert r["frac_tier2"] == 1.0, (seed, n, r["frac_tier2"])     # no gate: Tier 2 on every window
    C.log(f"  seed {seed} check vs r3_t2_s{seed}.json (max |diff| over {len(checked[BASES[0] + '_single'])} keys): "
          + "  ".join(f"{n}={v:.1e}" for n, v in check.items()))
    return dict(rows=rows, check=check, keys_checked=checked)


def paired(a, b):
    bd = R3.bootstrap_diff(a, b)
    diff = np.asarray(b, float) - np.asarray(a, float)
    bd.update(n_seeds_ablation_higher=int(np.sum(diff > 0)), n_seeds_ablation_lower=int(np.sum(diff < 0)),
              n_seeds_equal=int(np.sum(diff == 0)), n_seeds_finite=int(np.isfinite(diff).sum()))
    return bd


def main():
    C.log(f"post hoc single-tier ablation: cascade spec {SINGLE} (no gate); HGB retrained on the reduced feature set")
    per = {s: run_seed(s) for s in R3.FINAL_SEEDS}
    seeds = list(per)
    summ, pairs = {}, {}
    for n in per[seeds[0]]["rows"]:
        summ[n] = {k: dict(zip(("mean", "std"), C.mean_std([per[s]["rows"][n].get(k, np.nan) for s in seeds])))
                   for k in AB.KEYS}
        summ[n]["n_features"] = per[seeds[0]]["rows"][n]["n_features"]
    for base in BASES:
        full = base + "_single"
        for tag in TAGS:
            pairs[f"{full + tag}_vs_{full}"] = {
                k: paired([per[s]["rows"][full][k] for s in seeds], [per[s]["rows"][full + tag][k] for s in seeds])
                for k in AB.KEYS}
    # secondary, descriptive: (cascade ablation effect) - (single-tier ablation effect), paired over seeds
    casc = C.load_json(C.RESULTS / "r3_t2_ablation_posthoc.json")["per_seed"]
    gate = {}
    for base in BASES:
        for tag in TAGS:
            d = {}
            for k in AB.KEYS:
                e_single = [num(per[s]["rows"][base + "_single" + tag].get(k)) - num(per[s]["rows"][base + "_single"].get(k))
                            for s in seeds]
                e_casc = [num(casc[str(s)][base + tag].get(k)) - num(casc[str(s)][base].get(k)) for s in seeds]
                d[k] = R3.bootstrap_diff(e_single, e_casc)
            gate[f"{base + tag}"] = d
    C.save_json(dict(seeds=seeds, cascade_spec=SINGLE, summary=summ, paired_ablation_minus_full=pairs,
                     cascade_effect_minus_single_effect=gate,
                     per_seed={s: per[s]["rows"] for s in seeds},
                     check_vs_r3_t2_final={s: per[s]["check"] for s in seeds},
                     keys_checked=per[seeds[0]]["keys_checked"],
                     max_check=max(v for s in seeds for v in per[s]["check"].values()), env=C.env_info(),
                     note="POST HOC single-tier ablation (follow-up to r3_t2_ablation_posthoc); frozen refined "
                          "configurations with the frozen single-tier decision (no gate); only the Tier-2 HGB is "
                          "retrained on the reduced feature set; used for no selection. "
                          "cascade_effect_minus_single_effect = per-seed (cascade ablation - cascade full) - "
                          "(single ablation - single full), bootstrap over seeds; descriptive."),
                C.RESULTS / "r3_t2_ablation_single_posthoc.json")
    C.log("post hoc single-tier ablation done")


if __name__ == "__main__":
    main()
