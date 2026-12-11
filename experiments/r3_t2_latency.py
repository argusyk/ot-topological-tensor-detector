"""Round R3, track T2 - latency of the FROZEN refined Tier 2 / cascade (EXCLUSIVE mode, single process, 2 threads).

Measured on development seed 0 (latency does not depend on the evaluation seeds; no final-seed data is touched):
  * Tier-2 per window, batch 1: graph + persistence + landscapes + CP features (frozen rank) + polling-conformance
    features (v2) + HGB predict_proba - for the original E3 configuration and for the frozen refined one;
  * polling-conformance template update per request (streaming cost, amortised over the whole stream) and the
    per-window feature lookup;
  * cascade decision per window (E3 argmax gate vs the frozen risk-adaptive cascade).
End-to-end ms per 1-min window = Tier-1 ms per window (results/e3_latency.json, original Tier 1) + fraction of windows
sent to Tier 2 x Tier-2 ms per window (+ polling update per window, always on).  The fraction is taken from the final
run (results/r3_t2.json) if it exists, else from the development run (results/r2_t2.json); the source is recorded.
Run (on an otherwise idle machine, after the freeze):  python experiments/r3_t2_latency.py
Output: results/r3_t2_latency.json
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C
C.setup_threads(2)

import numpy as np
import psutil

import campaign as CA
import pipeline as P
import testbed as tb
import tier2 as T2

SEED = 0
DRY = "--dry" in sys.argv                     # code check: few windows, provisional config, nothing saved
N_WIN = 25 if DRY else 300


def main():
    cpu0 = psutil.cpu_percent(interval=1.0)
    fz = C.load_json(C.CACHE / "t2_config_provisional.json" if DRY else C.RESULTS / "FROZEN_CONFIG.json")["T2"]
    rf = fz["refined"]
    ds = tb.get_dataset(SEED)
    tokz, tok, fcg = P.tokenize(ds)
    t1 = np.load(C.CACHE / f"t1_s{SEED}.npz")
    F = P.extend_variant(SEED, "meta", ds, (tokz, tok, fcg))
    with open(C.CACHE / f"t2_s{SEED}_meta_ext.pkl", "rb") as fh:
        ex = pickle.load(fh)
    w = P.t1_window(SEED, "meta")
    sets = {k: np.asarray(F["feats"][k]["steps"]) for k in ("train", "val", "atk", "test")}
    # ---- polling conformance: streaming template cost (whole stream, amortised per request) ----
    req = int((ds["tx"]["dir"] == 0).sum())
    t0 = time.perf_counter()
    pc = T2.PollingConformance(ds["tx"], robust=True)
    t_pc = time.perf_counter() - t0
    dur_min = (float(ds["tx"]["t"][-1]) - float(ds["tx"]["t"][0])) / 60.0
    poll_update_ms_per_window = 1000 * t_pc / dur_min          # 1 window per minute
    for k, st in sets.items():
        F["feats"][k]["poll"] = pc.features((st + 1) * tb.STEP, 1.5 * np.maximum(w[st], 1.0) * tb.STEP)
    # ---- classifiers ----
    r_orig = int(F["rank_selection"]["r_star"])
    r_ref = rf["rank"] or r_orig
    ytr = np.concatenate([P.labels(ds, sets["train"]), P.labels(ds, sets["atk"])])
    hgb = {}
    for name, (r, poll) in {"original": (r_orig, False), "refined": (r_ref, bool(rf["poll"]))}.items():
        X = np.concatenate([P.assemble_x(F, k, rank=r, poll=poll) for k in ("train", "atk")])
        hgb[name] = (P.fit_hgb(X, ytr, SEED), r, poll)
    ext = T2.Tier2(tok, ds["tx"]["t"], fcg)
    ext.pers_thr = ex["pers_thr"]
    cp_models = {r: ex["models"][r] for r in {r_orig, r_ref}}     # CP models stored by E3 (ranks 2, 4, 8, 12);
    # timing only: the cost of cp_features depends on the rank, not on the fitted values
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(sets["test"], N_WIN, replace=False))

    def t2_once(s, name):
        clf, r, poll = hgb[name]
        ext.set_cp(cp_models[r])
        g = ext.graph((s + 1) * tb.STEP, w[s])
        h0, h1 = ext.persistence(g["A"], g["counts"] > 0)
        L0 = T2.landscape(P._filt(h0, ext.pers_thr[0])).ravel()
        L1 = T2.landscape(P._filt(h1, ext.pers_thr[1])).ravel()
        parts = [[np.log(g["rate"] + 1e-3)], ext.cp_features(g["X"]), P._topo_stats(h0, h1, ext.pers_thr), L0, L1]
        if poll:
            parts.append(pc.features(np.array([(s + 1) * tb.STEP]), np.array([1.5 * max(w[s], 1.0) * tb.STEP]))[0])
        return clf.predict_proba(np.concatenate(parts)[None, :])

    out = dict(seed=SEED, cpu_percent_before=cpu0, n_windows=N_WIN, requests=req, stream_minutes=dur_min,
               poll_template_s_total=t_pc, poll_update_ms_per_window=poll_update_ms_per_window)
    for name in ("original", "refined"):
        for s in sample[:20]:
            t2_once(s, name)
        t0 = time.perf_counter()
        for s in sample:
            t2_once(s, name)
        out[f"t2_ms_per_window_{name}"] = 1000 * (time.perf_counter() - t0) / len(sample)
    # ---- cascade decision cost (whole test split, per window) ----
    z = P.tier1_window_scores(t1["z_meta"], sets["test"])
    pr = np.full((len(z), CA.N_CLASSES), 0.2)
    c = rf["cascade"]
    t0 = time.perf_counter()
    CA.cascade_base(z, 0.0, pr)
    out["cascade_ms_per_window_original"] = 1000 * (time.perf_counter() - t0) / len(z)
    t0 = time.perf_counter()
    if c["family"] in ("kca", "kcb"):
        CA.cascade_threat(z, 0.0, -1.0, pr, c["tau"], theta_low=c.get("theta_low"))
    elif c["family"] == "kcc":
        CA.cascade_hmm(z, 0.0, -1.0, pr, CA.transition_matrix(c["eps"], c["r_skip"], c["d_s"], c["d_g"]),
                       gamma=c["gamma"], theta=c["theta"])
    else:
        CA.cascade_base(z, 0.0, pr)
    out["cascade_ms_per_window_refined"] = 1000 * (time.perf_counter() - t0) / len(z)
    # ---- end to end ----
    e3 = C.load_json(C.RESULTS / "e3_latency.json")
    t1_win = e3["t1_ms_per_window"]
    if (C.RESULTS / "r3_t2.json").exists():
        sm = C.load_json(C.RESULTS / "r3_t2.json")["summary"]
        frac = {n: sm[k]["frac_tier2"]["mean"] for n, k in (("original", "original"), ("refined", "refined_t2"))}
        src = "final run (r3_t2.json, seeds 3-7)"
    else:
        r2 = C.load_json(C.RESULTS / "r2_t2.json")
        frac = {"original": r2["details"]["base/base"]["test_dev"]["frac_tier2"]["mean"],
                "refined": r2["details"][r2["chosen"]["key"]]["test_dev"]["frac_tier2"]["mean"]}
        src = "development test (r2_t2.json, seeds 0-2)"
    out.update(t1_ms_per_window=t1_win, frac_tier2=frac, frac_source=src,
               e2e_ms_per_window_original=t1_win + frac["original"] * out["t2_ms_per_window_original"]
               + out["cascade_ms_per_window_original"],
               e2e_ms_per_window_refined=t1_win + poll_update_ms_per_window
               + frac["refined"] * out["t2_ms_per_window_refined"] + out["cascade_ms_per_window_refined"],
               e2e_ms_per_window_refined_single_tier=t1_win + poll_update_ms_per_window
               + out["t2_ms_per_window_refined"],
               note="window = 1 min; batch 1; 2 threads; Tier-1 cost from e3_latency.json (original Tier 1); "
                    "polling templates are updated for every request, whether or not the window reaches Tier 2",
               env=C.env_info(), cpu_percent_after=psutil.cpu_percent(interval=0.5))
    if not DRY:
        C.save_json(out, C.RESULTS / "r3_t2_latency.json")
    for k, v in out.items():
        if isinstance(v, float):
            print(f"{k}: {v:.3f}")


if __name__ == "__main__":
    main()
