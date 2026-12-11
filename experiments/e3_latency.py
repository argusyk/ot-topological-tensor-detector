"""E3/E4 latency (EXCLUSIVE mode, single process, 2 threads): ms per Tier-1 step, ms per Tier-2 window,
end-to-end ms per 1-min window for the two-tier pipeline and for single-tier variants (seed 0 models).
Run (from the repository root, on an otherwise idle machine):  python experiments/e3_latency.py
Output: results/e3_latency.json
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import d2common as C
C.setup_threads(2)

import numpy as np
import psutil
import torch

import pipeline as P
import testbed as tb
import tier1 as T1
import tier2 as T2

SEED = 0
DRY = bool(__import__("os").environ.get("D2_DRY"))      # quick code check: few iterations, nothing saved


def main():
    cpu0 = psutil.cpu_percent(interval=1.0)
    ds = tb.get_dataset(SEED)
    tokz, tok, fcg = P.tokenize(ds)
    t1 = np.load(C.CACHE / f"t1_s{SEED}.npz")
    X = T1.stream_features(ds)
    sb = tb.split_bounds(ds["meta"])
    st = T1.Standardizer().fit(X[sb["train"][0]:sb["train"][1]], T1.TRAFFIC_COUNT_IDX)
    Xs = st.transform(X)
    cfg = dict(T1.DEFAULT_CFG)
    S = T1.Stream(Xs, cfg["lh"])
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from e2_tier1 import load_models
    enc, rule = load_models(SEED, "meta", Xs.shape[1], cfg)
    enc.eval()
    # ---------------- Tier 1: streaming, batch 1 (encoder per step; policy once per block of B steps)
    a = sb["test"][0] + 1000
    steps = np.arange(a, a + (60 if DRY else 800))
    hist = torch.zeros(1, cfg["H"], 2)
    with torch.no_grad():
        for s in steps[:50]:                      # warm-up
            xh, xt = S.batch([s])
            T1.sample_errors(enc, xh, xt, torch.tensor([25.0]), cfg)
        t0 = time.perf_counter()
        for s in steps:
            xh, xt = S.batch([s])
            T1.sample_errors(enc, xh, xt, torch.tensor([25.0]), cfg)
        t_enc = (time.perf_counter() - t0) / len(steps)
        t0 = time.perf_counter()
        n_pol = 20 if DRY else 300
        for _ in range(n_pol):
            rule.policy(hist)
        t_pol = (time.perf_counter() - t0) / n_pol
    t1_step_ms = 1000 * (t_enc + t_pol / cfg["B"])
    # ---------------- Tier 2 per window (graph + PH + landscapes + CP + HGB) for meta / fixed W windows
    F = P.build_variant(SEED, "meta", ds, (tokz, tok, fcg), t1)
    with open(C.CACHE / f"t2_s{SEED}_meta_ext.pkl", "rb") as fh:
        ex = pickle.load(fh)
    Xtr, ytr = P.train_sets(F, ds, "full")
    hgb = P.fit_hgb(Xtr, ytr, SEED)
    ext = T2.Tier2(tok, ds["tx"]["t"], fcg)
    ext.pers_thr = ex["pers_thr"]
    ext.set_cp(ex["models"][ex["r_star"]])
    test_steps = np.asarray(F["sets"]["test"])
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(test_steps, 25 if DRY else 300, replace=False))
    w_meta = np.nan_to_num(t1["w_meta"], nan=25.0)

    def t2_once(s, w):
        g = ext.graph((s + 1) * tb.STEP, w)
        h0, h1 = ext.persistence(g["A"], g["counts"] > 0)
        L0 = T2.landscape(P._filt(h0, ext.pers_thr[0])).ravel()
        L1 = T2.landscape(P._filt(h1, ext.pers_thr[1])).ravel()
        f = np.concatenate([[np.log(g["rate"] + 1e-3)], ext.cp_features(g["X"]), P._topo_stats(h0, h1, ext.pers_thr),
                            L0, L1])
        return hgb.predict(f[None, :])

    def time_t2(wfun):
        for s in sample[:20]:
            t2_once(s, wfun(s))
        parts = []
        t0 = time.perf_counter()
        for s in sample:
            t2_once(s, wfun(s))
        return 1000 * (time.perf_counter() - t0) / len(sample)

    t2_meta = time_t2(lambda s: w_meta[s])
    t2_w100 = time_t2(lambda s: 100.0)
    t2_w200 = time_t2(lambda s: 200.0)
    # fraction of windows reaching Tier 2 (from E3 predictions)
    pr = np.load(C.CACHE / f"e3_s{SEED}_preds.npz")
    frac = float(pr["gate"].mean())
    steps_per_window = P.STRIDE["test"]
    e2e_two_tier = steps_per_window * t1_step_ms + frac * t2_meta
    out = dict(seed=SEED, cpu_percent_before=cpu0, t1_encoder_ms_per_step=1000 * t_enc,
               t1_policy_ms_per_call=1000 * t_pol, t1_ms_per_step=t1_step_ms,
               t1_ms_per_window=steps_per_window * t1_step_ms,
               t2_ms_per_window_meta=t2_meta, t2_ms_per_window_fixed100=t2_w100, t2_ms_per_window_fixed200=t2_w200,
               frac_windows_tier2=frac, e2e_ms_per_window_two_tier=e2e_two_tier,
               e2e_ms_per_window_single_tier_meta=steps_per_window * t1_step_ms + t2_meta,
               e2e_ms_per_window_o5_fixed100_single=t2_w100,
               mean_w_meta_test=float(np.nanmean(w_meta[test_steps])),
               note="window = 1 min (6 Tier-1 steps); Tier 2 = graph+persistence+landscapes+CP+HGB predict, batch 1; "
                    "Tier-1 policy evaluated once per block of B=8 steps (amortised)",
               env=C.env_info(), cpu_percent_after=psutil.cpu_percent(interval=0.5))
    if not DRY:
        C.save_json(out, C.RESULTS / "e3_latency.json")
    for k, v in out.items():
        if isinstance(v, float):
            print(f"{k}: {v:.3f}")


if __name__ == "__main__":
    main()
