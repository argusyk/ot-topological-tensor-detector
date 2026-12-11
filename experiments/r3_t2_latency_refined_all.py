"""POST HOC (not in the frozen latency script): latency of refined_all = frozen T2 refinements on the refined Tier 1
(coupling all_fix2: fixed Tier-1 window w = 2 steps), measured with the procedure of the frozen
experiments/r3_t2_latency.py (EXCLUSIVE mode, single process, 2 threads, batch 1, development seed 0, 300 windows).

  * Tier 2 per window: graph + persistence + landscapes + CP features (frozen rank) + polling-conformance features
    (v2) + HGB predict_proba, on the w = 2 Tier-2 window (development cache of the all_fix2 coupling, cpl_fix2);
    the original E3 and refined_t2 Tier 2 (O4-meta window) are re-timed in the same session for comparison;
  * Tier 1 per 1-min window: the refined Tier 1 is the same encoder architecture scored with a FIXED window, so it
    has no window-policy call; timed as in experiments/e3_latency.py (encoder per step, batch 1) with w = 2, x 6
    steps per window; the O4-meta Tier 1 (encoder + policy) is taken from results/e3_latency.json as in the frozen
    script.  Timing only: the cost does not depend on the fitted weights, so the seed-0 pretrained encoder is used;
  * polling-template update (always on) and the frozen cascade decision.
End-to-end ms per window = Tier 1 + polling update + fraction sent to Tier 2 (final run, results/r3_t2.json,
refined_all) x Tier-2 ms + cascade.
Run (idle machine, last):  python experiments/r3_t2_latency_refined_all.py      Output: results/r3_t2_latency_refined_all.json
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
import torch

import campaign as CA
import pipeline as P
import testbed as tb
import tier1 as T1
import tier2 as T2

SEED = 0
N_WIN = 300


def main():
    cpu0 = psutil.cpu_percent(interval=1.0)
    fz = C.load_json(C.RESULTS / "FROZEN_CONFIG.json")["T2"]
    rf = fz["refined"]
    ds = tb.get_dataset(SEED)
    tokz, tok, fcg = P.tokenize(ds)
    t1 = np.load(C.CACHE / f"t1_s{SEED}.npz")
    t1r = np.load(C.CACHE / f"t1r_s{SEED}.npz")                  # refined Tier 1 (fixed w = 2), development seed
    win = {"meta": P.t1_window(SEED, "meta"), "cpl_fix2": P.t1_window(SEED, "ref", {"w_ref": t1r["w_ref"]})}
    F, ex = {}, {}
    for g in win:
        with open(C.CACHE / f"t2x_s{SEED}_{g}.pkl", "rb") as fh:
            F[g] = pickle.load(fh)
        with open(C.CACHE / f"t2_s{SEED}_{g}_ext.pkl", "rb") as fh:
            ex[g] = pickle.load(fh)
    t0 = time.perf_counter()
    pc = T2.PollingConformance(ds["tx"], robust=True)
    t_pc = time.perf_counter() - t0
    dur_min = (float(ds["tx"]["t"][-1]) - float(ds["tx"]["t"][0])) / 60.0
    poll_update_ms_per_window = 1000 * t_pc / dur_min
    sets = {g: {k: np.asarray(F[g]["feats"][k]["steps"]) for k in ("train", "val", "atk", "test")} for g in win}
    for g in win:
        for k, st in sets[g].items():
            F[g]["feats"][k]["poll"] = pc.features((st + 1) * tb.STEP, 1.5 * np.maximum(win[g][st], 1.0) * tb.STEP)
    r_orig = int(F["meta"]["rank_selection"]["r_star"])
    r_ref = rf["rank"] or r_orig
    conf = {"original": ("meta", r_orig, False), "refined_t2": ("meta", r_ref, bool(rf["poll"])),
            "refined_all": ("cpl_fix2", r_ref, bool(rf["poll"]))}
    hgb, ext = {}, {}
    for name, (g, r, poll) in conf.items():
        ytr = np.concatenate([P.labels(ds, sets[g]["train"]), P.labels(ds, sets[g]["atk"])])
        X = np.concatenate([P.assemble_x(F[g], k, rank=r, poll=poll) for k in ("train", "atk")])
        hgb[name] = P.fit_hgb(X, ytr, SEED)
    for g in win:
        e = T2.Tier2(tok, ds["tx"]["t"], fcg)
        e.pers_thr = ex[g]["pers_thr"]
        ext[g] = e
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(sets["meta"]["test"], N_WIN, replace=False))

    def t2_once(s, name):
        g, r, poll = conf[name]
        e, w = ext[g], win[g]
        e.set_cp(ex[g]["models"][r])          # stored CP model of that rank (timing depends on the rank only)
        gr = e.graph((s + 1) * tb.STEP, w[s])
        h0, h1 = e.persistence(gr["A"], gr["counts"] > 0)
        L0 = T2.landscape(P._filt(h0, e.pers_thr[0])).ravel()
        L1 = T2.landscape(P._filt(h1, e.pers_thr[1])).ravel()
        parts = [[np.log(gr["rate"] + 1e-3)], e.cp_features(gr["X"]), P._topo_stats(h0, h1, e.pers_thr), L0, L1]
        if poll:
            parts.append(pc.features(np.array([(s + 1) * tb.STEP]), np.array([1.5 * max(w[s], 1.0) * tb.STEP]))[0])
        return hgb[name].predict_proba(np.concatenate(parts)[None, :])

    out = dict(seed=SEED, cpu_percent_before=cpu0, n_windows=N_WIN, stream_minutes=dur_min,
               poll_update_ms_per_window=poll_update_ms_per_window,
               mean_tier2_window_steps={g: float(np.mean(np.maximum(win[g][sample], 1.0))) for g in win})
    for name in conf:
        for s in sample[:20]:
            t2_once(s, name)
        t0 = time.perf_counter()
        for s in sample:
            t2_once(s, name)
        out[f"t2_ms_per_window_{name}"] = 1000 * (time.perf_counter() - t0) / len(sample)
    # ---- Tier 1 of refined_all: encoder per step with a fixed window (no policy), as in e3_latency.py ----
    X = T1.stream_features(ds)
    sb = tb.split_bounds(ds["meta"])
    Xs = T1.Standardizer().fit(X[sb["train"][0]:sb["train"][1]], T1.TRAFFIC_COUNT_IDX).transform(X)
    cfg = dict(T1.DEFAULT_CFG)
    S = T1.Stream(Xs, cfg["lh"])
    enc = T1.Encoder(Xs.shape[1], cfg["hidden"])
    enc.load_state_dict(torch.load(str(C.CACHE / f"t1_s{SEED}_pretrained_enc.pt")))
    enc.eval()
    steps = np.arange(sb["test"][0] + 1000, sb["test"][0] + 1800)
    with torch.no_grad():
        for s in steps[:50]:
            xh, xt = S.batch([s])
            T1.sample_errors(enc, xh, xt, torch.tensor([2.0]), cfg)
        t0 = time.perf_counter()
        for s in steps:
            xh, xt = S.batch([s])
            T1.sample_errors(enc, xh, xt, torch.tensor([2.0]), cfg)
        t_enc = (time.perf_counter() - t0) / len(steps)
    out["t1_ref_encoder_ms_per_step"] = 1000 * t_enc
    out["t1_ref_ms_per_window"] = 6 * 1000 * t_enc
    # ---- cascade (frozen refined cascade) ----
    z = P.tier1_window_scores(t1r["z_ref"], sets["cpl_fix2"]["test"])
    pr = np.full((len(z), CA.N_CLASSES), 0.2)
    c = rf["cascade"]
    t0 = time.perf_counter()
    CA.cascade_threat(z, 0.0, -1.0, pr, c["tau"], theta_low=c.get("theta_low"))
    out["cascade_ms_per_window_refined"] = 1000 * (time.perf_counter() - t0) / len(z)
    # ---- end to end ----
    e3 = C.load_json(C.RESULTS / "e3_latency.json")
    sm = C.load_json(C.RESULTS / "r3_t2.json")["summary"]
    frac = {n: sm[n]["frac_tier2"]["mean"] for n in conf}
    out.update(t1_meta_ms_per_window=e3["t1_ms_per_window"], t1_meta_encoder_ms_per_step=e3["t1_encoder_ms_per_step"],
               frac_tier2=frac, frac_source="final run (r3_t2.json, seeds 3-7)")
    out["e2e_ms_per_window_refined_all"] = (out["t1_ref_ms_per_window"] + poll_update_ms_per_window
                                            + frac["refined_all"] * out["t2_ms_per_window_refined_all"]
                                            + out["cascade_ms_per_window_refined"])
    out["e2e_ms_per_window_refined_all_single_tier"] = (out["t1_ref_ms_per_window"] + poll_update_ms_per_window
                                                        + out["t2_ms_per_window_refined_all"])
    out["e2e_ms_per_window_refined_t2_same_session"] = (e3["t1_ms_per_window"] + poll_update_ms_per_window
                                                        + frac["refined_t2"] * out["t2_ms_per_window_refined_t2"]
                                                        + out["cascade_ms_per_window_refined"])
    out.update(note="POST HOC; window = 1 min; batch 1; 2 threads; refined Tier 1 = fixed-window encoder (no "
                    "policy), timed with the seed-0 pretrained weights", env=C.env_info(),
               cpu_percent_after=psutil.cpu_percent(interval=0.5))
    C.save_json(out, C.RESULTS / "r3_t2_latency_refined_all.json")
    for k, v in out.items():
        if isinstance(v, float):
            print(f"{k}: {v:.3f}")


if __name__ == "__main__":
    main()
