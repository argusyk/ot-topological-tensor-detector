"""R3 / T1-hai FINAL: every pre-specified HAI variant (results/ROUNDS_T1.md section 3) and the E8 references,
evaluated ONCE on HAI 23.05 test2 (final held-out data), next to test1 (development data) with identical code.

Runs only if results/FROZEN_CONFIG.json exists and contains the T1 part; the models were trained before the
freeze (results/cache/r1hai_h1_*, r2hai_h3_*, r2hai_h4_*) and their file hashes are checked against FROZEN_CONFIG.
test2 labels are aligned to the data BY ROW POSITION (the label timestamps are floored to the minute).
Variants: PCA residual (E8 baseline), H2 (PCA + soft window W = 1800 s), H3 (PCA + refined O4 window),
E8 GRU + O4 meta with mean aggregation, H1 (same models, top-3 per-tag scoring), H4 (GRU + refined O4).
Thresholds = 99th percentile of validation (last 10 % of train1), as during development.
Output: results/r3_hai_final.json
Run:  python experiments/r3_hai_final.py [--hai-dir PATH] [--hai-test2-dir PATH]
      (test2: hai-test2.csv and label-test2.csv from the folder hai-23.05 of https://github.com/icsdataset/hai;
       default directory data/raw_hai_23.05_test2/)
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_hai_common as RH  # noqa: E402
import r2_hai_variants as H  # noqa: E402
import d2common as C

import numpy as np
import torch

import tier1 as T1
import tier1_meta as TM

SEEDS = [0, 1, 2]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_frozen():
    fp = C.RESULTS / "FROZEN_CONFIG.json"
    if not fp.exists():
        raise SystemExit("results/FROZEN_CONFIG.json does not exist: test2 may only be read after the freeze")
    fc = C.load_json(fp)
    t1 = fc.get("T1")
    if not t1:
        raise SystemExit("FROZEN_CONFIG.json has no T1 part")
    bad = []
    hashes = dict(t1.get("hai_model_hashes", {}))
    hashes.update(fc.get("T1_hai_models", {}).get("hashes", {}))     # H3/H4 models trained after the freeze
    for v in ("r2hai_h3_pol.pt", "r2hai_h4_s0_enc.pt"):
        if f"results/cache/{v}" not in hashes:
            raise SystemExit(f"no frozen hash for results/cache/{v}: run r2_t1_freeze.py --hai-addendum first")
    for rel, h in hashes.items():
        p = C.ROOT / rel
        if not p.exists() or sha256(p) != h:
            bad.append(rel)
    if bad:
        raise SystemExit(f"model files differ from the frozen hashes: {bad}")
    return sha256(fp)


def gru_scores(kind, seed, Xtr, Xte1, Xte2, cfg):
    """Errors of a GRU variant on validation, test1 and test2 (same code for all three)."""
    n = len(Xtr)
    n_tr = int(0.9 * n)
    Str, S1, S2 = T1.Stream(Xtr, cfg["lh"]), T1.Stream(Xte1, cfg["lh"]), T1.Stream(Xte2, cfg["lh"])
    if kind == "e8_meta":
        p = C.CACHE / f"r1hai_h1_s{seed}"
        info = C.load_json(str(p) + "_info.json")
        enc = T1.Encoder(Xtr.shape[1], cfg["hidden"])
        enc.load_state_dict(torch.load(str(p) + "_enc.pt"))
        pol = T1.Policy(cfg["pol_hidden"], cfg["w_max"])
        pol.load_state_dict(torch.load(str(p) + "_pol.pt"))
        rule = T1.WindowRule("meta", cfg, pol)
        rule.u_stats = tuple(info["u_stats"])
        sc = lambda S, rng, P: T1.score_variant(enc, rule, S, rng, P=P)
    else:                                                          # h4
        p = C.CACHE / f"r2hai_h4_s{seed}"
        info = C.load_json(str(p) + "_info.json")
        enc = T1.Encoder(Xtr.shape[1], cfg["hidden"])
        enc.load_state_dict(torch.load(str(p) + "_enc.pt"))
        import r1_tier1_variants as R1
        pol, _ = R1.make_policy(info["spec"], cfg, seed)
        pol.load_state_dict(torch.load(str(p) + "_pol.pt"))
        us = tuple(info["u_stats"])
        sc = lambda S, rng, P: TM.score_policy(enc, S, rng, pol, cfg, us, P=P)
    ov = sc(Str, (n_tr, n), 16)
    o1 = sc(S1, (0, len(Xte1)), 32)
    o2 = sc(S2, (0, len(Xte2)), 32)
    return ov["err"][n_tr:n - 1], o1["err"], o2["err"], o1["w"], o2["w"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hai-dir", default=None)
    ap.add_argument("--hai-test2-dir", default=str(RH.TEST2_DEFAULT))
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    a = ap.parse_args()
    frozen_hash = check_frozen()
    cfg = dict(T1.DEFAULT_CFG)
    Xtr, Xte1, y1, prep = RH.load(RH.hai_dir(a.hai_dir))
    Xte2, y2 = RH.load_test2(Path(a.hai_test2_dir), prep["keep"], prep["mu"], prep["sd"])
    C.log(f"HAI: train {Xtr.shape}, test1 {Xte1.shape} ({y1.mean():.3f} attack), test2 {Xte2.shape} "
          f"({y2.mean():.3f} attack)")
    n = len(Xtr)
    n_tr = int(0.9 * n)
    out = dict(note="REAL data (HAI 23.05). test1 = development data (seen during development); test2 = FINAL "
                    "held-out data, evaluated once after the freeze. Thresholds = 99th percentile of validation "
                    "(last 10 % of train1).", frozen_config_sha256=frozen_hash, test2_rows=int(len(y2)),
               test2_attack_share=float(y2.mean()), results={})
    R = out["results"]
    # ---- PCA family
    pca = RH.fit_pca(Xtr, seed=0)
    s_tr, s1, s2 = RH.pca_residual(pca, Xtr), RH.pca_residual(pca, Xte1), RH.pca_residual(pca, Xte2)
    thr = float(np.percentile(s_tr[n_tr:], 99))
    R["pca_plain"] = dict(test1=RH.metrics(s1, y1, thr), test2=RH.metrics(s2, y2, thr))
    u_tr, u1, u2 = (np.log(s + 1e-6) for s in (s_tr, s1, s2))
    mu0, sd0 = float(u_tr[n_tr:].mean()), float(u_tr[n_tr:].std())
    ztr = RH.soft_normalise(u_tr, H.W_H2, mu0, sd0)
    thr = float(np.percentile(ztr[n_tr:], 99))
    R["h2_pca_softwin_W1800"] = dict(test1=RH.metrics(RH.soft_normalise(u1, H.W_H2, mu0, sd0), y1, thr),
                                     test2=RH.metrics(RH.soft_normalise(u2, H.W_H2, mu0, sd0), y2, thr))
    h3 = C.load_json(C.CACHE / "r2hai_h3.json")
    pol3 = TM.MetaCusum(H.H3_WMAX, temp=TM.R_CFG["mc_temp"], beta=TM.R_CFG["mc_beta"])
    pol3.load_state_dict(torch.load(str(C.CACHE / "r2hai_h3_pol.pt")))
    us3 = tuple(h3["u_stats"])
    ov = H.run_wrapper(H.WrapperGrid(u_tr, mu0, sd0), [(n_tr - 4096, n_tr, n)], pol3, us3)
    thr = float(np.nanpercentile(ov["z"][n_tr:], 99))
    o1 = H.run_wrapper(H.WrapperGrid(u1, mu0, sd0), [(0, 0, len(u1))], pol3, us3)
    o2 = H.run_wrapper(H.WrapperGrid(u2, mu0, sd0), [(0, 0, len(u2))], pol3, us3)
    R["h3_pca_softwin_refined_o4"] = dict(test1=RH.metrics(o1["z"], y1, thr), test2=RH.metrics(o2["z"], y2, thr),
                                          w_test2_mean=float(np.nanmean(o2["w"])), w_test2_sd=float(np.nanstd(o2["w"])))
    C.log("PCA family done")
    # ---- GRU family
    for kind in ("e8_meta", "h4"):
        per = {}
        for s in a.seeds:
            ev, e1, e2, w1, w2 = gru_scores(kind, s, Xtr, Xte1, Xte2, cfg)
            cal = T1.ScoreCalibrator().fit(ev)
            r = dict(mean_agg=dict(test1=RH.metrics(cal.score(e1), y1, cal.thr[99]),
                                   test2=RH.metrics(cal.score(e2), y2, cal.thr[99])),
                     w_test2_mean=float(np.nanmean(w2)), w_test2_sd=float(np.nanstd(w2)))
            if kind == "e8_meta":
                tk = RH.TopKScorer(3).fit(ev)
                r["h1_topk"] = dict(test1=RH.metrics(tk.score(e1), y1, tk.thr[99]),
                                    test2=RH.metrics(tk.score(e2), y2, tk.thr[99]))
            per[s] = r
            C.log(f"{kind} seed {s}: test1 AUPRC {r['mean_agg']['test1']['auprc']:.3f} evF1 "
                  f"{r['mean_agg']['test1']['event_f1']:.3f} | test2 AUPRC {r['mean_agg']['test2']['auprc']:.3f} "
                  f"evF1 {r['mean_agg']['test2']['event_f1']:.3f}")
        names = [("mean_agg", "e8_gru_meta" if kind == "e8_meta" else "h4_gru_refined_o4")]
        if kind == "e8_meta":
            names.append(("h1_topk", "h1_gru_meta_top3"))
        for key, name in names:
            R[name] = dict(per_seed={s: per[s][key] for s in per}, summary={})
            for split in ("test1", "test2"):
                R[name]["summary"][split] = {}
                for mk in per[a.seeds[0]][key][split]:
                    vals = [per[s][key][split][mk] for s in per]
                    if all(isinstance(x, (int, float)) for x in vals):
                        m, sd = C.mean_std(vals)
                        R[name]["summary"][split][mk] = dict(mean=m, std=sd, per_seed=vals)
    C.save_json(out, C.RESULTS / "r3_hai_final.json")
    for name, r in R.items():
        for split in ("test1", "test2"):
            m = r["summary"][split] if "summary" in r else r[split]
            g = (lambda k: m[k]["mean"]) if "summary" in r else (lambda k: m[k])
            C.log(f"{name:28s} {split}: AUROC={g('auroc'):.3f} AUPRC={g('auprc'):.3f} FPR={g('fpr'):.4f} "
                  f"evRec={g('event_recall'):.2f} segP={g('segment_precision'):.2f} evF1={g('event_f1'):.3f} "
                  f"FA/h={g('false_segments_per_hour'):.2f}")
    C.log("r3_hai_final done")


if __name__ == "__main__":
    main()
