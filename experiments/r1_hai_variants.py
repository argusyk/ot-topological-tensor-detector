"""R1 / T1-hai: pre-specified HAI 23.05 variants H1 and H2 (results/ROUNDS_T1.md, section 3), evaluated on
test1 (DEVELOPMENT data, already seen in E8).  test2 is not read here.

H1  GRU encoder + O4 meta window (E8 procedure, seeds 0-2), scored by per-tag error normalisation + top-k (k=3)
    aggregation; the mean aggregation of the same models (= E8 'meta') is reported alongside.
H2  PCA residual (E8 baseline) wrapped by adaptive soft-window normalisation of the log residual, fixed
    W = 1800 s; plain PCA (= E8 baseline) reported alongside.
Outputs: results/r1_hai_variants.json, results/cache/r1hai_* (models, per-tag errors).
Run:  python experiments/r1_hai_variants.py [--hai-dir PATH] --parts h2 h1 [--seeds 0 1 2]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_hai_common as RH  # noqa: E402
import d2common as C
C.setup_threads(2)

import numpy as np
import torch

import tier1 as T1

FT_LEN = 40000
W_H2 = 1800.0
K_TOP = 3


def run_h1(seed, Xtr, Xte, y, cfg):
    C.seed_all(seed)
    n = len(Xtr)
    n_tr = int(0.9 * n)
    Str = T1.Stream(Xtr, cfg["lh"])
    Ste = T1.Stream(Xte, cfg["lh"])
    enc0 = T1.Encoder(Xtr.shape[1], cfg["hidden"])
    tm = C.Timer()
    T1.pretrain(enc0, Str, (cfg["lh"], n_tr), cfg, n_updates=1200, seed=seed, log=C.log)
    ft = (n_tr - FT_LEN, n_tr)
    us = T1.loss_stats(enc0, Str, ft, cfg)
    enc, rule = T1.train_variant("meta", enc0, Str, ft, cfg, seed, passes=1, u_stats=us, log=C.log)
    t_train = tm.lap()
    ov = T1.score_variant(enc, rule, Str, (n_tr, n), P=16)
    ot = T1.score_variant(enc, rule, Ste, (0, len(Xte)), P=32)
    ev, et = ov["err"][n_tr:n - 1], ot["err"]
    out = dict(seed=seed, t_train_s=t_train, t_score_s=tm.lap(), w_mean=float(np.nanmean(ot["w"])),
               w_std=float(np.nanstd(ot["w"])))
    cal = T1.ScoreCalibrator().fit(ev)
    out["mean_agg"] = RH.metrics(cal.score(et), y, cal.thr[99])
    tk = RH.TopKScorer(K_TOP).fit(ev)
    out["topk"] = RH.metrics(tk.score(et), y, tk.thr[99])
    p = C.CACHE / f"r1hai_h1_s{seed}"
    torch.save(enc.state_dict(), str(p) + "_enc.pt")
    torch.save(rule.policy.state_dict(), str(p) + "_pol.pt")
    C.save_json(dict(u_stats=us, n_tr=n_tr, ft=ft), str(p) + "_info.json")
    np.savez_compressed(str(p) + "_err.npz", err_val=ev.astype(np.float16), err_test1=et.astype(np.float16),
                        w_test1=ot["w"].astype(np.float32))
    C.save_json(out, str(p) + ".json")
    for k in ("mean_agg", "topk"):
        r = out[k]
        C.log(f"  H1 seed {seed} {k}: AUROC={r['auroc']:.3f} AUPRC={r['auprc']:.3f} F1={r['f1']:.3f} "
              f"FPR={r['fpr']:.4f} evRec={r['event_recall']:.2f} segP={r['segment_precision']:.2f} "
              f"evF1={r['event_f1']:.2f} FA/h={r['false_segments_per_hour']:.2f}")
    return out


def run_h2(Xtr, Xte, y):
    n = len(Xtr)
    n_tr = int(0.9 * n)
    pca = RH.fit_pca(Xtr, seed=0)
    s_tr = RH.pca_residual(pca, Xtr)
    s_te = RH.pca_residual(pca, Xte)
    out = dict(n_components=int(pca.n_components_))
    out["pca_plain"] = RH.metrics(s_te, y, float(np.percentile(s_tr[n_tr:], 99)))
    u_tr, u_te = np.log(s_tr + 1e-6), np.log(s_te + 1e-6)
    mu0, sd0 = float(u_tr[n_tr:].mean()), float(u_tr[n_tr:].std())
    z_tr = RH.soft_normalise(u_tr, W_H2, mu0, sd0)
    z_te = RH.soft_normalise(u_te, W_H2, mu0, sd0)
    out["h2_pca_softwin_W1800"] = RH.metrics(z_te, y, float(np.percentile(z_tr[n_tr:], 99)))
    out["prior"] = dict(mu0=mu0, sd0=sd0)
    np.savez_compressed(C.CACHE / "r1hai_h2_scores.npz", s_tr_val=s_tr[n_tr:], s_te=s_te, z_te=z_te)
    for k in ("pca_plain", "h2_pca_softwin_W1800"):
        r = out[k]
        C.log(f"  {k}: AUROC={r['auroc']:.3f} AUPRC={r['auprc']:.3f} F1={r['f1']:.3f} FPR={r['fpr']:.4f} "
              f"evRec={r['event_recall']:.2f} (chance {r['event_recall_chance_mean']:.2f}) "
              f"segP={r['segment_precision']:.2f} evF1={r['event_f1']:.2f} FA/h={r['false_segments_per_hour']:.2f}")
    C.save_json(out, C.CACHE / "r1hai_h2.json")
    return out


def aggregate(seeds):
    out = dict(note="REAL data (HAI 23.05). test1 = DEVELOPMENT data (already seen in E8); thresholds = 99th "
                    "percentile of validation (last 10 % of train1). Event-level metrics as pre-registered in "
                    "results/ROUNDS_T1.md section 3. test2 not used.")
    h2 = C.CACHE / "r1hai_h2.json"
    if h2.exists():
        out["h2"] = C.load_json(h2)
    per = {s: C.load_json(C.CACHE / f"r1hai_h1_s{s}.json") for s in seeds
           if (C.CACHE / f"r1hai_h1_s{s}.json").exists()}
    if per:
        out["h1_per_seed"] = per
        summ = {}
        for k in ("mean_agg", "topk"):
            summ[k] = {}
            for mk, v in per[next(iter(per))][k].items():
                vals = [per[s][k][mk] for s in per]
                if all(isinstance(x, (int, float)) for x in vals):
                    m, sd = C.mean_std(vals)
                    summ[k][mk] = dict(mean=m, std=sd, per_seed=vals)
        out["h1_summary"] = summ
    C.save_json(out, C.RESULTS / "r1_hai_variants.json")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hai-dir", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--parts", nargs="*", default=["h2", "h1"])
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.seeds)
        return
    Xtr, Xte, y, info = RH.load(RH.hai_dir(a.hai_dir))
    C.log(f"HAI loaded: train {Xtr.shape}, test1 {Xte.shape}")
    cfg = dict(T1.DEFAULT_CFG)
    if "h2" in a.parts:
        run_h2(Xtr, Xte, y)
    if "h1" in a.parts:
        for s in a.seeds:
            run_h1(s, Xtr, Xte, y, cfg)
    aggregate(a.seeds)
    C.log("r1_hai_variants done")


if __name__ == "__main__":
    main()
