"""E8 - Tier 1 on REAL data: HAI 23.05 (hai-train1.csv normal operation, hai-test1.csv + label-test1.csv).
Telemetry only (86 tags, 1 Hz) -> Tier 1 only; Tier 2 is not applicable (no network traffic).

Methods: meta-learned adaptive window (ours), fixed W in {25,100,200}, heuristic CUSUM-reset window,
no-meta-loss policy (3 seeds each) + PCA-reconstruction and Isolation-Forest baselines (deterministic).
Validation (thresholds) = last 10 % of train1 (normal).  Threshold = 99th percentile of validation scores.
Outputs: results/e8_hai.json, figures e8_hai_segment_*.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import d2common as C
C.setup_threads(2)

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

import evalmetrics as M
import loaders as LD
import tier1 as T1

import os
# HAI 23.05 directory: --hai-dir argument > D2_HAI_DIR environment variable > data/raw_hai_23.05
RAW = Path(os.environ.get("D2_HAI_DIR", C.DATA / "raw_hai_23.05"))
HAI_FILES = ("hai-train1.csv", "hai-test1.csv", "label-test1.csv")
VARIANTS = ["meta", "nometa", "heuristic", "fixed25", "fixed100", "fixed200"]
SEEDS = [0, 1, 2]
FT_LEN = 40000          # contiguous fine-tuning segment (end of train, before validation)


def load():
    missing = [f for f in HAI_FILES if not (RAW / f).exists()]
    if missing:
        raise FileNotFoundError(f"HAI 23.05 files {missing} not found in {RAW}. Download them from "
                                "https://github.com/icsdataset/hai (folder hai-23.05) and pass --hai-dir or set D2_HAI_DIR.")
    tr = LD.load_hai_csv(RAW / "hai-train1.csv")
    te = LD.load_hai_csv(RAW / "hai-test1.csv", RAW / "label-test1.csv")
    keep = LD.hai_select_tags(tr["X"], tr["tags"])
    Xtr, Xte, (mu, sd) = LD.hai_standardise(tr["X"][:, keep], te["X"][:, keep])
    info = dict(n_train=len(Xtr), n_test=len(Xte), n_tags_total=len(tr["tags"]), n_tags_kept=len(keep),
                dropped=[t for j, t in enumerate(tr["tags"]) if j not in keep],
                test_attack_frac=float(te["y"].mean()), n_events=len(M.intervals(te["y"])),
                train_start=str(tr["t"][0]), train_end=str(tr["t"][-1]), test_start=str(te["t"][0]),
                test_end=str(te["t"][-1]))
    return Xtr, Xte, te["y"].astype(int), info


def metrics(z, y, thr):
    alarm = np.nan_to_num(z, nan=-1e9) > thr
    r = dict(auroc=M.auroc(y, z), auprc=M.auprc(y, z))
    r.update(M.prf(y, alarm))
    bf = M.best_f1(y, z)
    r["best_f1_oracle"] = bf["f1"]
    ev = M.event_metrics(y, alarm, step_s=1.0)
    r["event_recall"] = ev["recall"]
    r["events_detected"] = ev["detected"]
    r["n_events"] = ev["n_events"]
    r["event_mean_delay_s"] = ev["mean_delay_s"]
    r.update(chance_event_recall(y, alarm))
    return r


def chance_event_recall(y, alarm, n=200, seed=0):
    """Event recall of the SAME alarm sequence after random circular shifts (destroys alignment with attacks,
    keeps the alarm rate and burst structure): a chance reference for the event-wise recall."""
    rng = np.random.default_rng(seed)
    al = np.asarray(alarm).astype(bool)
    rec = []
    for _ in range(n):
        k = int(rng.integers(len(al) // 10, len(al) - len(al) // 10))
        rec.append(M.event_metrics(y, np.roll(al, k), step_s=1.0)["recall"])
    return dict(event_recall_chance_mean=float(np.mean(rec)), event_recall_chance_p95=float(np.percentile(rec, 95)))


def run_seed(seed, Xtr, Xte, y, cfg):
    C.seed_all(seed)
    n = len(Xtr)
    n_tr = int(0.9 * n)
    Str = T1.Stream(Xtr, cfg["lh"])
    Ste = T1.Stream(Xte, cfg["lh"])
    enc0 = T1.Encoder(Xtr.shape[1], cfg["hidden"])
    tm = C.Timer()
    T1.pretrain(enc0, Str, (cfg["lh"], n_tr), cfg, n_updates=1200, seed=seed, log=C.log)
    t_pre = tm.lap()
    ft = (n_tr - FT_LEN, n_tr)
    us = T1.loss_stats(enc0, Str, ft, cfg)
    res, outs = {}, {}
    for v in VARIANTS:
        mode = v if not v.startswith("fixed") else "fixed"
        wf = float(v[5:]) if v.startswith("fixed") else 100.0
        tm.lap()
        enc, rule = T1.train_variant(mode, enc0, Str, ft, cfg, seed, w_fixed=wf, passes=1, u_stats=us, log=C.log)
        t_train = tm.lap()
        ov = T1.score_variant(enc, rule, Str, (n_tr, n), P=16)
        ot = T1.score_variant(enc, rule, Ste, (0, len(Xte)), P=32)
        t_score = tm.lap()
        cal = T1.ScoreCalibrator().fit(ov["err"][n_tr:n - 1])
        z = cal.score(ot["err"])
        r = metrics(z, y, cal.thr[99])
        w = ot["w"]
        r.update(thr99=cal.thr[99], t_train_s=t_train, t_score_s=t_score, w_mean=float(np.nanmean(w)),
                 w_std=float(np.nanstd(w)), w_attack=float(np.nanmean(w[y > 0])), w_normal=float(np.nanmean(w[y == 0])))
        res[v] = r
        outs[f"z_{v}"] = z.astype(np.float32)
        outs[f"w_{v}"] = w.astype(np.float32)
        outs[f"thr_{v}"] = np.array([cal.thr[99]])
        C.log(f"  seed {seed} {v}: AUROC={r['auroc']:.3f} AUPRC={r['auprc']:.3f} F1={r['f1']:.3f} "
              f"bestF1={r['best_f1_oracle']:.3f} FPR={r['fpr']:.4f} evRec={r['event_recall']:.2f} "
              f"w={r['w_mean']:.1f}+-{r['w_std']:.1f}")
    np.savez_compressed(C.CACHE / f"e8_s{seed}.npz", **outs)
    res["_t_pretrain_s"] = t_pre
    return res


def baselines(Xtr, Xte, y, seed=0):
    n = len(Xtr)
    n_tr = int(0.9 * n)
    rng = np.random.default_rng(seed)
    sub = rng.choice(n_tr, 50000, replace=False)
    out = {}
    pca = PCA(n_components=0.95, random_state=seed).fit(Xtr[sub])
    rec = lambda X: ((X - pca.inverse_transform(pca.transform(X))) ** 2).mean(1)
    sv, st = rec(Xtr[n_tr:]), rec(Xte)
    out["pca"] = metrics(st, y, float(np.percentile(sv, 99)))
    out["pca"]["n_components"] = int(pca.n_components_)
    iso = IsolationForest(n_estimators=200, random_state=seed).fit(Xtr[sub])
    sv, st = -iso.score_samples(Xtr[n_tr:]), -iso.score_samples(Xte)
    out["iforest"] = metrics(st, y, float(np.percentile(sv, 99)))
    return out


def summarize(per_seed):
    tab = {}
    for v in VARIANTS:
        tab[v] = {}
        for k in per_seed[SEEDS[0]][v]:
            vals = [per_seed[s][v][k] for s in per_seed]
            if all(isinstance(x, (int, float)) for x in vals):
                m, sd = C.mean_std(vals)
                tab[v][k] = dict(mean=m, std=sd, per_seed=vals)
    return tab


def figure(y, seed=0):
    import matplotlib.pyplot as plt
    import plotting as PL
    z = np.load(C.CACHE / f"e8_s{seed}.npz")
    lo, hi = 0, 14400
    t = np.arange(lo, hi) / 3600.0

    def mk(lang):
        fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
        for v in ["heuristic", "fixed100", "nometa", "meta"]:
            axs[0].plot(t, z[f"w_{v}"][lo:hi], lw=0.5 if v == "heuristic" else 0.9,
                        alpha=0.45 if v == "heuristic" else 1.0, color=PL.METHOD_COLORS[v], label=PL.L(lang, v))
        axs[1].plot(t, np.clip(z["z_meta"][lo:hi], -5, 80), lw=0.5, color=PL.METHOD_COLORS["meta"],
                    label=PL.L(lang, "meta"))
        axs[1].axhline(float(z["thr_meta"][0]), color="k", ls="--", lw=0.7, label=PL.L(lang, "threshold"))
        for ax in axs:
            for a, b in M.intervals(y[lo:hi]):
                ax.axvspan(t[a], t[min(b, len(t) - 1)], color="#e07a5f", alpha=0.3, lw=0,
                           label=PL.L(lang, "attack") if (ax is axs[1] and a == M.intervals(y[lo:hi])[0][0]) else None)
        axs[0].set_ylabel(PL.L(lang, "window_s"))
        axs[1].set_ylabel(PL.L(lang, "score"))
        axs[1].set_xlabel(PL.L(lang, "time_h") + (" (HAI 23.05 test1)" if lang == "en" else " (HAI 23.05, test1)"))
        axs[0].legend(ncol=4, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.25))
        axs[1].legend(ncol=3, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.3))
        fig.tight_layout()
        return fig

    PL.save_both(mk, "e8_hai_segment")


def posthoc(y, Xtr, Xte):
    """Recompute all metrics from the cached scores (adds metrics introduced after the main run) and refit the
    deterministic baselines; timings and ŵ statistics of the main run are kept."""
    out = C.load_json(C.RESULTS / "e8_hai.json")
    for s in out["per_seed"]:
        z = np.load(C.CACHE / f"e8_s{s}.npz")
        for v in VARIANTS:
            old = out["per_seed"][s][v]
            r = metrics(z[f"z_{v}"], y, float(z[f"thr_{v}"][0]))
            for k in ("thr99", "t_train_s", "t_score_s", "w_mean", "w_std", "w_attack", "w_normal"):
                r[k] = old[k]
            out["per_seed"][s][v] = r
    out["per_seed"] = {int(k): v for k, v in out["per_seed"].items()}
    out["summary"] = summarize(out["per_seed"])
    out["baselines"] = baselines(Xtr, Xte, y)
    C.save_json(out, C.RESULTS / "e8_hai.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--figs-only", action="store_true")
    ap.add_argument("--posthoc", action="store_true")
    ap.add_argument("--hai-dir", default=None, help="folder with hai-train1.csv, hai-test1.csv, label-test1.csv")
    a = ap.parse_args()
    global RAW
    if a.hai_dir:
        RAW = Path(a.hai_dir)
    tm = C.Timer()
    Xtr, Xte, y, info = load()
    if a.posthoc:
        posthoc(y, Xtr, Xte)
        figure(y)
        return
    C.log(f"HAI loaded: train {Xtr.shape}, test {Xte.shape}, kept {info['n_tags_kept']}/{info['n_tags_total']} tags")
    if not a.figs_only:
        cfg = dict(T1.DEFAULT_CFG)
        per_seed = {s: run_seed(s, Xtr, Xte, y, cfg) for s in a.seeds}
        base = baselines(Xtr, Xte, y)
        for k, r in base.items():
            C.log(f"  baseline {k}: AUROC={r['auroc']:.3f} F1={r['f1']:.3f} bestF1={r['best_f1_oracle']:.3f} "
                  f"FPR={r['fpr']:.4f} evRec={r['event_recall']:.2f}")
        out = dict(data=info, per_seed=per_seed, summary=summarize(per_seed), baselines=base, cfg=cfg,
                   fine_tune_segment=f"last {FT_LEN} s of train1 before validation", env=C.env_info(),
                   wall_s=tm.lap(), note="REAL data (HAI 23.05). Step = 1 s; W_max = 200 s; threshold = 99th "
                                         "percentile of validation (last 10% of train1); best_f1_oracle uses test labels "
                                         "(upper bound, not a deployable threshold).")
        C.save_json(out, C.RESULTS / "e8_hai.json")
    figure(y)
    C.log("E8 done")


if __name__ == "__main__":
    main()
