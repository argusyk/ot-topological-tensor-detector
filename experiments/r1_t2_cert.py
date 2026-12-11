"""Round R1, track T2-cert: subsampling (PointGuard-style) certificate against r INSERTED records.

Smoothed binary classifier (attack vs normal) over the records of the Tier-2 window support (Tier-1 window
frozen): base classifier f = HGB on the token histogram of k records drawn uniformly without replacement;
g = majority over N Monte-Carlo subsamples; certified against r insertions iff
    C(n + r, k) / C(n, k) - 1 < 2 * p_lower - 1      (Liu, Jia & Gong, CVPR 2021, Thm 1 / Cor. 2)
with p_lower the one-sided Clopper-Pearson bound (alpha) of the majority-label probability.
Reports, for k in K_GRID, clean accuracy / recall / FPR of g, certified accuracy vs r (attack and normal windows
separately) on a subset of development test windows, compute cost, and the A2 bridging attack with the SAME r
against g and against the full two-tier HGB.
Output: results/r1_t2_cert.json.   Run: python experiments/r1_t2_cert.py [--seeds 0 1 2]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import d2common as C
C.setup_threads(2)

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import adversarial as ADV
import pipeline as P
import testbed as tb
import tier2 as T2

K_GRID = (16, 64, 256)
R_GRID = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
R_ATTACK = (5, 20, 50, 200)
N_MC, ALPHA, M_TRAIN, SUB_EVERY = 1000, 0.001, 8, 6
N_MC_ATTACK = 200


def base_classifier(tok, ext, w, steps, y, k, rng, seed):
    Xs, ys = [], []
    for s, lab in zip(steps, y):
        a, b, _ = ext.window_slice((s + 1) * tb.STEP, w[s])
        H, n = ADV.subsample_hist(tok, a, b, k, M_TRAIN, rng)
        if n == 0:
            continue
        Xs.append(H)
        ys += [lab] * M_TRAIN
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, class_weight="balanced",
                                         random_state=seed, early_stopping=False)
    clf.fit(np.concatenate(Xs), np.asarray(ys))
    return clf


def smoothed(clf, tok, a, b, k, N, rng, extra_tok=None):
    H, n = ADV.subsample_hist(tok, a, b, k, N, rng, extra_tok)
    if n == 0:
        return 0, 0.0, n, 0
    pr = clf.predict(H).astype(int)
    cnt = int(pr.sum())
    yhat = int(cnt * 2 > N)
    c = cnt if yhat else N - cnt
    return yhat, ADV.cp_lower(c, N, ALPHA), n, c


def full_two_tier_on(ext, hgb, s, w, extra, gate_ok):
    g = ext.graph((s + 1) * tb.STEP, w[s], extra)
    h0, h1 = ext.persistence(g["A"], g["counts"] > 0)
    f = np.concatenate([[np.log(g["rate"] + 1e-3)], ext.cp_features(g["X"]), P._topo_stats(h0, h1, ext.pers_thr),
                        T2.landscape(P._filt(h0, ext.pers_thr[0])).ravel(),
                        T2.landscape(P._filt(h1, ext.pers_thr[1])).ravel()])
    return bool(gate_ok and hgb.predict(f[None, :])[0] > 0)


def run_seed(seed):
    import pickle
    ds = tb.get_dataset(seed)
    tokz, tok, fcg = P.tokenize(ds)
    F = P.build_variant(seed, "meta", ds, (tokz, tok, fcg))
    w = P.t1_window(seed, "meta")
    ext = T2.Tier2(tok, ds["tx"]["t"], fcg)
    with open(C.CACHE / f"t2_s{seed}_meta_ext.pkl", "rb") as fh:
        ex = pickle.load(fh)
    ext.pers_thr = ex["pers_thr"]
    ext.set_cp(ex["models"][ex["r_star"]])
    rng = np.random.default_rng(1000 + seed)
    st_tr = np.concatenate([F["feats"]["train"]["steps"], F["feats"]["atk"]["steps"]])
    y_tr = (P.labels(ds, st_tr) > 0).astype(int)
    st_te = np.asarray(F["feats"]["test"]["steps"])[::SUB_EVERY]
    y_te = P.labels(ds, st_te) > 0
    pr = np.load(C.CACHE / f"e3_s{seed}_preds.npz")
    gate = dict(zip(pr["steps"].tolist(), pr["gate"].tolist()))
    out = dict(n_windows=len(st_te), n_attack=int(y_te.sum()), per_k={})
    stage = ds["tx"]["stage"]
    hgb = None
    for k in K_GRID:
        tm = C.Timer()
        clf = base_classifier(tok, ext, w, st_tr, y_tr, k, rng, seed)
        t_train = tm.lap()
        yhat, plow, ns, rad = [], [], [], []
        for s in st_te:
            a, b, _ = ext.window_slice((s + 1) * tb.STEP, w[s])
            yh, pl, n, _ = smoothed(clf, tok, a, b, k, N_MC, rng)
            yhat.append(yh)
            plow.append(pl)
            ns.append(n)
            rad.append(ADV.certified_insertions(n, k, pl) if n >= k else -1)
        t_cert = tm.lap() / len(st_te)
        yhat, rad, ns = np.array(yhat, bool), np.array(rad), np.array(ns)
        corr = yhat == y_te
        curve = []
        for r in R_GRID:
            ok = corr & (rad >= r)
            curve.append(dict(r=r, certified_accuracy=float(ok.mean()), certified_recall=float(ok[y_te].mean()),
                              certified_specificity=float(ok[~y_te].mean())))
        rel = np.where(rad >= 0, rad / np.maximum(ns, 1), np.nan)
        res = dict(clean_accuracy=float(corr.mean()), clean_recall=float(yhat[y_te].mean()),
                   clean_fpr=float(yhat[~y_te].mean()), curve=curve, t_train_s=t_train, t_cert_ms_per_window=1e3 * t_cert,
                   median_n=float(np.median(ns)), median_radius_attack_correct=float(np.median(rad[corr & y_te]))
                   if (corr & y_te).any() else float("nan"),
                   median_rel_radius_attack_correct=float(np.nanmedian(rel[corr & y_te])) if (corr & y_te).any() else float("nan"))
        # ---- A2 bridging attack with the same r against g and against the two-tier HGB (attack windows)
        att = np.flatnonzero(y_te)
        rows = []
        if hgb is None:
            Xtr, ytr = P.train_sets(F, ds, "full")
            hgb = P.fit_hgb(Xtr, ytr, seed)
        for r in R_ATTACK:
            hit_g, hit_full, cert_ok, n_ok = 0, 0, 0, 0
            for i in att:
                s = st_te[i]
                a, b, sig = ext.window_slice((s + 1) * tb.STEP, w[s])
                n = b - a
                if n == 0:
                    continue
                extra, _ = ADV.bridging_records(ext, stage, (s + 1) * tb.STEP, w[s], r / n, rng)
                yh, _, _, _ = smoothed(clf, tok, a, b, k, N_MC_ATTACK, rng, extra[0] if extra is not None else None)
                hit_g += yh
                if k == K_GRID[0]:                 # the HGB result does not depend on k
                    hit_full += full_two_tier_on(ext, hgb, s, w, extra, gate.get(int(s), False))
                cert_ok += bool(corr[i] and rad[i] >= r)
                n_ok += 1
            rows.append(dict(r=r, n=n_ok, recall_smoothed_under_attack=hit_g / max(n_ok, 1),
                             certified_recall=cert_ok / max(n_ok, 1),
                             recall_two_tier_under_attack=(hit_full / max(n_ok, 1)) if k == K_GRID[0] else None))
        res["a2"] = rows
        out["per_k"][k] = res
        C.log(f"  seed {seed} k={k}: clean acc={res['clean_accuracy']:.3f} recall={res['clean_recall']:.3f} "
              f"FPR={res['clean_fpr']:.3f} cert.recall@r=5/20/50: "
              + "/".join(f"{c['certified_recall']:.3f}" for c in curve if c['r'] in (5, 20, 50))
              + f"  ({t_cert * 1e3:.0f} ms/window)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--go", action="store_true", help="final run on seeds 3-7 (only after the freeze)")
    a = ap.parse_args()
    final = any(s not in (0, 1, 2) for s in a.seeds)
    if final:
        assert a.go and (C.RESULTS / "FROZEN_CONFIG.json").exists(), "seeds 3-7 only after the freeze, with --go"
        assert all(s in (3, 4, 5, 6, 7) for s in a.seeds)
        for s in a.seeds:                                # final seeds: e3 gate file is replaced by the E3-style gate
            if not (C.CACHE / f"e3_s{s}_preds.npz").exists():
                raise SystemExit(f"run experiments/r3_t2_final.py --seed {s} --go first")
    tm = C.Timer()
    per_seed = {}
    for s in a.seeds:                                   # per-seed cache (resumable runs)
        pth = C.CACHE / f"r1t2_cert_s{s}.json"
        if pth.exists():
            per_seed[s] = C.load_json(pth)
            per_seed[s]["per_k"] = {int(k): v for k, v in per_seed[s]["per_k"].items()}
        else:
            per_seed[s] = run_seed(s)
            C.save_json(per_seed[s], pth)
    summ = {}
    for k in K_GRID:
        rows = [per_seed[s]["per_k"][k] for s in a.seeds]
        sk = {m: dict(zip(("mean", "std"), C.mean_std([r[m] for r in rows])))
              for m in ("clean_accuracy", "clean_recall", "clean_fpr", "t_cert_ms_per_window", "median_n")}
        sk["curve"] = [dict(r=r, **{m: dict(zip(("mean", "std"), C.mean_std([row["curve"][i][m] for row in rows])))
                                    for m in ("certified_accuracy", "certified_recall", "certified_specificity")})
                       for i, r in enumerate(R_GRID)]
        sk["a2"] = [dict(r=r, **{m: dict(zip(("mean", "std"), C.mean_std([row["a2"][i][m] for row in rows])))
                                 for m in ("recall_smoothed_under_attack", "certified_recall")}) for i, r in enumerate(R_ATTACK)]
        if k == K_GRID[0]:
            for i, r in enumerate(R_ATTACK):
                sk["a2"][i]["recall_two_tier_under_attack"] = dict(zip(("mean", "std"), C.mean_std(
                    [row["a2"][i]["recall_two_tier_under_attack"] for row in rows])))
        summ[k] = sk
    out_name = "r3_t2_cert.json" if final else "r1_t2_cert.json"
    C.save_json(dict(per_seed=per_seed, summary=summ, k_grid=K_GRID, r_grid=R_GRID, n_mc=N_MC, alpha=ALPHA,
                     subset_every=SUB_EVERY, wall_s=tm.lap(), env=C.env_info(),
                     note="SYNTHETIC, development seeds; Tier-1 window frozen; base classifier sees only the k "
                          "subsampled records (token histogram); PointGuard Cor. 2 bound (insertions only)."),
                C.RESULTS / out_name)
    C.log("T2-cert done")


if __name__ == "__main__":
    main()
