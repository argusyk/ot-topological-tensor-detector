"""Addendum to round R3, track T2: coupling of the refined (frozen) Tier 1 to the frozen Tier 2.

Candidates for `refined_all` (pre-registered in results/ROUNDS_T2.md, section "Addendum - coupling ..."):
  all_fix2  z_ref, w_ref from results/cache/t1r_s<s>.npz     (T1 primary: fixed window w = 2)
  all_o4r   z_ref, w_ref from results/cache/t1r_o4_s<s>.npz  (T1 refined O4, a+c)
  all_mix   z_ref from t1r_s<s>.npz, window = original O4-meta w from t1_s<s>.npz (Tier-2 graph exactly as frozen)
The frozen T2 configuration is otherwise unchanged (features, CP rank, polling v2, HGB, KC-b cascade).
No frozen file is modified: the extra graph variants are registered at run time under their own cache names.

Modes
  --dev --seed s          (s = 0, 1, 2) LOCO + validation + development-test posteriors of the three candidates
  --select                frozen R2 rule on seeds 0-2 -> results/r3_t2_coupling_dev.json, addendum
                          T2.refined_all_coupling in results/FROZEN_CONFIG.json (merge), mixed T1 file for seeds 0-2
  --make-mix --seed s     writes results/cache/t1mix_s<s>.npz (z_ref of t1r, w_ref = original w_meta)
  --final --seed s --go   (s = 3..7, after r3_t2_final.py for that seed) supplementary rows on the final test period:
                          every r3_t2_final variant re-computed from the same cached features (consistency check) plus
                          post-R3 / pre-R3 FPR, and the two non-selected coupling candidates
                          -> results/r3_t2_supp_s<s>.json
  --aggregate             -> results/r3_t2_supp.json and key "supplementary" merged into results/r3_t2.json
"""
from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C
C.setup_threads(2)

import numpy as np

import campaign as CA
import evalmetrics as M
import pipeline as P
import r1_t2_analyse as RA
import r2_t2_analyse as R2
import r3_t2_final as R3
import testbed as tb
import tier2 as T2

CPL = ("all_fix2", "all_o4r", "all_mix")
GVAR = {"all_fix2": "cpl_fix2", "all_o4r": "cpl_o4r", "all_mix": "meta"}
for _g in ("cpl_fix2", "cpl_o4r"):
    P.GRAPH_VARIANTS.setdefault(_g, dict(t1="ref", temporal=True, src=True))
QS = R3.QS
DEV_SEEDS = (0, 1, 2)
import t2_cp_guard as G          # technical-failure policy (FROZEN_CONFIG "T2.technical_failure_policy")

G.install()                     # always on: only non-finite CP fits are refitted (random init); finite fits unchanged


def save_guard_log(path):
    C.save_json(dict(refits=G.LOG, n_refits=len(G.LOG)), path)


def coupling_t1(seed, cpl):
    t1o = np.load(C.CACHE / f"t1_s{seed}.npz")
    if cpl == "all_fix2":
        f = np.load(C.CACHE / f"t1r_s{seed}.npz")
        return dict(z=f["z_ref"], w=f["w_ref"])
    if cpl == "all_o4r":
        f = np.load(C.CACHE / f"t1r_o4_s{seed}.npz")
        return dict(z=f["z_ref"], w=f["w_ref"])
    if cpl == "all_mix":
        f = np.load(C.CACHE / f"t1r_s{seed}.npz")
        return dict(z=f["z_ref"], w=t1o["w_meta"])
    raise ValueError(cpl)


def window_of(seed, gvar, w):
    t1d = {"w_meta": w} if gvar == "meta" else {"w_ref": w}
    return t1d, P.t1_window(seed, "meta" if gvar == "meta" else "ref", t1d)


def thr_array(z, sets):
    th = R3.thresholds(z, sets)
    return np.array([th[q] for q in QS])


def post_r3(ds, steps):
    r3 = ds["meta"]["regimes"]["r3"]
    t = (np.asarray(steps) + 1) * tb.STEP
    return (t >= r3) if r3 is not None else np.zeros(len(t), bool)


def extra_fpr(ds, steps, alarm, camps):
    """FPR on normal windows outside campaign spans, split at the R3 HMI update (test period only)."""
    y = ds["lab_step"][steps]
    out = (y == 0) & ~CA.span_mask(ds, steps, camps)
    pr = post_r3(ds, steps)
    mm = CA.maintenance_mask(ds, steps)
    res = {}
    for name, m in (("fpr_post_r3_outside_spans", out & pr), ("fpr_pre_r3_outside_spans", out & ~pr),
                    ("fpr_pre_r3_outside_spans_no_maint", out & ~pr & ~mm)):
        res[name] = float(alarm[m].mean()) if m.any() else float("nan")
        res["n_" + name[4:]] = int(m.sum())
    return res


# ------------------------------------------------------------------------------------------------ development
def dev_seed(seed):
    fz = R3.frozen()["refined"]
    ds = tb.get_dataset(seed)
    tokpack = P.tokenize(ds)
    fold = None
    for cpl in CPL:
        path = C.CACHE / f"r3cpl_s{seed}_{cpl}.npz"
        if path.exists():
            continue
        tm = C.Timer()
        t1 = coupling_t1(seed, cpl)
        t1d, w = window_of(seed, GVAR[cpl], t1["w"])
        G.CONTEXT.clear()
        G.CONTEXT.update(seed=seed, candidate=cpl, graph_variant=GVAR[cpl], stage="dev feature build")
        n0 = len(G.LOG)
        try:
            F = P.extend_variant(seed, GVAR[cpl], ds, tokpack, t1=t1d)
        except np.linalg.LinAlgError as ex:
            C.log(f"  seed {seed} {cpl}: TECHNICAL FAILURE in the frozen CP calibration ({ex!r}); candidate skipped")
            C.save_json(dict(seed=seed, coupling=cpl, error=repr(ex)), C.CACHE / f"r3cpl_s{seed}_{cpl}_failed.json")
            continue
        if len(G.LOG) > n0:
            C.log(f"  seed {seed} {cpl}: CP guard refitted {len(G.LOG) - n0} fits, ranks "
                  f"{sorted({r['rank'] for r in G.LOG[n0:]})} (random init)")
        save_guard_log(C.CACHE / f"r3cpl_s{seed}_guard.json")
        X, sets = R3.features(F, ds, w, fz.get("poll_version", 2), fz["rank"], fz["poll"])
        fold = CA.loco_folds(ds, sets["atk"])
        ytr, yatk = P.labels(ds, sets["train"]), P.labels(ds, sets["atk"])
        oof = np.zeros((len(sets["atk"]), CA.N_CLASSES))
        for f in range(int(fold.max()) + 1):
            tr = fold != f
            clf = P.fit_hgb(np.concatenate([X["train"], X["atk"][tr]]), np.concatenate([ytr, yatk[tr]]), seed)
            pr = np.zeros((int((~tr).sum()), CA.N_CLASSES))
            pr[:, clf.classes_] = clf.predict_proba(X["atk"][~tr])
            oof[~tr] = pr
        clf = P.fit_hgb(np.concatenate([X["train"], X["atk"]]), np.concatenate([ytr, yatk]), seed)
        full = {}
        for k in ("val", "test"):
            pr = np.zeros((len(sets[k]), CA.N_CLASSES))
            pr[:, clf.classes_] = clf.predict_proba(X[k])
            full[k] = pr
        np.savez_compressed(path, steps_atk=sets["atk"], steps_val=sets["val"], steps_test=sets["test"], fold=fold,
                            thr=thr_array(t1["z"], sets), qs=np.array(QS), w=w,
                            z_atk=P.tier1_window_scores(t1["z"], sets["atk"]),
                            z_val=P.tier1_window_scores(t1["z"], sets["val"]),
                            z_test=P.tier1_window_scores(t1["z"], sets["test"]),
                            p_atk=oof, p_val=full["val"], p_test=full["test"], t=tm.lap())
        yb = yatk > 0
        C.log(f"  seed {seed} {cpl:9s} mean w(test)={np.mean(w[sets['test']]):.1f}  LOCO single-tier F1="
              f"{CA.f1_from(CA.counts(yb, oof.argmax(1) > 0))['f1']:.3f}")
    # consistency: all_mix posteriors must equal the frozen poll2_R4 posteriors of R2
    ref = C.CACHE / f"r1t2_s{seed}_poll2_R4.npz"
    if ref.exists() and (C.CACHE / f"r3cpl_s{seed}_all_mix.npz").exists():
        a, b = np.load(C.CACHE / f"r3cpl_s{seed}_all_mix.npz"), np.load(ref)
        C.log(f"  seed {seed} all_mix vs frozen poll2_R4 posteriors: max |diff| atk={np.abs(a['p_atk'] - b['atk']).max():.2e} "
              f"test={np.abs(a['p_test'] - b['test']).max():.2e}")


def load_dev(cpl):
    D = {}
    for s in DEV_SEEDS:
        zc = dict(np.load(C.CACHE / f"r3cpl_s{s}_{cpl}.npz"))
        for k in ("atk", "val", "test"):
            zc[f"p_{cpl}_{k}"] = zc[f"p_{k}"]
        ds = tb.get_dataset(s)
        D[s] = dict(z=zc, ds=ds, span=R2.span_mask(ds, zc["steps_atk"]), w=zc["w"])
    return D


def select():
    fz = R3.frozen()
    casc = dict(fz["refined"]["cascade"])
    fam = casc.pop("family")
    res = dict(rule=dict(fpr_val=R2.FPR_VAL, fpr_outside_spans=R2.FPR_OUT, ties="lower Tier-2 load",
                         fallback="all_mix if none admissible"), cascade=dict(family=fam, **casc), candidates={})
    for cpl in CPL:
        D = load_dev(cpl)
        v = R2.val_counts2(D, cpl, fam, casc)
        row = dict(selection=v, admissible=R2.adm_r2(v))
        for name, prm in ((fam, casc), ("single", {"q_hi": 0})):
            det = {}
            for split in ("atk", "val", "test"):
                rows = R2.detail(D, cpl, name, prm, split)
                if split == "test":
                    for s in DEV_SEEDS:
                        z, ds = D[s]["z"], D[s]["ds"]
                        a, _, _ = RA.run_method(z, cpl, "test", RA.method_of(name), prm)
                        camps = [c for c in ds["meta"]["campaigns"] if c["split"] == "test"]
                        rows[s].update(extra_fpr(ds, z["steps_test"], a, camps))
                det[split] = R2.agg2(rows)
                if split == "test":
                    for k in ("fpr_post_r3_outside_spans", "fpr_pre_r3_outside_spans", "fpr_pre_r3_outside_spans_no_maint"):
                        det[split][k] = dict(zip(("mean", "std"), C.mean_std([rows[s][k] for s in DEV_SEEDS])))
                    det["test_per_seed"] = rows
            det["mean_w_test"] = float(np.mean([np.mean(D[s]["w"][D[s]["z"]["steps_test"]]) for s in DEV_SEEDS]))
            row["cascade" if name == fam else "single"] = det
        res["candidates"][cpl] = row
        t = row["cascade"]["test"]
        C.log(f"{cpl:9s} LOCO F1={v['loco_f1']:.3f} LOCO FPR(a)={v['loco_fpr']:.4f} FPRout={v['loco_fpr_outside_spans']:.4f} "
              f"valFPR={v['val_fpr']:.4f} load={v['loco_frac_tier2']:.2f} adm={row['admissible']} | DEV TEST F1="
              f"{t['f1']['mean']:.3f} FPR(a)={t['fpr']['mean']:.4f} FPR(b)={t['fpr_outside_spans']['mean']:.4f} "
              f"postR3={t['fpr_post_r3_outside_spans']['mean']:.4f} recB={t['recall_stage2']['mean']:.2f} "
              f"load={t['frac_tier2']['mean']:.2f} single F1={row['single']['test']['f1']['mean']:.3f}")
    adm = [c for c in CPL if res["candidates"][c]["admissible"]]
    if adm:
        sel = max(adm, key=lambda c: (round(res["candidates"][c]["selection"]["loco_f1"], 4),
                                      -res["candidates"][c]["selection"]["loco_frac_tier2"]))
        why = "frozen R2 rule"
    else:
        sel, why = "all_mix", "fallback: no candidate admissible"
    res["selected"], res["why"] = sel, why
    # development reference rows (frozen original and refined_t2, from R2)
    r2 = C.load_json(C.RESULTS / "r2_t2.json")["details"]
    res["reference_dev_test"] = {"original (base/base)": r2["base/base"]["test_dev"],
                                 "refined_t2 (poll2_R4/kcb)": r2["poll2_R4/kcb"]["test_dev"]}
    res["env"] = C.env_info()
    res["note"] = ("SYNTHETIC testbed, development seeds 0-2. Selection on LOCO + validation day only; dev test reported. "
                   "FPR (a) = all normal windows, (b) = normal windows outside campaign spans (+10 min).")
    C.save_json(res, C.RESULTS / "r3_t2_coupling_dev.json")
    # addendum in the frozen config (merge; T1 section and frozen T2 fields untouched)
    p = C.RESULTS / "FROZEN_CONFIG.json"
    cfg = C.load_json(p)
    before = {k: v for k, v in cfg["T2"].items() if k != "refined_all_coupling"}
    t1ref_arg = {"all_fix2": "results/cache/t1r_s{seed}.npz", "all_o4r": "results/cache/t1r_o4_s{seed}.npz",
                 "all_mix": "results/cache/t1mix_s{seed}.npz"}[sel]
    cfg["T2"]["refined_all_coupling"] = dict(
        date=datetime.datetime.now().isoformat(timespec="seconds"), selected=sel, reason=why,
        candidates={c: dict(loco_f1=res["candidates"][c]["selection"]["loco_f1"],
                            loco_fpr_outside_spans=res["candidates"][c]["selection"]["loco_fpr_outside_spans"],
                            val_fpr=res["candidates"][c]["selection"]["val_fpr"],
                            loco_frac_tier2=res["candidates"][c]["selection"]["loco_frac_tier2"],
                            admissible=res["candidates"][c]["admissible"]) for c in CPL},
        rule="frozen R2 rule on seeds 0-2: max LOCO F1 s.t. val-day FPR <= 0.01 and LOCO FPR outside spans <= 0.01",
        final_command=f"python experiments/r3_t2_final.py --seed <s> --go --t1ref {t1ref_arg}",
        secondary=[c for c in CPL if c != sel], secondary_command="python experiments/r3_t2_coupling.py --final --seed <s> --go",
        code="experiments/r3_t2_coupling.py")
    assert {k: v for k, v in cfg["T2"].items() if k != "refined_all_coupling"} == before
    C.save_json(cfg, p)
    C.log(f"selected coupling: {sel} ({why}); addendum written")


def make_mix(seed):
    f = np.load(C.CACHE / f"t1r_s{seed}.npz")
    t1o = np.load(C.CACHE / f"t1_s{seed}.npz")
    np.savez_compressed(C.CACHE / f"t1mix_s{seed}.npz", z_ref=f["z_ref"], w_ref=t1o["w_meta"])


# ------------------------------------------------------------------------------------------------ final (supplementary)
def final_seed(seed):
    fz = R3.frozen()
    rf, cfg_c = fz["refined"], fz["refined_all_coupling"]
    ds = tb.get_dataset(seed)
    tokpack = P.tokenize(ds)
    camps = [c for c in ds["meta"]["campaigns"] if c["split"] == "test"]
    prim = C.load_json(C.RESULTS / f"r3_t2_s{seed}.json")["variants"]
    out = dict(seed=seed, selected=cfg_c["selected"], variants={}, check={})

    def run(name, F, w, z, rank, poll, casc, probs, sets_cache):
        key = (id(F), rank, poll)
        if key not in probs:
            X, sets = R3.features(F, ds, w, rf.get("poll_version", 2), rank, poll)
            sets_cache[id(F)] = sets
            probs[key] = R3.fit_predict(X, sets, ds, seed)
        sets = sets_cache[id(F)]
        zt = P.tier1_window_scores(z, sets["test"])
        thr = R3.thresholds(z, sets)
        a, st, g = R3.cascade(zt, thr, probs[key], casc)
        r = CA.evaluate_segment(ds, sets["test"], a, st, g, camps, w=w)
        r.update(extra_fpr(ds, sets["test"], a, camps))
        r["campaign_rows"] = M.campaign_metrics(camps, (sets["test"] + 1) * tb.STEP, a)["rows"]
        out["variants"][name] = r
        if name in prim:
            out["check"][name] = abs(prim[name]["f1"] - r["f1"]) + abs(prim[name]["fpr"] - r["fpr"])
        C.log(f"  seed {seed} {name:22s} F1={r['f1']:.3f} FPR={r['fpr']:.4f} FPRout={r['fpr_outside_spans']:.4f} "
              f"postR3={r['fpr_post_r3_outside_spans']:.4f} T2={r['frac_tier2']:.2f}"
              + (f"  (|diff| vs r3_t2_final {out['check'][name]:.1e})" if name in out["check"] else ""))

    probs, sc = {}, {}
    G.CONTEXT.clear()
    G.CONTEXT.update(seed=seed, graph_variant="meta", stage="supplementary (cached features)")
    t1o = R3.tier1_original(seed)
    t1d, w = window_of(seed, "meta", t1o["w"])
    F = P.extend_variant(seed, "meta", ds, tokpack, t1=t1d)
    r0 = int(F["rank_selection"]["r_star"])
    single = dict(family="single", q_hi=0)
    for name, (rank, poll, casc) in {
            "original": (r0, False, fz["original"]["cascade"]), "original_single": (r0, False, single),
            "refined_t2": (rf["rank"], rf["poll"], rf["cascade"]), "refined_t2_single": (rf["rank"], rf["poll"], single),
            "abl_cascade_only": (r0, False, rf["cascade"]),
            "abl_features_only": (rf["rank"], rf["poll"], fz["original"]["cascade"]),
            "abl_original_rank": (r0, rf["poll"], rf["cascade"])}.items():
        run(name, F, w, t1o["z"], rank, poll, casc, probs, sc)
    for cpl in CPL:
        t1 = coupling_t1(seed, cpl)
        t1d, w = window_of(seed, GVAR[cpl], t1["w"])
        G.CONTEXT.update(seed=seed, graph_variant=GVAR[cpl], candidate=cpl, stage="supplementary feature build")
        Fc = F if GVAR[cpl] == "meta" else P.extend_variant(seed, GVAR[cpl], ds, tokpack, t1=t1d)
        tag = "refined_all" if cpl == cfg_c["selected"] else cpl
        run(tag, Fc, w, t1["z"], rf["rank"], rf["poll"], rf["cascade"], probs, sc)
        run(tag + "_single", Fc, w, t1["z"], rf["rank"], rf["poll"], single, probs, sc)
        out["variants"][tag]["coupling"] = cpl
    out["guard_refits"] = G.LOG
    C.save_json(out, C.RESULTS / f"r3_t2_supp_s{seed}.json")


def aggregate():
    per = {s: C.load_json(C.RESULTS / f"r3_t2_supp_s{s}.json") for s in R3.FINAL_SEEDS
           if (C.RESULTS / f"r3_t2_supp_s{s}.json").exists()}
    keys = ["f1", "fpr", "fpr_outside_spans", "fpr_clean_support", "fpr_maintenance", "fpr_post_r3_outside_spans",
            "fpr_pre_r3_outside_spans", "fpr_pre_r3_outside_spans_no_maint", "recall_stage1", "recall_stage2",
            "recall_stage3", "recall_stage4", "frac_tier2", "campaign_detection_rate", "recall_campaigns_without_A"]
    names = sorted({n for s in per for n in per[s]["variants"]})
    summ = {}
    for n in names:
        summ[n] = {}
        for k in keys:
            vals = [per[s]["variants"][n].get(k) for s in per if n in per[s]["variants"]]
            vals = [v for v in vals if v is not None and np.isfinite(v)]
            if vals:
                summ[n][k] = dict(zip(("mean", "std"), C.mean_std(vals)), n=len(vals))
    paired = {}
    sec = [n for n in names if n.startswith("all_") and not n.endswith("_single")]
    pairs = [("original", "refined_all"), ("refined_t2", "refined_all"), ("original", "refined_t2")]
    pairs += [("original", n) for n in sec] + [("refined_t2", n) for n in sec]
    for ref, new in pairs:
        ss = [s for s in per if ref in per[s]["variants"] and new in per[s]["variants"]]
        if not ss:
            continue
        paired[f"{new}_vs_{ref}"] = {k: R3.bootstrap_diff([per[s]["variants"][ref].get(k, np.nan) for s in ss],
                                                          [per[s]["variants"][new].get(k, np.nan) for s in ss])
                                     for k in keys}
    res = dict(seeds=list(per), summary=summ, paired=paired, consistency_max_abs_diff_vs_r3_t2_final=max(
        [v for s in per for v in per[s]["check"].values()] or [float("nan")]),
        note="Supplementary rows (same frozen configuration and cached features as r3_t2_final.py): post-R3 / pre-R3 "
             "FPR outside spans and the non-selected Tier-1 couplings; paired bootstrap 95 % CIs over seeds.")
    C.save_json(res, C.RESULTS / "r3_t2_supp.json")
    p = C.RESULTS / "r3_t2.json"
    if p.exists():
        main = C.load_json(p)
        main["supplementary"] = res
        C.save_json(main, p)
    C.log(f"supplementary aggregation done (consistency {res['consistency_max_abs_diff_vs_r3_t2_final']:.1e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--make-mix", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.dev:
        assert a.seed in DEV_SEEDS
        dev_seed(a.seed)
    elif a.select:
        select()
    elif a.make_mix:
        make_mix(a.seed)
    elif a.final:
        assert a.go and a.seed in R3.FINAL_SEEDS, "final mode needs --go and a seed in 3..7"
        final_seed(a.seed)
    elif a.aggregate:
        aggregate()


if __name__ == "__main__":
    main()
