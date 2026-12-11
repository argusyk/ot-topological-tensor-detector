"""R1 / T1-diag: why does the meta-learned window not adapt, and what could any window policy gain here?

Per development seed (0-2), with the window-conditioned pretrained encoder of E2 (no fine-tuning):
  1. hypergradient dL_out/dlog w per block (constant w0 in {25, 100}), direct (outer-block normalisation) and
     inner-step paths, for benign-shift blocks (0-10 min after an R1/R2 onset/end) vs stationary blocks
     (> 20 min from any onset) on the training split, and attack vs normal blocks on the attack-train day;
  2. per-step loss vs fixed window w in {5,10,25,50,100,200} around benign onsets (train + val, no attacks);
  3. oracle window schedules over w in {10,25,50,100,200}: best fixed, CUSUM heuristic, (a) self-supervised
     loss oracle, (b) label-aware detection oracle, (c) benign-onset oracle, (d) any-onset oracle.
Thresholds: 99th percentile of validation; selection / reporting on the attack-train day; dev-test reported.
Outputs: results/r1_tier1_diag.json, results/cache/r1t1_diag_s<seed>.json/.npz, figures r1_t1_diag_*.
Run:  python experiments/r1_tier1_diag.py --seeds 0 1 2   (then --aggregate)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_tier1_common as RC  # noqa: E402  (sets sys.path)
import d2common as C
C.setup_threads(2)

import numpy as np

import testbed as tb
import tier1 as T1
import tier1_meta as TM

W_BANK = [5.0, 10.0, 25.0, 50.0, 100.0, 200.0]
W_OR = [10.0, 25.0, 50.0, 100.0, 200.0]
REL = (-60, 180)                  # relative window around onsets [steps]
ONSET_GRID = dict(w_s=[10.0, 25.0], w_l=[50.0, 100.0, 200.0], D=[30, 60, 120])


def sched_errors(bank, wsched):
    """Gather per-step errors from the fixed-window bank according to a per-step window schedule."""
    out = np.full_like(bank[W_OR[0]], np.nan)
    for w in np.unique(wsched[np.isfinite(wsched)]):
        m = wsched == w
        out[m] = bank[float(w)][m]
    return out


def onset_schedule(N, onsets, w_s, w_l, D):
    ws = np.full(N, w_l, np.float32)
    for o in onsets:
        ws[o:min(N, o + D)] = w_s
    return ws


def causal_schedules(bank, loss, ds, sb, B, lams=(0.0, 0.5, 0.9)):
    """(e) causal, label-free window selection from the self-supervised loss (added after the first seed-0
    diagnostic, see ROUNDS_T1.md): the window of block b is argmin_w of an exponential moving average (factor
    lam) of the log block-losses of blocks < b under each w of the grid (lam = 0: previous block only)."""
    N = len(loss[W_OR[0]])
    nb = int(np.ceil(N / B))
    blk = np.arange(N) // B
    cnt = np.bincount(blk, minlength=nb).astype(float)
    LL = np.stack([np.log(np.bincount(blk, np.nan_to_num(loss[w], nan=np.nanmedian(loss[w])), minlength=nb) / cnt
                          + 1e-6) for w in W_OR], 1)
    out = {}
    for lam in lams:
        E = np.zeros(len(W_OR))
        pick = np.zeros(nb, int)
        pick[0] = len(W_OR) - 1
        for b in range(1, nb):
            E = lam * E + (1 - lam) * LL[b - 1] if b > 1 else LL[0].copy()
            pick[b] = int(np.argmin(E))
        ws = np.array(W_OR)[pick][blk].astype(np.float32)
        _, _, m = RC.evaluate_scores(sched_errors(bank, ws), ws, ds, sb)
        m["w_share"] = {str(w): float((ws == w).mean()) for w in W_OR}
        out[f"causal_loss_lam{lam:g}"] = m
    return out


def run_seed(seed, cfg, only_causal=False):
    ds, Xs, sb, st = RC.prepare(seed)
    S = T1.Stream(Xs, cfg["lh"])
    enc0, us = RC.pretrained(seed, S, sb, cfg, Xs.shape[1])
    N = S.N
    meta = ds["meta"]
    lab = ds["lab_step"]
    B = cfg["B"]
    res = dict(seed=seed)
    tm = C.Timer()
    # ---------------------------------------------------------------- 2. error bank and loss curves
    bank = TM.error_bank(enc0, S, (0, N), cfg, W_BANK)
    loss = {w: np.nanmean(e, 1) for w, e in bank.items()}
    on_clean = RC.benign_onsets(meta, 0, sb["val"][1])                        # train + val: no attacks
    rel = np.arange(REL[0], REL[1])
    curves = {}
    for w in W_BANK:
        rows = [loss[w][o + rel] for o, _ in on_clean if o + REL[0] >= 300 and o + REL[1] < N]
        curves[w] = np.nanmean(np.array(rows), 0)
    # stationary reference: steps of train+val farther than 120 steps from any onset
    far = ~C_near(sb["val"][1], [o for o, _ in on_clean], 120)
    far[:300] = False
    stat_loss = {w: float(np.nanmean(loss[w][:sb["val"][1]][far])) for w in W_BANK}
    # per onset: which w gives the lowest loss over the first 10 min after the onset
    best_after = []
    for o, k in on_clean:
        v = [np.nanmean(loss[w][o:o + 60]) for w in W_OR]
        best_after.append(dict(onset=o, kind=k, best_w=W_OR[int(np.argmin(v))], loss=v))
    res["loss_curves"] = dict(rel=rel.tolist(), mean_loss={str(w): curves[w].tolist() for w in W_BANK},
                              stationary_mean_loss={str(w): stat_loss[w] for w in W_BANK},
                              n_onsets=len(on_clean), best_w_first10min=best_after)
    C.log(f"seed {seed}: bank + curves done ({tm.lap():.0f} s); stationary loss by w: "
          + ", ".join(f"{w:g}:{stat_loss[w]:.4f}" for w in W_BANK))
    # ---------------------------------------------------------------- 3. oracles
    orc = {}
    zs = {}
    for w in W_OR:
        z, cal, m = RC.evaluate_scores(bank[w], np.full(N, w, np.float32), ds, sb)
        zs[w] = z
        orc[f"fixed{int(w)}"] = m
    heur = T1.run_online(enc0, S, (0, N), T1.WindowRule("heuristic", cfg, w_fixed=100.0), P=16, train=False,
                         u_stats=us)
    _, _, orc["heuristic"] = RC.evaluate_scores(heur["err"], heur["w"], ds, sb)
    # (a) self-supervised loss oracle: per block of B steps, argmin of the block's own mean loss (hindsight)
    nb = int(np.ceil(N / B))
    blk = np.arange(N) // B
    L = np.stack([np.bincount(blk, np.nan_to_num(loss[w], nan=1e9), minlength=nb) for w in W_OR], 1)
    wa = np.array(W_OR)[np.argmin(L, 1)][blk].astype(np.float32)
    _, _, orc["oracle_loss"] = RC.evaluate_scores(sched_errors(bank, wa), wa, ds, sb)
    orc["oracle_loss"]["w_share"] = {str(w): float((wa == w).mean()) for w in W_OR}
    # (b) label-aware detection oracle (upper bound): normal block -> min score, attack block -> max score
    Z = np.stack([np.bincount(blk, np.nan_to_num(zs[w], nan=0.0), minlength=nb) for w in W_OR], 1)
    atk_blk = np.bincount(blk, (lab > 0).astype(float), minlength=nb) > 0
    pick = np.where(atk_blk, np.argmax(Z, 1), np.argmin(Z, 1))
    wb = np.array(W_OR)[pick][blk].astype(np.float32)
    zb = np.full(N, np.nan)
    for j, w in enumerate(W_OR):
        m = wb == w
        zb[m] = zs[w][m]
    va, vb = sb["val"]
    thr_b = float(np.nanpercentile(zb[va:vb], 99))
    ob = {}
    for name in ("atk", "test"):
        lo, hi = sb[name]
        r3 = meta["regimes"].get("r3")
        ob[name] = RC.eval_range(zb, wb, thr_b, lab, RC.benign_onsets(meta, lo, hi), lo, hi,
                                 r3_step=int(r3 / tb.STEP) if (r3 and name == "test") else None)
    orc["oracle_label"] = ob
    # (c) benign-onset oracle and (d) any-onset oracle; configuration chosen on the attack-train day AUPRC
    ben = [o for o, _ in RC.benign_onsets(meta, 0, N)]
    anyo = sorted(ben + RC.stage_onsets(lab, 0, N))
    for name, ons in (("oracle_benign_onset", ben), ("oracle_any_onset", anyo)):
        grid = []
        for w_s in ONSET_GRID["w_s"]:
            for w_l in ONSET_GRID["w_l"]:
                for D in ONSET_GRID["D"]:
                    ws = onset_schedule(N, ons, w_s, w_l, D)
                    _, _, m = RC.evaluate_scores(sched_errors(bank, ws), ws, ds, sb)
                    grid.append(dict(w_s=w_s, w_l=w_l, D=D, m=m))
        best = max(grid, key=lambda g: g["m"]["atk"]["auprc"])
        orc[name] = dict(best["m"], config=dict(w_s=best["w_s"], w_l=best["w_l"], D=best["D"]),
                         grid=[dict(w_s=g["w_s"], w_l=g["w_l"], D=g["D"], atk_auprc=g["m"]["atk"]["auprc"],
                                    atk_auroc=g["m"]["atk"]["auroc"], atk_fpr=g["m"]["atk"]["fpr"]) for g in grid])
    orc.update(causal_schedules(bank, loss, ds, sb, B))
    res["oracles"] = orc
    C.log(f"seed {seed}: oracles done ({tm.lap():.0f} s)")
    if only_causal:
        return res
    for k, v in orc.items():
        C.log(f"   {k:22s} atk AUROC={v['atk']['auroc']:.3f} AUPRC={v['atk']['auprc']:.3f} FPR={v['atk']['fpr']:.3f}"
              f" | dev-test AUROC={v['test']['auroc']:.3f} AUPRC={v['test']['auprc']:.3f} FPR={v['test']['fpr']:.3f}")
    # ---------------------------------------------------------------- 1. hypergradient probe
    hg = {}
    ben_all = [o for o, _ in RC.benign_onsets(meta, 0, N)]
    for split in ("train", "atk"):
        for w0 in (25.0, 100.0):
            p = TM.hypergrad_probe(enc0, S, sb[split], cfg, w0, P=16)
            s0 = p["start"]
            d_on = np.array([min([s - o for o in ben_all if s - o >= 0] or [10 ** 9]) for s in s0])
            d_abs = np.array([min([abs(s - o) for o in ben_all] or [10 ** 9]) for s in s0])
            yb = np.array([lab[s:s + B].max() for s in s0])
            groups = dict(shift=(d_on < 60) & (yb == 0), stationary=(d_abs > 120) & (yb == 0))
            if split == "atk":
                groups["attack"] = yb > 0
            g = {}
            for gn, m in groups.items():
                if m.sum() == 0:
                    continue
                dd, ii = p["direct"][m], p["inner"][m]
                g[gn] = dict(n=int(m.sum()), med_abs_direct=float(np.median(np.abs(dd))),
                             mean_direct=float(dd.mean()), sd_direct=float(dd.std()),
                             frac_neg_direct=float((dd < 0).mean()), med_abs_inner=float(np.median(np.abs(ii))),
                             mean_inner=float(ii.mean()), sum_sq_direct=float((dd ** 2).sum()),
                             mean_l_out=float(p["l_out"][m].mean()))
            tot = float((p["direct"] ** 2).sum())
            for gn in g:
                g[gn]["share_sum_sq"] = g[gn]["sum_sq_direct"] / tot
                g[gn]["share_blocks"] = g[gn]["n"] / len(s0)
            g["inner_over_direct_med"] = float(np.median(np.abs(p["inner"])) / np.median(np.abs(p["direct"])))
            hg[f"{split}_w{int(w0)}"] = g
            np.savez_compressed(C.CACHE / f"r1t1_diag_hg_s{seed}_{split}_w{int(w0)}.npz", **p, d_on=d_on,
                                d_abs=d_abs, yb=yb)
            C.log(f"seed {seed}: hypergrad {split} w0={w0:g}: " + "; ".join(
                f"{gn} n={v['n']} med|g|={v['med_abs_direct']:.2e} mean g={v['mean_direct']:.2e} "
                f"neg={v['frac_neg_direct']:.2f} share={v['share_sum_sq']:.3f}" for gn, v in g.items()
                if isinstance(v, dict)) + f"; inner/direct={g['inner_over_direct_med']:.3g}")
    res["hypergrad"] = hg
    res["time_s"] = tm.lap()
    C.save_json(res, C.CACHE / f"r1t1_diag_s{seed}.json")
    return res


def C_near(n, onsets, hw):
    import evalmetrics as M
    return M.near_mask(n, onsets, hw)


def aggregate(seeds):
    per = {s: C.load_json(C.CACHE / f"r1t1_diag_s{s}.json") for s in seeds}
    out = dict(seeds=seeds, per_seed=per, note="SYNTHETIC testbed; pretrained (window-conditioned) encoder of E2, "
               "no fine-tuning; thresholds = 99th pct of validation; 'atk' = attack-train day (validation), "
               "'test' = test period of seeds 0-2 (development data, not used for any choice)")
    summ = {}
    for k in per[seeds[0]]["oracles"]:
        summ[k] = {}
        for split in ("atk", "test"):
            summ[k][split] = {}
            for mk in ("auroc", "auprc", "fpr", "fpr_drift", "f1", "auroc_stage1", "auroc_stage2", "auroc_stage3",
                       "auroc_stage4", "w_mean", "w_std"):
                vals = [per[s]["oracles"][k][split][mk] for s in seeds]
                m, sd = C.mean_std(vals)
                summ[k][split][mk] = dict(mean=m, std=sd, per_seed=vals)
    out["oracle_summary"] = summ
    hs = {}
    for key in per[seeds[0]]["hypergrad"]:
        hs[key] = {}
        for gn, v in per[seeds[0]]["hypergrad"][key].items():
            if not isinstance(v, dict):
                hs[key][gn] = C.mean_std([per[s]["hypergrad"][key][gn] for s in seeds])
                continue
            hs[key][gn] = {mk: C.mean_std([per[s]["hypergrad"][key][gn][mk] for s in seeds]) for mk in v}
    out["hypergrad_summary"] = hs
    C.save_json(out, C.RESULTS / "r1_tier1_diag.json")
    figures(seeds, per)
    return out


LBL = {
    "en": dict(rel="Time from benign onset [min]", ratio="Loss relative to w = 50", w="w = {w:g}",
               shift="shift\n(train)", stat="stationary\n(train)", atk="attack\n(val. day)",
               stat_atk="stationary\n(val. day)", hg="|∂L_out/∂log w| at w = 25", fixed="best fixed",
               heuristic="CUSUM heuristic", oracle_loss="(a) loss oracle", oracle_benign_onset="(c) benign-onset oracle",
               oracle_any_onset="(d) any-onset oracle", oracle_label="(b) label-aware oracle",
               causal_loss_lam0_9="(e) causal loss-following",
               auprc="AUPRC (attack-train day)"),
    "uk": dict(rel="Час від доброякісної зміни режиму [хв]", ratio="Втрата відносно w = 50", w="w = {w:g}",
               shift="зсув\n(навч.)", stat="стаціонар\n(навч.)", atk="атака\n(день вал.)",
               stat_atk="стаціонар\n(день вал.)", hg="|∂L_out/∂log w| при w = 25", fixed="найкраще фіксоване",
               heuristic="евристика CUSUM", oracle_loss="(a) оракул втрати", oracle_benign_onset="(c) оракул доброякісних змін",
               oracle_any_onset="(d) оракул будь-яких змін", oracle_label="(b) оракул із мітками",
               causal_loss_lam0_9="(e) причинне слідування втраті",
               auprc="AUPRC (день навчальних атак)"),
}


def _smooth(y, k=6):
    yp = np.r_[np.full(k // 2, y[0]), y, np.full(k - k // 2 - 1, y[-1])]
    return np.convolve(yp, np.ones(k) / k, mode="valid")


def figures(seeds, per):
    import matplotlib.pyplot as plt
    import plotting as PL
    rel = np.array(per[seeds[0]]["loss_curves"]["rel"]) / 6.0
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(W_BANK)))
    hgs = {split: [np.load(C.CACHE / f"r1t1_diag_hg_s{s}_{split}_w25.npz") for s in seeds] for split in ("train", "atk")}
    orc_keys = ["heuristic", "oracle_loss", "causal_loss_lam0.9", "oracle_benign_onset", "oracle_any_onset",
                "oracle_label"]

    def mk(lang):
        lb = LBL[lang]
        fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.8), gridspec_kw=dict(width_ratios=[1.1, 1.0, 1.3]))
        ax = axs[0]
        ref = np.mean([per[s]["loss_curves"]["mean_loss"]["50.0"] for s in seeds], 0)
        for c, w in zip(cols, W_BANK):
            y = np.mean([per[s]["loss_curves"]["mean_loss"][str(w)] for s in seeds], 0)
            ax.plot(rel, _smooth(y) / _smooth(ref), color=c, lw=0.9, label=lb["w"].format(w=w))
        ax.axvline(0, color="0.4", lw=0.6, ls=":")
        ax.axhline(1, color="0.6", lw=0.5)
        ax.set_xlabel(lb["rel"])
        ax.set_ylabel(lb["ratio"])
        ax.legend(fontsize=5.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
        ax = axs[1]
        data, labels = [], []
        for split, groups in (("train", ("shift", "stationary")), ("atk", ("attack", "stationary"))):
            for gn in groups:
                v = []
                for d in hgs[split]:
                    yb, d_on, d_abs = d["yb"], d["d_on"], d["d_abs"]
                    m = dict(shift=(d_on < 60) & (yb == 0), stationary=(d_abs > 120) & (yb == 0), attack=yb > 0)[gn]
                    v.append(np.abs(d["direct"][m]))
                data.append(np.concatenate(v) + 1e-12)
                labels.append(lb["stat_atk"] if (split == "atk" and gn == "stationary") else
                              {"shift": lb["shift"], "stationary": lb["stat"], "attack": lb["atk"]}[gn])
        ax.boxplot(data, showfliers=False, widths=0.6)
        ax.set_yscale("log")
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=5.5, rotation=35, ha="right")
        ax.set_ylabel(lb["hg"])
        ax.yaxis._keep_fmt = True
        ax.xaxis._keep_fmt = True
        ax = axs[2]
        best_fixed = max([f"fixed{int(w)}" for w in W_OR],
                         key=lambda k: np.mean([per[s]["oracles"][k]["atk"]["auprc"] for s in seeds]))
        keys = [best_fixed] + orc_keys
        m = [np.mean([per[s]["oracles"][k]["atk"]["auprc"] for s in seeds]) for k in keys]
        sd = [np.std([per[s]["oracles"][k]["atk"]["auprc"] for s in seeds], ddof=1) for k in keys]
        ax.barh(range(len(keys)), m, xerr=sd, color=["#ff7f0e", "#2ca02c", "0.65", "0.5", "0.4", "0.3", "0.15"],
                capsize=2)
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([lb["fixed"] + f" (w = {best_fixed[5:]})" if k == best_fixed else lb[k.replace(".", "_")]
                            for k in keys], fontsize=6.5)
        ax.yaxis._keep_fmt = True
        ax.invert_yaxis()
        ax.set_xlabel(lb["auprc"])
        ax.set_xlim(0.5, 0.9)
        fig.tight_layout(w_pad=0.6)
        return fig

    PL.save_both(mk, "r1_t1_diag")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=RC.SEEDS_DEV)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--only-causal", action="store_true",
                    help="recompute only the error bank and the causal schedules (e) and merge them into the "
                         "existing per-seed JSON")
    a = ap.parse_args()
    cfg = dict(T1.DEFAULT_CFG)
    if a.only_causal:
        for s in a.seeds:
            new = run_seed(s, cfg, only_causal=True)
            p = C.CACHE / f"r1t1_diag_s{s}.json"
            old = C.load_json(p)
            old["oracles"].update({k: v for k, v in new["oracles"].items() if k.startswith("causal")})
            C.save_json(old, p)
    elif not a.aggregate:
        for s in a.seeds:
            run_seed(s, cfg)
    else:
        aggregate(a.seeds)
    C.log("r1_tier1_diag done")


if __name__ == "__main__":
    main()
