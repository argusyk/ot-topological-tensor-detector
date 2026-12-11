"""R1 / T1-a..d: refined meta-learned windows vs the E2 baselines on the synthetic testbed (seeds 0-2 only).

Variants (all start from the same window-conditioned pretrained encoder per seed, as in E2):
  baselines (E2 procedure, tier1.train_variant): fixed25, fixed100, fixed200, heuristic, meta (O4), nometa
  o4x     O4 policy through the new runner (tier1_meta.run_policy) - checks the runner against 'meta'
  b       T1-b  change-aware state [u, du, CUSUM g/h, EMA8(u)-EMA64(u)], online meta-learning as O4
  a       T1-a  episodic meta-training with generic injected shifts (encoder frozen), then online as O4
  d03,d3  T1-d  false-alarm-aligned outer loss, mu = 0.3 / 3
  c       T1-c  meta-CUSUM (structured, initialised at the heuristic), online meta-learning
  c_init        the same policy without meta-updates (encoder fine-tuned with its windows)
  abd           a + b + d (mu = 1)
  ac            a + c
Selection metrics: attack-train day (validation), thresholds from the validation split; the test period of
seeds 0-2 is reported as development data only.
Outputs: results/cache/r1t1_s<seed>_<variant>.json / _zw.npz / _enc.pt / _pol.pt; with --aggregate:
results/r1_tier1_variants.json and figures r1_t1_variants_*.
Run:  python experiments/r1_tier1_variants.py --seeds 0 [--variants ...];  then --aggregate
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_tier1_common as RC  # noqa: E402
import d2common as C
C.setup_threads(2)

import numpy as np
import torch

import tier1 as T1
import tier1_meta as TM

ROUND = "r1"           # cache prefix <ROUND>t1_ and output names; the R2 script sets ROUND = "r2"


def cpath(seed, v, read=False):
    """Cache path stem of a (seed, variant); when reading, fall back to the R1 cache (baselines are shared)."""
    p = C.CACHE / f"{ROUND}t1_s{seed}_{v}"
    if read and not Path(str(p) + ".json").exists():
        p = C.CACHE / f"r1t1_s{seed}_{v}"
    return p


BASE = ["fixed10", "fixed25", "fixed50", "fixed100", "fixed200", "heuristic", "meta", "nometa"]
NEW = ["o4x", "b", "a", "d03", "d3", "c", "c_init", "abd", "ac"]
SPEC = {   # policy, n_in, episodic, fa mu, policy meta-updates
    "o4x": dict(pol="lstm", n_in=2, ep=False, mu=None),
    "b": dict(pol="lstm", n_in=4, ep=False, mu=None),
    "a": dict(pol="lstm", n_in=2, ep=True, mu=None),
    "d03": dict(pol="lstm", n_in=2, ep=False, mu=0.3),
    "d3": dict(pol="lstm", n_in=2, ep=False, mu=3.0),
    "c": dict(pol="mcusum", ep=False, mu=None),
    "c_init": dict(pol="mcusum", ep=False, mu=None, frozen=True),
    "abd": dict(pol="lstm", n_in=4, ep=True, mu=1.0),
    "ac": dict(pol="mcusum", ep=True, mu=None),
}


def make_policy(spec, cfg, seed):
    torch.manual_seed(seed)
    if spec["pol"] == "lstm":
        pol = TM.PolicyX(spec["n_in"], cfg["pol_hidden"], cfg["w_max"])
        lr = cfg["lr_pol"]
    else:
        pol = TM.MetaCusum(cfg["w_max"], k=cfg["heur_k"], h=cfg["heur_h"], w_r=cfg["heur_reset"], g=1.0,
                           temp=TM.R_CFG["mc_temp"], beta=TM.R_CFG["mc_beta"], residual=spec.get("residual", False))
        lr = TM.R_CFG["mc_lr"]
    return pol, torch.optim.Adam(pol.parameters(), lr=lr)


def train_new(v, enc0, S, Xs, sb, st, cfg, seed, us, fa_base, log=C.log):
    spec = SPEC[v]
    enc = TM.clone_enc(enc0)
    pol, opt_pol = make_policy(spec, cfg, seed)
    if spec.get("frozen"):
        opt_pol = None
    fa = None
    if spec["mu"] is not None:
        fa = dict(fa_base, mu=spec["mu"])
    tm = C.Timer()
    ep_trace = None
    if spec["ep"]:
        aug_kw = dict(mu=st.mu, sd=st.sd, logcount_idx=TM.TB_LOGCOUNT_IDX, iat_idx=TM.TB_IAT_IDX)
        ep_trace = TM.episodic_meta(enc, Xs, sb["train"], pol, opt_pol, cfg, us, seed=seed, aug_kw=aug_kw, fa=fa,
                                    log=log, tag=f"s{seed} {v} ep")
    t_ep = tm.lap()
    opt_enc = torch.optim.Adam(enc.parameters(), lr=cfg["lr_enc"])
    lanes = TM.lanes_for(sb["train"][0], sb["train"][1], 8, 0)
    TM.run_policy(enc, S, lanes, pol, cfg, us, train=True, passes=3, opt_enc=opt_enc, opt_pol=opt_pol, fa=fa,
                  record=False, log=log, tag=f"s{seed} {v}")
    t_on = tm.lap()
    return enc, pol, dict(t_episodic_s=t_ep, t_online_s=t_on, ep_trace=ep_trace)


def run_seed(seed, variants, cfg):
    ds, Xs, sb, st = RC.prepare(seed)
    S = T1.Stream(Xs, cfg["lh"])
    enc0, us = RC.pretrained(seed, S, sb, cfg, Xs.shape[1])
    fa_base = None
    if any(SPEC.get(v, {}).get("mu") is not None for v in variants):
        cal0 = TM.fit_zfn(enc0, S, sb["val"], cfg, w=50.0)
        c1, c2, tau = TM.fa_constants(enc0, S, sb["train"], cfg, cal0, w=50.0)
        fa_base = dict(zfn=TM.ZFn(cal0), tau=tau, c1=c1, c2=c2)
        C.log(f"seed {seed}: FA constants c1={c1:.4g} c2={c2:.4g} tau={tau:.3f}")
    for v in variants:
        tm = C.Timer()
        C.log(f"seed {seed} variant {v}")
        info = {}
        if v in BASE:
            mode = v if not v.startswith("fixed") else "fixed"
            wf = float(v[5:]) if v.startswith("fixed") else 100.0
            enc, rule = T1.train_variant(mode, enc0, S, sb["train"], cfg, seed, w_fixed=wf, passes=3, u_stats=us,
                                         log=C.log)
            t_train = tm.lap()
            out = T1.score_variant(enc, rule, S, (0, S.N))
            pol = rule.policy
        else:
            enc, pol, info = train_new(v, enc0, S, Xs, sb, st, cfg, seed, us, fa_base)
            t_train = tm.lap()
            out = TM.score_policy(enc, S, (0, S.N), pol, cfg, us, P=16)
            if hasattr(pol, "params_dict"):
                info["mcusum_params"] = pol.params_dict()
            info["spec"] = dict(SPEC[v])
        t_score = tm.lap()
        z, cal, m = RC.evaluate_scores(out["err"], out["w"], ds, sb)
        m.update(info, t_train_s=t_train, t_score_s=t_score, variant=v, seed=seed)
        p = cpath(seed, v)
        C.save_json(m, str(p) + ".json")
        np.savez_compressed(str(p) + "_zw.npz", z=z.astype(np.float32), w=out["w"].astype(np.float32))
        torch.save(enc.state_dict(), str(p) + "_enc.pt")
        if pol is not None:
            torch.save(pol.state_dict(), str(p) + "_pol.pt")
        a, t = m["atk"], m["test"]
        C.log(f"  {v}: VAL(atk) AUROC={a['auroc']:.3f} AUPRC={a['auprc']:.3f} F1={a['f1']:.3f} FPR={a['fpr']:.3f} "
              f"FPRdrift={a['fpr_drift']:.3f} w={a['w_mean']:.1f}+-{a['w_std']:.1f} | dev-test AUROC={t['auroc']:.3f} "
              f"AUPRC={t['auprc']:.3f} FPR={t['fpr']:.3f}  [{t_train:.0f}+{t_score:.0f} s]")


METRICS = ["auroc", "auprc", "f1", "fpr", "fpr_drift", "fpr_stationary", "best_f1_oracle", "auroc_stage1",
           "auroc_stage2", "auroc_stage3", "auroc_stage4", "recall_stage1", "recall_stage2", "recall_stage3",
           "recall_stage4", "w_mean", "w_std", "w_near_shift", "w_far", "w_attack", "w_normal", "fpr_post_r3"]


def aggregate(seeds, variants):
    per = {}
    for v in variants:
        per[v] = {}
        for s in seeds:
            p = Path(str(cpath(s, v, read=True)) + ".json")
            if p.exists():
                per[v][s] = C.load_json(p)
    variants = [v for v in variants if len(per[v]) == len(seeds)]
    summ = {}
    for v in variants:
        summ[v] = {}
        for split in ("atk", "test"):
            summ[v][split] = {}
            for k in METRICS:
                vals = [per[v][s][split].get(k) for s in seeds]
                if all(isinstance(x, (int, float)) for x in vals):
                    mm, sd = C.mean_std(vals)
                    summ[v][split][k] = dict(mean=mm, std=sd, per_seed=vals)
    # paired comparisons on the attack-train day (decision rule of ROUNDS_T1.md)
    def paired(v, ref):
        out = {}
        for k in ("auprc", "auroc", "fpr"):
            d = [per[v][s]["atk"][k] - per[ref][s]["atk"][k] for s in seeds]
            out[k] = dict(mean=float(np.mean(d)), per_seed=d, n_pos=int(sum(x > 0 for x in d)))
        out["helps"] = bool(out["auprc"]["mean"] > 0 and out["auprc"]["n_pos"] >= 2 and out["auroc"]["mean"] >= -0.01
                            and out["fpr"]["mean"] <= 0.01)
        return out
    best_fixed = max([v for v in variants if v.startswith("fixed")],
                     key=lambda v: summ[v]["atk"]["auprc"]["mean"])
    comp = {}
    for v in variants:
        if v in ("meta",):
            continue
        comp[v] = dict(vs_meta=paired(v, "meta") if "meta" in variants else None,
                       vs_heuristic=paired(v, "heuristic") if "heuristic" in variants else None,
                       vs_best_fixed=paired(v, best_fixed))
        if v == "c" and "c_init" in variants:
            comp[v]["vs_c_init"] = paired("c", "c_init")
        if v == "ac" and "c_init" in variants:
            comp[v]["vs_c_init"] = paired("ac", "c_init")
    out = dict(seeds=seeds, variants=variants, best_fixed_on_val=best_fixed, summary=summ, paired=comp,
               per_seed=per, cfg=dict(T1.DEFAULT_CFG), r_cfg=TM.R_CFG,
               note="SYNTHETIC testbed. 'atk' = attack-train day (validation, used for decisions); 'test' = test "
                    "period of seeds 0-2 (development data, NOT final). Threshold = 99th pct of validation scores.")
    C.save_json(out, C.RESULTS / f"{ROUND}_tier1_variants.json")
    figures(seeds, variants, summ)
    return out


LBL = {"en": dict(auprc="AUPRC", auroc="AUROC", fpr="FPR at threshold", wsd="within-seed sd of ŵ [steps]",
                  title_atk="attack-train day (validation)"),
       "uk": dict(auprc="AUPRC", auroc="AUROC", fpr="FPR за порогом", wsd="sd ŵ у межах сіду [кроки]",
                  title_atk="день навчальних атак (валідація)")}
NAMES = {"en": {"fixed10": "fixed 10", "fixed50": "fixed 50", "fixed25": "fixed 25", "fixed100": "fixed 100", "fixed200": "fixed 200", "heuristic": "CUSUM heuristic",
                "meta": "O4 meta", "nometa": "O4 no-meta", "o4x": "O4 meta (new runner)", "b": "b: change-aware state",
                "a": "a: episodic + shifts", "d03": "d: FA loss μ=0.3", "d3": "d: FA loss μ=3",
                "c": "c: meta-CUSUM", "c_init": "c at init (no meta)", "abd": "a+b+d", "ac": "a+c"},
         "uk": {"fixed10": "фікс. 10", "fixed50": "фікс. 50", "fixed25": "фікс. 25", "fixed100": "фікс. 100", "fixed200": "фікс. 200", "heuristic": "евристика CUSUM",
                "meta": "O4 мета", "nometa": "O4 без мета", "o4x": "O4 мета (новий цикл)", "b": "b: стан зі змінами",
                "a": "a: епізоди + зсуви", "d03": "d: FA-втрата μ=0,3", "d3": "d: FA-втрата μ=3",
                "c": "c: мета-CUSUM", "c_init": "c без метанавчання", "abd": "a+b+d", "ac": "a+c"}}


def figures(seeds, variants, summ):
    import matplotlib.pyplot as plt
    import plotting as PL

    def mk(lang):
        lb = LBL[lang]
        fig, axs = plt.subplots(1, 4, figsize=(7.6, max(3.0, 0.8 + 0.15 * len(variants))), sharey=True)
        y = np.arange(len(variants))
        for ax, k in zip(axs, ["auprc", "auroc", "fpr", "w_std"]):
            m = [summ[v]["atk"][k]["mean"] for v in variants]
            sd = [summ[v]["atk"][k]["std"] for v in variants]
            col = ["#2ca02c" if v == "heuristic" else ("#ff7f0e" if v.startswith("fixed") else
                   ("#1f77b4" if v in ("meta", "nometa", "o4x") else "#9467bd")) for v in variants]
            ax.barh(y, m, xerr=sd, color=col, capsize=1.5)
            ax.set_xlabel(lb["wsd"] if k == "w_std" else lb[k], fontsize=7)
            if k in ("auprc", "auroc"):
                ax.set_xlim(min(m) - 0.05, max(m) + 0.03)
        axs[0].set_yticks(y)
        axs[0].set_yticklabels([NAMES[lang].get(v, v) for v in variants], fontsize=6.5)
        for ax in axs:
            ax.yaxis._keep_fmt = True     # categorical axis: keep the variant names (plotting.localize_axes)
        axs[0].invert_yaxis()
        fig.suptitle(lb["title_atk"], fontsize=8)
        fig.tight_layout()
        return fig

    PL.save_both(mk, f"{ROUND}_t1_variants")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=RC.SEEDS_DEV)
    ap.add_argument("--variants", nargs="*", default=BASE + NEW)
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    cfg = dict(T1.DEFAULT_CFG)
    if a.aggregate:
        aggregate(a.seeds, a.variants)
    else:
        for s in a.seeds:
            run_seed(s, a.variants, cfg)
    C.log("r1_tier1_variants done")


if __name__ == "__main__":
    main()
