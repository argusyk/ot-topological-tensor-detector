"""R2 / T1-hai: pre-specified HAI 23.05 variants H3 and H4 (results/ROUNDS_T1.md, sections 3 and 2.3), with the
window policy family frozen by T1 after R2 ("refined O4": meta-CUSUM + episodic meta-training [+ FA outer loss]).
Evaluated on test1 (DEVELOPMENT data).  test2 is not read here (see r2_hai_final.py, run after the freeze).

H3  PCA residual + soft-window normalisation of the log residual (as H2) with the window chosen per 8-s block by
    the meta-CUSUM policy, meta-trained on train1 (first 90 %) with the wrapper's own next-block loss (Gaussian
    NLL of the log residual, 1/2 z^2 + log sd).  The hypergradient d loss / d log w is taken through linear
    interpolation in log w of the per-step loss on a window grid (16 values, geometric, 5 ... 3600 s); the wrapper
    has no trained parameters (no inner step).  Policy state signal: per-step 1/2 z^2 + 1/2 at the current window.
    Episodes: level / scale shifts injected into the standardised tags, residual recomputed.
H4  GRU encoder + the refined O4 policy (E8 procedure: pretraining, episodes, online fine-tuning on the last
    40 000 s before validation, 1 pass; seeds 0-2), mean aggregation.
Outputs: results/r2_hai_variants.json, results/cache/r2hai_* (models, scores).
Run:  python experiments/r2_hai_variants.py [--hai-dir PATH] --parts h3 h4 [--seeds 0 1 2] [--mu MU]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1_hai_common as RH  # noqa: E402
import r1_tier1_variants as R1  # noqa: E402
import d2common as C

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import tier1 as T1
import tier1_meta as TM

FT_LEN = 40000
W_H2 = 1800.0
H3_GRID = np.geomspace(5.0, 3600.0, 16)
H3_WMAX = 3600.0
H3_B, H3_P, H3_PASSES = 8, 8, 3


# ============================================================================================ H3: wrapper
def soft_stats(u, W, mu0, sd0, kappa=0.5, n0=5.0):
    """As r1_hai_common.soft_normalise, also returning the kernel sd (for the Gaussian NLL)."""
    from scipy.signal import fftconvolve
    u = np.asarray(u, np.float64)
    k = RH.kernel(W, kappa)
    s1 = fftconvolve(u, k)[: len(u)]
    s2 = fftconvolve(u ** 2, k)[: len(u)]
    m = np.minimum(np.cumsum(k)[np.minimum(np.arange(len(u)), len(k) - 1)], k.sum())
    mu = (s1 + n0 * mu0) / (m + n0)
    mm = np.maximum(m, 1e-12)
    var_w = np.maximum(s2 / mm - (s1 / mm) ** 2, 0.0)
    var = np.maximum((m * var_w + n0 * sd0 ** 2) / (m + n0), 1e-12)
    sd = np.sqrt(var)
    return (u - mu) / sd, sd


class WrapperGrid:
    """z and NLL of a log-residual stream on the window grid; differentiable interpolation in log w."""

    def __init__(self, u, mu0, sd0, grid=H3_GRID):
        zs, ls = [], []
        for W in grid:
            z, sd = soft_stats(u, W, mu0, sd0)
            zs.append(z)
            ls.append(0.5 * z ** 2 + np.log(sd))
        self.Z = torch.from_numpy(np.stack(zs, 1).astype(np.float32))
        self.L = torch.from_numpy(np.stack(ls, 1).astype(np.float32))
        self.lg = torch.from_numpy(np.log(grid).astype(np.float32))
        self.N = len(u)

    def at(self, idx, w):
        """idx: (n, B) int array, w: (n,) tensor -> z, nll (n, B) tensors, differentiable in w."""
        lw = torch.log(w.clamp(min=float(torch.exp(self.lg[0])), max=float(torch.exp(self.lg[-1]))))
        j = torch.clamp(torch.searchsorted(self.lg, lw.detach()) - 1, 0, len(self.lg) - 2)
        a = ((lw - self.lg[j]) / (self.lg[j + 1] - self.lg[j])).unsqueeze(1)
        ii = torch.from_numpy(np.asarray(idx))
        jj = j.unsqueeze(1).expand_as(ii)
        z = (1 - a) * self.Z[ii, jj] + a * self.Z[ii, jj + 1]
        nll = (1 - a) * self.L[ii, jj] + a * self.L[ii, jj + 1]
        return z, nll


def state_loss(z):
    return 0.5 * z.detach() ** 2 + 0.5


def run_wrapper(wg, lanes, pol, u_stats, train=False, passes=1, opt_pol=None, fa=None, warm_blocks=0, B=H3_B,
                H=50, log=None, tag=""):
    """Chronological lane-parallel pass of the policy over a WrapperGrid (O4 meta step without inner step)."""
    n_l = len(lanes)
    starts = np.array([s0 for s0, s, e in lanes])
    ends = np.array([e for s0, s, e in lanes])
    n_it = int(math.ceil(max(e - s0 for s0, s, e in lanes) / B))
    out_w = np.full(wg.N, np.nan, np.float32)
    out_z = np.full(wg.N, np.nan, np.float32)
    trace = []
    for ps in range(passes):
        st = pol.begin(n_l, H)
        for it in range(n_it - (1 if train else 0)):
            idx = starts[:, None] + it * B + np.arange(B)[None, :]
            valid = idx < ends[:, None]
            if not valid.any():
                break
            idx_c = np.minimum(idx, ends[:, None] - 1)
            with torch.no_grad():
                w_blk = pol.window(st)
                z, _ = wg.at(idx_c, w_blk)
            pol.push(st, TM.to_u(state_loss(z), u_stats), valid)
            if not train:
                for li, (s0, s, e) in enumerate(lanes):
                    sel = valid[li] & (idx[li] >= s)
                    out_w[idx[li][sel]] = w_blk[li].item()
                    out_z[idx[li][sel]] = z[li].numpy()[sel]
                continue
            if it < warm_blocks:
                continue
            idx2 = idx + B
            valid2 = idx2 < ends[:, None]
            if not valid2.any():
                continue
            w_next = pol.window(st)
            z2, nll2 = wg.at(np.minimum(idx2, ends[:, None] - 1), w_next)
            v2 = torch.from_numpy(valid2)
            loss = nll2[v2].mean()
            if fa is not None:
                loss = loss / fa["c1"] + fa["mu"] * F.softplus(z2 - fa["tau"])[v2].mean() / fa["c2"]
            gp = torch.autograd.grad(loss, list(pol.parameters()), allow_unused=True)
            opt_pol.zero_grad()
            for p, gg in zip(pol.parameters(), gp):
                p.grad = None if gg is None else gg
            nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt_pol.step()
            trace.append(float(w_blk.mean()))
            if log and it % 1000 == 0:
                log(f"  [{tag}] pass {ps} it {it}/{n_it} w={w_blk.mean().item():.0f} (sd {w_blk.std().item():.0f}) "
                    f"{pol.params_dict() if hasattr(pol, 'params_dict') else ''}")
    return dict(w=out_w, z=out_z, w_trace=trace)


def h3_episode(Xtr, pca, rng, lo, hi, mu0, sd0, rc, n_lanes=16, n_meta_blocks=None):
    """Episode for H3: 16 segments of the training range, each with one or two level/scale shifts injected into the
    standardised tags in its meta part; history long enough for the largest window."""
    n_meta_blocks = n_meta_blocks or rc["ep_blocks"]
    hist = int(3 * 0.5 * H3_WMAX) + 1
    L = hist + (rc["ep_warm"] + n_meta_blocks + 1) * H3_B
    us, lanes, off = [], [], 0
    for p in range(n_lanes):
        a = int(rng.integers(lo, hi - L))
        seg = Xtr[a:a + L].copy()
        m0 = hist + rc["ep_warm"] * H3_B
        for _ in range(1 + int(rng.random() < 0.3)):
            on = int(rng.integers(m0 + H3_B, m0 + (n_meta_blocks - 4) * H3_B))
            end = L if rng.random() < 0.5 else min(L, on + int(rng.integers(3 * H3_B, 40 * H3_B)))
            TM.augment_segment(seg, on, end, rng)
        us.append(np.log(RH.pca_residual(pca, seg) + 1e-6))
        lanes.append((off + hist, off + hist, off + L - 1))
        off += L
    # grid computed per segment (history does not cross segment borders)
    grids = [WrapperGrid(u, mu0, sd0) for u in us]
    wg = grids[0]
    wg.Z = torch.cat([g.Z for g in grids], 0)
    wg.L = torch.cat([g.L for g in grids], 0)
    wg.N = off
    return wg, lanes


def run_h3(Xtr, Xte, y, mu=None, seed=0):
    rc = TM.R_CFG
    n = len(Xtr)
    n_tr = int(0.9 * n)
    pca = RH.fit_pca(Xtr, seed=0)
    s_tr, s_te = RH.pca_residual(pca, Xtr), RH.pca_residual(pca, Xte)
    u_tr, u_te = np.log(s_tr + 1e-6), np.log(s_te + 1e-6)
    mu0, sd0 = float(u_tr[n_tr:].mean()), float(u_tr[n_tr:].std())
    tm = C.Timer()
    wg_tr = WrapperGrid(u_tr, mu0, sd0)
    wg_te = WrapperGrid(u_te, mu0, sd0)
    # constants at the H2 window
    z18, sd18 = soft_stats(u_tr[:n_tr], W_H2, mu0, sd0)
    per18 = 0.5 * z18 ** 2 + 0.5
    us = (float(np.log(per18 + 1e-4).mean()), float(np.log(per18 + 1e-4).std()))
    fa = None
    if mu is not None:
        zv, _ = soft_stats(u_tr, W_H2, mu0, sd0)
        tau = float(np.percentile(zv[n_tr:], 99))
        nll18 = 0.5 * z18 ** 2 + np.log(sd18)
        fa = dict(mu=float(mu), tau=tau, c1=float(nll18.std()), c2=float(np.log1p(np.exp(z18 - tau)).mean()))
    torch.manual_seed(seed)
    pol = TM.MetaCusum(H3_WMAX, k=0.5, h=5.0, w_r=10.0, g=1.0, temp=rc["mc_temp"], beta=rc["mc_beta"])
    opt = torch.optim.Adam(pol.parameters(), lr=rc["mc_lr"])
    rng = np.random.default_rng(10_000 + seed)
    hist = int(3 * 0.5 * H3_WMAX) + 1
    for e in range(rc["ep_n"]):
        wg_e, lanes = h3_episode(Xtr, pca, rng, 0, n_tr, mu0, sd0, rc)
        run_wrapper(wg_e, lanes, pol, us, train=True, opt_pol=opt, fa=fa, warm_blocks=rc["ep_warm"])
        if e % 10 == 0 or e == rc["ep_n"] - 1:
            C.log(f"  [H3 ep] episode {e}/{rc['ep_n']} {pol.params_dict()}")
    t_ep = tm.lap()
    lanes = TM.lanes_for(hist, n_tr, H3_P, 0)
    run_wrapper(wg_tr, lanes, pol, us, train=True, passes=H3_PASSES, opt_pol=opt, fa=fa, log=C.log, tag="H3 online")
    t_on = tm.lap()
    ov = run_wrapper(wg_tr, [(n_tr - 4096, n_tr, n)], pol, us)          # validation, 1 lane, state warm-up
    ot = run_wrapper(wg_te, [(0, 0, len(u_te))], pol, us)
    thr = float(np.nanpercentile(ov["z"][n_tr:], 99))
    out = dict(params=pol.params_dict(), u_stats=us, fa=fa, prior=dict(mu0=mu0, sd0=sd0), thr=thr,
               t_episodic_s=t_ep, t_online_s=t_on, w_mean=float(np.nanmean(ot["w"])), w_std=float(np.nanstd(ot["w"])),
               w_quantiles=[float(q) for q in np.nanpercentile(ot["w"], [5, 25, 50, 75, 95])])
    out["test1"] = RH.metrics(ot["z"], y, thr)
    torch.save(pol.state_dict(), C.CACHE / "r2hai_h3_pol.pt")
    np.savez_compressed(C.CACHE / "r2hai_h3_scores.npz", z_val=ov["z"][n_tr:], z_te=ot["z"], w_te=ot["w"])
    r = out["test1"]
    C.log(f"  H3: AUROC={r['auroc']:.3f} AUPRC={r['auprc']:.3f} F1={r['f1']:.3f} FPR={r['fpr']:.4f} "
          f"evRec={r['event_recall']:.2f} (chance {r['event_recall_chance_mean']:.2f}) segP={r['segment_precision']:.2f} "
          f"evF1={r['event_f1']:.2f} FA/h={r['false_segments_per_hour']:.2f} w={out['w_mean']:.0f}+-{out['w_std']:.0f}")
    C.save_json(out, C.CACHE / "r2hai_h3.json")
    return out


# ============================================================================================ H4: GRU + policy
def run_h4(seed, Xtr, Xte, y, cfg, mu=None):
    C.seed_all(seed)
    n = len(Xtr)
    n_tr = int(0.9 * n)
    Str, Ste = T1.Stream(Xtr, cfg["lh"]), T1.Stream(Xte, cfg["lh"])
    tm = C.Timer()
    pp = C.CACHE / f"r2hai_h4_s{seed}_pre_enc.pt"
    enc0 = T1.Encoder(Xtr.shape[1], cfg["hidden"])
    if pp.exists():
        enc0.load_state_dict(torch.load(str(pp)))
    else:
        T1.pretrain(enc0, Str, (cfg["lh"], n_tr), cfg, n_updates=1200, seed=seed, log=C.log)
        torch.save(enc0.state_dict(), str(pp))
    ft = (n_tr - FT_LEN, n_tr)
    us = T1.loss_stats(enc0, Str, ft, cfg)
    enc = TM.clone_enc(enc0)
    spec = dict(pol="mcusum", ep=True, mu=mu)
    pol, opt_pol = R1.make_policy(spec, cfg, seed)
    fa = None
    if mu is not None:
        cal0 = TM.fit_zfn(enc0, Str, (n_tr, n - 1), cfg, w=50.0)
        c1, c2, tau = TM.fa_constants(enc0, Str, ft, cfg, cal0, w=50.0)
        fa = dict(zfn=TM.ZFn(cal0), tau=tau, c1=c1, c2=c2, mu=float(mu))
    TM.episodic_meta(enc, Xtr, (cfg["lh"], n_tr), pol, opt_pol, cfg, us, seed=seed, aug_kw={}, fa=fa, log=C.log,
                     tag=f"H4 s{seed} ep")
    opt_enc = torch.optim.Adam(enc.parameters(), lr=cfg["lr_enc"])
    TM.run_policy(enc, Str, TM.lanes_for(ft[0], ft[1], 8, 0), pol, cfg, us, train=True, passes=1, opt_enc=opt_enc,
                  opt_pol=opt_pol, fa=fa, record=False, log=C.log, tag=f"H4 s{seed}")
    t_train = tm.lap()
    ov = TM.score_policy(enc, Str, (n_tr, n), pol, cfg, us, P=16)
    ot = TM.score_policy(enc, Ste, (0, len(Xte)), pol, cfg, us, P=32)
    ev, et = ov["err"][n_tr:n - 1], ot["err"]
    cal = T1.ScoreCalibrator().fit(ev)
    out = dict(seed=seed, spec=spec, params=pol.params_dict(), t_train_s=t_train, t_score_s=tm.lap(),
               w_mean=float(np.nanmean(ot["w"])), w_std=float(np.nanstd(ot["w"])))
    out["mean_agg"] = RH.metrics(cal.score(et), y, cal.thr[99])
    p = C.CACHE / f"r2hai_h4_s{seed}"
    torch.save(enc.state_dict(), str(p) + "_enc.pt")
    torch.save(pol.state_dict(), str(p) + "_pol.pt")
    C.save_json(dict(u_stats=us, n_tr=n_tr, ft=ft, spec=spec), str(p) + "_info.json")
    np.savez_compressed(str(p) + "_err.npz", err_val=ev.astype(np.float16), err_test1=et.astype(np.float16),
                        w_test1=ot["w"].astype(np.float32))
    C.save_json(out, str(p) + ".json")
    r = out["mean_agg"]
    C.log(f"  H4 seed {seed}: AUROC={r['auroc']:.3f} AUPRC={r['auprc']:.3f} F1={r['f1']:.3f} FPR={r['fpr']:.4f} "
          f"evRec={r['event_recall']:.2f} segP={r['segment_precision']:.2f} evF1={r['event_f1']:.2f} "
          f"FA/h={r['false_segments_per_hour']:.2f} w={out['w_mean']:.1f}+-{out['w_std']:.1f}")
    return out


def aggregate(seeds):
    out = dict(note="REAL data (HAI 23.05). test1 = DEVELOPMENT data; thresholds = 99th percentile of validation "
                    "(last 10 % of train1). test2 not used here.")
    p3 = C.CACHE / "r2hai_h3.json"
    if p3.exists():
        out["h3"] = C.load_json(p3)
    per = {s: C.load_json(C.CACHE / f"r2hai_h4_s{s}.json") for s in seeds
           if (C.CACHE / f"r2hai_h4_s{s}.json").exists()}
    if per:
        out["h4_per_seed"] = per
        summ = {}
        for mk, v in per[next(iter(per))]["mean_agg"].items():
            vals = [per[s]["mean_agg"][mk] for s in per]
            if all(isinstance(x, (int, float)) for x in vals):
                m, sd = C.mean_std(vals)
                summ[mk] = dict(mean=m, std=sd, per_seed=vals)
        out["h4_summary"] = summ
    C.save_json(out, C.RESULTS / "r2_hai_variants.json")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hai-dir", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--parts", nargs="*", default=["h3", "h4"])
    ap.add_argument("--mu", type=float, default=None, help="FA weight if the frozen family contains T1-d")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if not a.aggregate:
        Xtr, Xte, y, _ = RH.load(RH.hai_dir(a.hai_dir))
        C.log(f"HAI loaded: train {Xtr.shape}, test1 {Xte.shape}")
        cfg = dict(T1.DEFAULT_CFG)
        if "h3" in a.parts:
            run_h3(Xtr, Xte, y, mu=a.mu)
        if "h4" in a.parts:
            for s in a.seeds:
                run_h4(s, Xtr, Xte, y, cfg, mu=a.mu)
    aggregate(a.seeds)
    C.log("r2_hai_variants done")


if __name__ == "__main__":
    main()
