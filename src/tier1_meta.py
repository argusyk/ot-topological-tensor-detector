"""Track T1 (improvement rounds): diagnostics and refined meta-learned windows for Tier 1.

New code only: ``tier1.py`` keeps its API and its behaviour for the existing window rules ('meta', 'nometa',
'fixed', 'heuristic').  This module adds

* ``LaneState``      per-lane policy state built from the loss history (O4: u = standardised log-loss, du);
                     optional change-aware features (T1-b): CUSUM statistic g/h and EMA_8(u) - EMA_64(u).
* ``PolicyX``        LSTM policy on an arbitrary state (O4 eq. 1); with n_in = 2 it is the O4 policy.
* ``MetaCusum``      structured, differentiable CUSUM-gated window ("meta-CUSUM", T1-c): soft reset to w_r when
                     the CUSUM statistic exceeds h, growth g per step otherwise, soft cap W_max; parameters
                     (k, h, w_r, g) initialised at the heuristic of tier1.py and meta-learned by the O4
                     hypergradient (BPTT truncated to one block).
* ``run_policy``     lane-parallel chronological pass for these policies: training with the O4 online
                     hypergradient through one differentiable inner SGD step (optionally with the
                     false-alarm-aligned outer loss of T1-d) or scoring with frozen parameters.
* ``episodic_meta``  T1-a: offline meta-training of the policy on short training episodes with generic injected
                     benign-type shifts (level / scale / count-rate changes on random channels).
* diagnostics (T1-diag): ``error_bank`` (per-step errors for fixed windows), ``hypergrad_probe`` (dL_out/dlog w
                     per block, direct and inner-step paths).
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call

import tier1 as T1

# log1p-transformed count features of tier1.stream_features (requests per fc group, responses, exceptions,
# wide-quantity requests, missing responses) and the inter-arrival statistics (scaled by 1/c under a rate change)
TB_LOGCOUNT_IDX = list(range(8, 18)) + [20, 23]
TB_IAT_IDX = [21, 22]

R_CFG = dict(
    # change-aware state (T1-b)
    st_k=0.5, st_h=5.0, st_as=1.0 / 8, st_al=1.0 / 64,
    # meta-CUSUM (T1-c)
    mc_temp=0.5, mc_beta=0.1, mc_lr=1e-2,
    # episodic meta-training (T1-a)
    ep_n=40, ep_lanes=16, ep_warm=8, ep_blocks=16,
    # false-alarm-aligned outer loss (T1-d)
    fa_mu=1.0,
)


# ================================================================================================ state
class LaneState:
    """Per-lane history of policy inputs built from the per-step losses (detached data, no parameters).
    Features per step: u, du (O4) [+ g/h, EMA_s(u) - EMA_l(u) when n_in = 4]."""

    def __init__(self, n, H, n_in=2, rc=R_CFG):
        self.n, self.H, self.n_in = n, H, n_in
        self.k, self.h, self.a_s, self.a_l = rc["st_k"], rc["st_h"], rc["st_as"], rc["st_al"]
        self.hist = torch.zeros(n, H, n_in)
        self.last_u = torch.zeros(n)
        self.g = torch.zeros(n)
        self.es = torch.zeros(n)
        self.el = torch.zeros(n)

    def push(self, u, valid):
        """u: (n, B) standardised log-losses of the block; valid: (n, B) bool numpy."""
        B = u.shape[1]
        rows = []
        lu = self.last_u
        for j in range(B):
            vj = torch.from_numpy(np.ascontiguousarray(valid[:, j]))
            uj = torch.where(vj, u[:, j], lu)
            feat = [uj, uj - lu]
            if self.n_in >= 4:
                g_new = torch.clamp(self.g + uj - self.k, min=0.0)
                g_new = torch.where(g_new > self.h, torch.zeros_like(g_new), g_new)
                self.g = torch.where(vj, g_new, self.g)
                self.es = torch.where(vj, self.es + self.a_s * (uj - self.es), self.es)
                self.el = torch.where(vj, self.el + self.a_l * (uj - self.el), self.el)
                feat += [self.g / self.h, self.es - self.el]
            rows.append(torch.stack(feat, -1))
            lu = uj
        self.last_u = lu
        self.hist = torch.cat([self.hist[:, B:], torch.stack(rows, 1)], 1)


def to_u(per, u_stats):
    return T1.loss_to_u(per, u_stats).clamp(-10, 10)


# ================================================================================================ policies
class PolicyX(nn.Module):
    """O4 policy (eq. 1): LSTM over the last H state vectors -> w = sigmoid(.) * W_max."""
    kind = "lstm"

    def __init__(self, n_in=2, hidden=32, w_max=200.0, w_init=100.0):
        super().__init__()
        self.n_in = n_in
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)
        self.w_max = w_max
        with torch.no_grad():
            self.fc.bias.fill_(math.log(w_init / (w_max - w_init)))

    def begin(self, n, H):
        return dict(ls=LaneState(n, H, self.n_in))

    def window(self, st):
        h, _ = self.lstm(st["ls"].hist)
        return torch.sigmoid(self.fc(h[:, -1])).squeeze(-1) * self.w_max

    def push(self, st, u, valid):
        st["ls"].push(u, valid)


class MetaCusum(nn.Module):
    """Differentiable CUSUM-gated window (T1-c), initialised at the tier1 heuristic (k=0.5, h=5, reset 10,
    growth 1 step/step, cap W_max).  Per step:  G~ = relu(G + u - k);  r = sigmoid((G~ - h)/T);
    G = G~ (1 - r);  s = (1 - r)(s + 1)  (soft time since reset);  w = W_max - softplus_beta(W_max - w_r - g s).
    The window of a block is the value after the previous block (as in the heuristic).  Gradients flow through
    the recursion of the last block only (truncated BPTT); the carried state is detached at block boundaries.
    Optional LSTM residual: w <- w * exp(rho * tanh(LSTM(state))) on the change-aware state."""
    kind = "mcusum"

    def __init__(self, w_max=200.0, k=0.5, h=5.0, w_r=10.0, g=1.0, temp=0.5, beta=0.1, residual=False,
                 n_in=4, hidden=16, rho=0.5):
        super().__init__()
        self.w_max, self.temp, self.beta = w_max, temp, beta
        self.k = nn.Parameter(torch.tensor(float(k)))
        self.log_h = nn.Parameter(torch.tensor(math.log(h)))
        self.log_wr = nn.Parameter(torch.tensor(math.log(w_r)))
        self.log_g = nn.Parameter(torch.tensor(math.log(g)))
        self.residual = residual
        self.n_in = n_in
        if residual:
            self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
            self.fc = nn.Linear(hidden, 1)
            self.rho = rho
            with torch.no_grad():
                self.fc.weight.zero_()
                self.fc.bias.zero_()

    def params_dict(self):
        with torch.no_grad():
            return dict(k=float(self.k), h=float(self.log_h.exp()), w_r=float(self.log_wr.exp()),
                        g=float(self.log_g.exp()))

    def begin(self, n, H):
        return dict(G=torch.zeros(n), s=torch.full((n,), 1e3), pend=None, ls=LaneState(n, H, self.n_in))

    def _run(self, G, s, u, valid):
        h = self.log_h.exp()
        for j in range(u.shape[1]):
            vj = torch.from_numpy(np.ascontiguousarray(valid[:, j]))
            Gt = F.relu(G + u[:, j] - self.k)
            r = torch.sigmoid((Gt - h) / self.temp)
            G = torch.where(vj, Gt * (1 - r), G)
            s = torch.where(vj, (1 - r) * (s + 1.0), s)
        return G, s

    def _w_of_s(self, s):
        wr, g = self.log_wr.exp(), self.log_g.exp()
        return (self.w_max - F.softplus(self.w_max - wr - g * s, beta=self.beta)).clamp(min=1.0)

    def window(self, st):
        G, s = st["G"], st["s"]
        if st["pend"] is not None:
            G, s = self._run(G, s, *st["pend"])
        w = self._w_of_s(s)
        if self.residual:
            hh, _ = self.lstm(st["ls"].hist)
            w = (w * torch.exp(self.rho * torch.tanh(self.fc(hh[:, -1]).squeeze(-1)))).clamp(1.0, self.w_max)
        return w

    def push(self, st, u, valid):
        if st["pend"] is not None:
            with torch.no_grad():
                st["G"], st["s"] = self._run(st["G"], st["s"], *st["pend"])
        st["pend"] = (u.detach(), valid.copy())
        st["ls"].push(u.detach(), valid)


# ================================================================================================ scoring helpers
class ZFn:
    """Differentiable version of tier1.ScoreCalibrator.score (fixed constants) for the T1-d outer loss."""

    def __init__(self, cal):
        self.scale = torch.from_numpy(np.asarray(cal.scale, np.float32))
        self.med, self.mad = float(cal.med), float(cal.mad)

    def __call__(self, err):
        return (torch.log((err / self.scale).mean(1) + 1e-6) - self.med) / self.mad


def lanes_for(lo, hi, P, warm):
    return T1._lane_plan(lo, hi, P, warm)


def run_policy(enc, stream, lanes, pol, cfg, u_stats, train=False, passes=1, opt_enc=None, opt_pol=None,
               fa=None, record=True, warm_blocks=0, log=None, tag=""):
    """Lane-parallel chronological pass with a policy from this module.
    train=True: O4 online meta-learning (inner SGD step on the current block with w_blk, outer loss on the
    next block with w_next from the updated state, hypergradient to the policy; encoder updated by Adam with
    the inner gradients if opt_enc is given; policy updated if opt_pol is given).  The first ``warm_blocks``
    blocks of every lane are only scored (no update) to fill the policy state.
    fa = None or dict(zfn, tau, mu, c1, c2): outer loss = l_out/c1 + mu * mean softplus(z - tau)/c2 (T1-d).
    train=False: scoring with frozen parameters; returns dict(w, loss, err) over the stream indices."""
    B, H = cfg["B"], cfg["H"]
    n_l = len(lanes)
    max_len = max(e - s0 for s0, s, e in lanes)
    n_it = int(math.ceil(max_len / B))
    out_w = np.full(stream.N, np.nan, np.float32) if record else None
    out_l = np.full(stream.N, np.nan, np.float32) if record else None
    out_e = np.full((stream.N, stream.d), np.nan, np.float32) if record else None
    params = dict(enc.named_parameters())
    starts = np.array([s0 for s0, s, e in lanes])
    ends = np.array([e for s0, s, e in lanes])
    fcall = lambda p: (lambda z: functional_call(enc, p, (z,)))
    stats = []
    for ps in range(passes):
        st = pol.begin(n_l, H)
        for it in range(n_it - (1 if train else 0)):
            idx = starts[:, None] + it * B + np.arange(B)[None, :]
            valid = idx < ends[:, None]
            if not valid.any():
                break
            idx_c = np.minimum(idx, ends[:, None] - 1)
            xh, xt = stream.batch(idx_c.ravel())
            meta_step = train and it >= warm_blocks and (opt_pol is not None or opt_enc is not None)
            if not meta_step:
                with torch.no_grad():
                    w_blk = pol.window(st)
                    err = T1.sample_errors(enc, xh, xt, w_blk.repeat_interleave(B), cfg)
                per = err.mean(1).view(n_l, B)
                pol.push(st, to_u(per, u_stats), valid)
                if record and not train:
                    for li, (s0, s, e) in enumerate(lanes):
                        sel = valid[li] & (idx[li] >= s)
                        ii = idx[li][sel]
                        out_w[ii] = w_blk[li].item()
                        out_l[ii] = per[li].numpy()[sel]
                        out_e[ii] = err.view(n_l, B, -1)[li].numpy()[sel]
                continue
            # ---- O4 meta step
            w_blk = pol.window(st)
            err = T1.sample_errors(fcall(params), xh, xt, w_blk.repeat_interleave(B), cfg)
            vmask = torch.from_numpy(valid.ravel())
            l_in = err[vmask].mean()
            g = torch.autograd.grad(l_in, list(params.values()), create_graph=opt_pol is not None)
            per = err.detach().mean(1).view(n_l, B)
            pol.push(st, to_u(per, u_stats), valid)
            if opt_pol is not None:
                p2 = {k: v - cfg["alpha_inner"] * gg for (k, v), gg in zip(params.items(), g)}
                w_next = pol.window(st)
                idx2 = idx + B
                valid2 = idx2 < ends[:, None]
                if valid2.any():
                    idx2c = np.minimum(idx2, ends[:, None] - 1)
                    xh2, xt2 = stream.batch(idx2c.ravel())
                    err2 = T1.sample_errors(fcall(p2), xh2, xt2, w_next.repeat_interleave(B), cfg)
                    v2 = torch.from_numpy(valid2.ravel())
                    l_out = err2[v2].mean()
                    loss = l_out
                    if fa is not None:
                        z2 = fa["zfn"](err2)
                        fa_t = F.softplus(z2 - fa["tau"])[v2].mean()
                        loss = l_out / fa["c1"] + fa["mu"] * fa_t / fa["c2"]
                    gp = torch.autograd.grad(loss, list(pol.parameters()), allow_unused=True)
                    opt_pol.zero_grad()
                    for p, gg in zip(pol.parameters(), gp):
                        p.grad = None if gg is None else gg
                    nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
                    opt_pol.step()
            if opt_enc is not None:
                opt_enc.zero_grad()
                for p, gg in zip(params.values(), g):
                    p.grad = gg.detach()
                nn.utils.clip_grad_norm_(enc.parameters(), 5.0)
                opt_enc.step()
            stats.append(float(w_blk.detach().mean()))
            if log and it % 100 == 0:
                log(f"  [{tag}] pass {ps} it {it}/{n_it} l_in={l_in.item():.4f} w={w_blk.detach().mean().item():.1f}"
                    f" (sd {w_blk.detach().std().item():.1f})")
    if record and not train:
        return dict(w=out_w, loss=out_l, err=out_e)
    return dict(w_trace=stats)


def score_policy(enc, stream, rng_range, pol, cfg, u_stats, P=16, warm=256):
    lo, hi = rng_range
    hi = min(hi, stream.N - 1)
    return run_policy(enc, stream, lanes_for(lo, hi, P, warm), pol, cfg, u_stats, train=False)


# ================================================================================================ augmentation
def augment_segment(seg, onset, end, rng, mu=None, sd=None, logcount_idx=(), iat_idx=(), kind=None):
    """Inject one generic benign-type shift into seg[onset:end] (standardised units, in place).
    kinds: 'level' (+-U(0.5,3) sd on a random channel subset), 'scale' (x0.5-2 around the pre-onset mean),
    'rate' (count-rate x0.5-2 on the log1p-count features, inter-arrival statistics / c), 'mixed' (level+rate).
    Returns a short description."""
    d = seg.shape[1]
    kinds = ["level", "scale"] + (["rate", "mixed"] if len(logcount_idx) else [])
    kind = kind or kinds[rng.integers(len(kinds))]

    def subset():
        m = rng.random(d) < 0.25
        if not m.any():
            m[rng.integers(d)] = True
        return np.flatnonzero(m)

    if kind in ("level", "mixed"):
        ch = subset()
        delta = rng.uniform(0.5, 3.0, len(ch)) * rng.choice([-1.0, 1.0], len(ch))
        seg[onset:end, ch] += delta.astype(np.float32)
    if kind == "scale":
        ch = subset()
        c = np.exp(rng.uniform(np.log(0.5), np.log(2.0), len(ch)))
        m = seg[max(0, onset - 64):onset, ch].mean(0)
        seg[onset:end, ch] = m + (seg[onset:end, ch] - m) * c
    if kind in ("rate", "mixed"):
        c = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        li = np.asarray(logcount_idx)
        sel = li[rng.random(len(li)) < 0.5]
        if len(sel) == 0:
            sel = li
        raw = seg[onset:end, sel] * sd[sel] + mu[sel]
        raw = np.log1p(c * np.expm1(np.maximum(raw, 0.0)))
        seg[onset:end, sel] = (raw - mu[sel]) / sd[sel]
        for j in iat_idx:
            raw = seg[onset:end, j] * sd[j] + mu[j]
            seg[onset:end, j] = (raw / c - mu[j]) / sd[j]
    np.clip(seg, -20, 20, out=seg)
    return kind


def make_episode(Xs, rng_range, cfg, rc, rng, aug_kw):
    """One episode: rc['ep_lanes'] segments cut at random positions of the training range, each with 1-2
    injected shifts in its meta part.  Returns (Stream over the concatenated segments, lanes)."""
    B, lh = cfg["B"], cfg["lh"]
    nb = rc["ep_warm"] + rc["ep_blocks"] + 1
    L = lh + nb * B + 1
    lo, hi = rng_range
    segs, lanes, off = [], [], 0
    for p in range(rc["ep_lanes"]):
        a = int(rng.integers(lo, hi - L))
        seg = Xs[a:a + L].copy()
        m0 = lh - 1 + rc["ep_warm"] * B                        # first meta step (segment coordinates)
        n_shift = 1 + int(rng.random() < 0.3)
        for _ in range(n_shift):
            on = int(rng.integers(m0 + B, m0 + (rc["ep_blocks"] - 4) * B))
            end = L if rng.random() < 0.5 else min(L, on + int(rng.integers(3 * B, 40 * B)))
            augment_segment(seg, on, end, rng, **aug_kw)
        segs.append(seg)
        lanes.append((off + lh - 1, off + lh - 1, off + L - 1))
        off += L
    return T1.Stream(np.concatenate(segs, 0), lh), lanes


def episodic_meta(enc, Xs, train_range, pol, opt_pol, cfg, u_stats, rc=R_CFG, seed=0, aug_kw=None, fa=None,
                  log=None, tag="ep"):
    """T1-a: meta-train the policy on rc['ep_n'] episodes with injected shifts (encoder frozen: inner step is
    differentiable but its update is not applied)."""
    rng = np.random.default_rng(10_000 + seed)
    aug_kw = aug_kw or {}
    trace = []
    for e in range(rc["ep_n"]):
        S, lanes = make_episode(Xs, train_range, cfg, rc, rng, aug_kw)
        r = run_policy(enc, S, lanes, pol, cfg, u_stats, train=True, opt_enc=None, opt_pol=opt_pol, fa=fa,
                       record=False, warm_blocks=rc["ep_warm"])
        trace.append(float(np.mean(r["w_trace"])) if r["w_trace"] else float("nan"))
        if log and (e % 10 == 0 or e == rc["ep_n"] - 1):
            extra = pol.params_dict() if hasattr(pol, "params_dict") else ""
            log(f"  [{tag}] episode {e}/{rc['ep_n']} mean w={trace[-1]:.1f} {extra}")
    return trace


# ================================================================================================ diagnostics
def error_bank(enc, stream, rng_range, cfg, w_grid, P=32):
    """Per-step, per-feature errors of a frozen encoder for each fixed window in w_grid."""
    out = {}
    for w in w_grid:
        r = T1.WindowRule("fixed", cfg, w_fixed=float(w))
        o = T1.run_online(enc, stream, rng_range, r, P=P, train=False)
        out[float(w)] = o["err"]
    return out


def hypergrad_probe(enc, stream, rng_range, cfg, w0, P=16):
    """dL_out/dlog w per lane-block for a constant window w0 (encoder frozen, no updates):
    'direct' = through the window of the outer block (soft normalisation of the next block),
    'inner'  = through the window of the inner block (via the differentiable SGD step theta').
    Returned per outer block: start index, direct and inner gradient (per lane loss, x w0), l_out."""
    B = cfg["B"]
    lo, hi = rng_range
    hi = min(hi, stream.N - 1)
    lanes = lanes_for(lo, hi, P, 0)
    n_l = len(lanes)
    starts = np.array([s0 for s0, s, e in lanes])
    ends = np.array([e for s0, s, e in lanes])
    n_it = int(math.ceil(max(e - s0 for s0, s, e in lanes) / B))
    params = dict(enc.named_parameters())
    fcall = lambda p: (lambda z: functional_call(enc, p, (z,)))
    rec = []
    for it in range(n_it - 1):
        idx = starts[:, None] + it * B + np.arange(B)[None, :]
        valid = idx < ends[:, None]
        idx2 = idx + B
        valid2 = idx2 < ends[:, None]
        if not valid2.any():
            break
        xh, xt = stream.batch(np.minimum(idx, ends[:, None] - 1).ravel())
        xh2, xt2 = stream.batch(np.minimum(idx2, ends[:, None] - 1).ravel())
        wb = torch.full((n_l,), float(w0), requires_grad=True)
        wn = torch.full((n_l,), float(w0), requires_grad=True)
        err = T1.sample_errors(fcall(params), xh, xt, wb.repeat_interleave(B), cfg)
        l_in = err[torch.from_numpy(valid.ravel())].mean()
        g = torch.autograd.grad(l_in, list(params.values()), create_graph=True)
        p2 = {k: v - cfg["alpha_inner"] * gg for (k, v), gg in zip(params.items(), g)}
        err2 = T1.sample_errors(fcall(p2), xh2, xt2, wn.repeat_interleave(B), cfg)
        v2 = torch.from_numpy(valid2.astype(np.float32))
        lane_l = (err2.mean(1).view(n_l, B) * v2).sum(1) / v2.sum(1).clamp(min=1)
        l_out = lane_l.mean()
        gi, gd = torch.autograd.grad(l_out, [wb, wn])
        for li in range(n_l):
            if valid2[li].any():
                rec.append((int(idx2[li, 0]), float(gd[li]) * n_l * w0, float(gi[li]) * n_l * w0,
                            float(lane_l[li])))
    a = np.array(rec, dtype=np.float64)
    return dict(start=a[:, 0].astype(np.int64), direct=a[:, 1], inner=a[:, 2], l_out=a[:, 3])


def fit_zfn(enc, stream, val_range, cfg, w=50.0):
    """Calibrator of the pretrained encoder at a fixed window (constants for the T1-d outer loss)."""
    r = T1.WindowRule("fixed", cfg, w_fixed=w)
    o = T1.run_online(enc, stream, val_range, r, P=16, train=False)
    cal = T1.ScoreCalibrator().fit(o["err"][val_range[0]:val_range[1]])
    return cal


def fa_constants(enc, stream, train_range, cfg, cal, w=50.0):
    """c1 = mean per-step loss, c2 = mean softplus(z - tau) on the training split at a fixed window."""
    r = T1.WindowRule("fixed", cfg, w_fixed=w)
    o = T1.run_online(enc, stream, train_range, r, P=16, train=False)
    e = o["err"][train_range[0]:train_range[1]]
    e = e[np.isfinite(e).all(1)]
    z = cal.score(e)
    tau = cal.thr[99]
    c1 = float(e.mean())
    c2 = float(np.mean(np.log1p(np.exp(np.clip(z - tau, -50, 50)))))
    return c1, c2, float(tau)


def clone_enc(enc):
    return copy.deepcopy(enc)


# ----------------------------------------------------------------------------------------------- T1-e
# Risk-coupled window: an external, causal threat level T(t) in [0, 1] per Tier-1 step (from Tier 2) holds the
# scoring window at a long value w_hi while the threat is "on", so that an ongoing attack is not absorbed into the
# soft-window normalisation.  The base rule keeps running in the shadow (its state evolves from its own window's
# losses), hence the coupled score stream is the base stream with the steps under threat replaced by the scores at
# w_hi of the same encoder.  T(t) must only use Tier-2 outputs strictly before step t (the caller's responsibility).
def threat_gate(threat, theta_on, theta_off=None):
    """Hysteresis gate: on when T >= theta_on, off again when T < theta_off (default theta_on / 2).
    NaN (no Tier-2 output) counts as 0.  Returns a boolean array per step."""
    theta_off = theta_on / 2.0 if theta_off is None else theta_off
    T = np.nan_to_num(np.asarray(threat, np.float64), nan=0.0)
    on = np.zeros(len(T), bool)
    s = False
    for t in range(len(T)):
        s = T[t] >= (theta_off if s else theta_on)
        on[t] = s
    return on


def threat_coupled(err_base, w_base, err_hi, w_hi, on):
    """Per-step errors and windows of the risk-coupled rule (see above)."""
    on = np.asarray(on, bool)
    err = np.where(on[:, None], err_hi, err_base)
    w = np.where(on, np.float32(w_hi), w_base)
    return err, w
