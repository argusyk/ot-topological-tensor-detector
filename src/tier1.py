"""Tier 1: O4 meta-learned adaptive windowing extended to multivariate ICS streams.

Components
  * stream_features(ds)        multivariate stream x_t (telemetry means + per-step traffic statistics)
  * soft_window(...)           Gaussian kernel K(t,tau,w) = exp(-(t-tau)^2 / (2 (kappa w)^2)), kappa = 0.5,
                               kernel-weighted ("soft") normalisation of the context and kernel-weighted
                               GRU inputs (O4 eqs. 2-3).
  * Encoder                    GRU(hidden 64) predicting x_{t+1} (in soft-normalised units).
  * Policy                     LSTM(32) on the last H = 50 values of [L_t, dL_t] -> w_t = sigmoid(.) * W_max.
  * run_online(...)            lane-parallel chronological pass (training or scoring) with window rules:
                               'meta' (online hypergradient through one differentiable inner SGD step),
                               'nometa' (policy trained on the current loss, O4 ablation), 'fixed',
                               'heuristic' (CUSUM-triggered reset + linear growth, ADWIN-style).
Implementation notes (see results/DEVIATIONS.md): the policy is evaluated once per block of B steps
(window piecewise constant within a block); the stream is processed in P parallel contiguous lanes.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call

from testbed import STEP, TELEMETRY, split_bounds

# ------------------------------------------------------------------------------------------------
TRAFFIC_FEATS = ["n_read_bits", "n_read_holding", "n_read_input", "n_write_single", "n_write_multi", "n_diag",
                 "n_dev_id", "n_fc_other", "n_resp", "n_exc", "n_uid", "n_addr_bucket", "n_wide_qty",
                 "iat_mean", "iat_std", "n_missing_resp"]
FEATURE_NAMES = [f"tel_{k}" for k in TELEMETRY] + TRAFFIC_FEATS
TRAFFIC_COUNT_IDX = list(range(len(TELEMETRY), len(TELEMETRY) + 13)) + [len(FEATURE_NAMES) - 1]


def stream_features(ds):
    """x_t per Tier-1 step (STEP seconds): telemetry means + traffic statistics (requests only for counts)."""
    from ics_tokens import fc_group
    n_step = ds["meta"]["n_step"]
    tel = np.stack([ds["tel"][k][: n_step * STEP].reshape(n_step, STEP).mean(1) for k in TELEMETRY], 1)
    tx = ds["tx"]
    stp = np.minimum((tx["t"] // STEP).astype(np.int64), n_step - 1)
    req = tx["dir"] == 0
    g = fc_group(tx["fc"])
    cnt = np.zeros((n_step, 8))
    for k in range(8):
        cnt[:, k] = np.bincount(stp[req & (g == k)], minlength=n_step)
    n_req = cnt.sum(1)
    n_resp = np.bincount(stp[~req], minlength=n_step)
    n_exc = np.bincount(stp[tx["exc"] != 0], minlength=n_step)
    # unique uids / address buckets among requests per step
    from ics_tokens import _ADDR_EDGES
    ab = np.searchsorted(_ADDR_EDGES, tx["addr"][req], side="right")
    su = stp[req]
    uid = np.clip(tx["uid"][req].astype(np.int64), 0, 255)
    n_uid = np.bincount(np.unique(su * 256 + uid) // 256, minlength=n_step)
    n_ab = np.bincount(np.unique(su * 16 + ab) // 16, minlength=n_step)
    n_wide = np.bincount(su[tx["qty"][req] > 50], minlength=n_step)
    tr = tx["t"][req]
    iat = np.diff(tr, prepend=tr[0])
    s1 = np.bincount(su, iat, minlength=n_step)
    s2 = np.bincount(su, iat ** 2, minlength=n_step)
    nn_ = np.maximum(n_req, 1)
    iat_m = s1 / nn_
    iat_s = np.sqrt(np.maximum(s2 / nn_ - iat_m ** 2, 0))
    missing = np.maximum(n_req - n_resp, 0)
    traf = np.column_stack([np.log1p(cnt), np.log1p(n_resp), np.log1p(n_exc), n_uid, n_ab, np.log1p(n_wide),
                            iat_m, iat_s, np.log1p(missing)])
    return np.concatenate([tel, traf], 1).astype(np.float32)


class Standardizer:
    def __init__(self, clip=20.0):
        self.clip = clip

    def fit(self, X, count_idx=()):
        self.mu = X.mean(0)
        sd = X.std(0)
        floor = np.full(X.shape[1], 1e-6)
        floor[list(count_idx)] = 0.1
        floor = np.maximum(floor, 1e-3 * np.abs(self.mu))
        self.sd = np.maximum(sd, floor)
        return self

    def transform(self, X):
        return np.clip((X - self.mu) / self.sd, -self.clip, self.clip).astype(np.float32)


# ------------------------------------------------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, d, hidden=64):
        super().__init__()
        self.gru = nn.GRU(d + 1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, d)

    def forward(self, z):
        h, _ = self.gru(z)
        return self.head(h[:, -1])


class Policy(nn.Module):
    def __init__(self, hidden=32, w_max=200.0, w_init=100.0):
        super().__init__()
        self.lstm = nn.LSTM(2, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)
        self.w_max = w_max
        with torch.no_grad():
            self.fc.bias.fill_(math.log(w_init / (w_max - w_init)))

    def forward(self, hist):                      # hist: P x H x 2
        h, _ = self.lstm(hist)
        return torch.sigmoid(self.fc(h[:, -1])).squeeze(-1) * self.w_max


def soft_window(xh, w, kappa=0.5, lc=64, n0=5.0, clip=20.0):
    """xh: (n, Lh, d) history ending at t (oldest first); w: (n,) window sizes in steps.
    Returns GRU input (n, lc, d+1), mean (n, d), sd (n, d)."""
    n, lh, d = xh.shape
    lag = torch.arange(lh - 1, -1, -1, dtype=xh.dtype)
    sig = (kappa * w.clamp(min=1.0)).unsqueeze(1)
    k = torch.exp(-(lag.unsqueeze(0) ** 2) / (2 * sig ** 2))          # n x Lh
    m = k.sum(1, keepdim=True)
    mu = (k.unsqueeze(-1) * xh).sum(1) / m
    var = (k.unsqueeze(-1) * (xh - mu.unsqueeze(1)) ** 2).sum(1) / m
    sd = torch.sqrt((m * var + n0) / (m + n0))
    kc = k[:, -lc:].unsqueeze(-1)
    z = ((xh[:, -lc:] - mu.unsqueeze(1)) / sd.unsqueeze(1)).clamp(-clip, clip) * kc
    return torch.cat([z, kc], -1), mu, sd


def sample_errors(enc_fn, xh, xt, w, cfg):
    """Per-sample, per-feature squared prediction errors.  The encoder works in soft-normalised units;
    its prediction is mapped back (pred*sd + mu) so that the error is measured in the global
    (train-standardised) scale, independent of the window (otherwise the loss scale itself would
    depend on w and bias the window policy)."""
    inp, mu, sd = soft_window(xh, w, cfg["kappa"], cfg["lc"], cfg["n0"])
    pred = enc_fn(inp) * sd + mu
    return (pred - xt) ** 2


DEFAULT_CFG = dict(kappa=0.5, lc=64, lh=300, n0=5.0, clip=20.0, w_max=200.0, H=50, B=8, hidden=64,
                   pol_hidden=32, alpha_inner=0.01, lr_enc=1e-3, lr_pol=1e-3, w_min_impl=1.0,
                   heur_reset=10.0, heur_k=0.5, heur_h=5.0)


class Stream:
    """Holds the standardised stream and gives batched (history, target) access."""

    def __init__(self, Xs, lh):
        self.X = Xs.astype(np.float32)
        self.N, self.d = Xs.shape
        pad = np.repeat(self.X[:1], lh - 1, 0)
        self.Xp = np.concatenate([pad, self.X], 0)
        self.sw = np.lib.stride_tricks.sliding_window_view(self.Xp, lh, axis=0)   # (N, d, lh)

    def batch(self, idx):
        idx = np.asarray(idx)
        xh = torch.from_numpy(np.ascontiguousarray(self.sw[idx].transpose(0, 2, 1)))
        xt = torch.from_numpy(self.X[np.minimum(idx + 1, self.N - 1)])
        return xh, xt


# ------------------------------------------------------------------------------------------------
def pretrain(enc, stream, idx_range, cfg, n_updates=1200, batch=128, seed=0, log=None):
    """Window-conditioned pretraining with random windows w ~ logU(2, W_max)."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(enc.parameters(), lr=cfg["lr_enc"])
    lo, hi = idx_range
    for it in range(n_updates):
        idx = rng.integers(lo, hi - 1, batch)
        xh, xt = stream.batch(idx)
        w = torch.from_numpy(np.exp(rng.uniform(np.log(2), np.log(cfg["w_max"]), batch)).astype(np.float32))
        loss = sample_errors(enc, xh, xt, w, cfg).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(enc.parameters(), 5.0)
        opt.step()
        if log and (it % 300 == 0 or it == n_updates - 1):
            log(f"  pretrain {it}/{n_updates} loss={loss.item():.4f}")
    return enc


class WindowRule:
    """mode in {'meta','nometa','fixed','heuristic'}; optional defences: rate limit r, floor w_min."""

    def __init__(self, mode, cfg, policy=None, w_fixed=100.0, rate=None, floor=None):
        self.mode, self.cfg, self.policy, self.w_fixed = mode, cfg, policy, w_fixed
        self.rate, self.floor = rate, floor


def _lane_plan(lo, hi, P, warm):
    L = int(math.ceil((hi - lo) / P))
    lanes = []
    for p in range(P):
        s = lo + p * L
        e = min(hi, s + L)
        if s >= hi:
            break
        s0 = max(0, s - warm) if p > 0 else s
        lanes.append((s0, s, e))
    return lanes


def run_online(enc, stream, rng_range, rule: WindowRule, P=8, train=False, passes=1, opt_enc=None, opt_pol=None,
               warm=256, u_stats=(0.0, 1.0), log=None, record=True):
    """Chronological lane-parallel pass.  Returns dict(w, loss, err) for indices in rng_range (scoring),
    or None (training).  Training modifies enc (and rule.policy) in place."""
    cfg = rule.cfg
    B, H = cfg["B"], cfg["H"]
    lo, hi = rng_range
    hi = min(hi, stream.N - 1)
    lanes = _lane_plan(lo, hi, P, 0 if train else warm)
    n_l = len(lanes)
    max_len = max(e - s0 for s0, s, e in lanes)
    n_it = int(math.ceil(max_len / B))
    out_w = np.full(stream.N, np.nan, np.float32) if record else None
    out_l = np.full(stream.N, np.nan, np.float32) if record else None
    out_e = np.full((stream.N, stream.d), np.nan, np.float32) if record else None
    params = dict(enc.named_parameters())
    for ps in range(passes):
        hist = torch.zeros(n_l, H, 2)
        last_u = torch.zeros(n_l)
        w_prev = torch.full((n_l,), rule.w_fixed if rule.mode == "fixed" else cfg["w_max"] / 2)
        cus_g = np.zeros(n_l)
        cus_w = np.full(n_l, cfg["w_max"])
        it_range = range(n_it - 1) if (train and rule.mode == "meta") else range(n_it)
        for it in it_range:
            # indices of the current block per lane (clipped to lane end; invalid -> masked)
            base = np.array([s0 for s0, s, e in lanes]) + it * B
            idx = base[:, None] + np.arange(B)[None, :]
            ends = np.array([e for s0, s, e in lanes])
            valid = idx < ends[:, None]
            idx_c = np.minimum(idx, ends[:, None] - 1)
            # --- window for this block
            if rule.mode in ("meta", "nometa"):
                if train:
                    w_blk = rule.policy(hist)
                else:
                    with torch.no_grad():
                        w_blk = rule.policy(hist)
            elif rule.mode == "fixed":
                w_blk = torch.full((n_l,), float(rule.w_fixed))
            else:  # heuristic
                w_blk = torch.from_numpy(cus_w.astype(np.float32))
            if not train:
                w_blk = w_blk.detach()
                if rule.rate is not None:
                    w_blk = torch.minimum(torch.maximum(w_blk, (1 - rule.rate) * w_prev), (1 + rule.rate) * w_prev)
                if rule.floor is not None:
                    w_blk = w_blk.clamp(min=rule.floor)
            w_prev = w_blk.detach().clone()
            xh, xt = stream.batch(idx_c.ravel())
            w_s = w_blk.repeat_interleave(B)
            if train:
                if rule.mode == "meta":
                    err = sample_errors(lambda z: functional_call(enc, params, (z,)), xh, xt, w_s, cfg)
                    l_in = err[torch.from_numpy(valid.ravel())].mean()
                    g = torch.autograd.grad(l_in, list(params.values()), create_graph=True)
                    p2 = {k: v - cfg["alpha_inner"] * gg for (k, v), gg in zip(params.items(), g)}
                    per = err.detach().mean(1).view(n_l, B)
                    hist, last_u = _update_hist(hist, last_u, per, valid, u_stats)
                    w_next = rule.policy(hist)
                    idx2 = np.minimum(idx + B, ends[:, None] - 1)
                    xh2, xt2 = stream.batch(idx2.ravel())
                    err2 = sample_errors(lambda z: functional_call(enc, p2, (z,)), xh2, xt2,
                                         w_next.repeat_interleave(B), cfg)
                    l_out = err2.mean()
                    gp = torch.autograd.grad(l_out, list(rule.policy.parameters()))
                    opt_pol.zero_grad()
                    for p, gg in zip(rule.policy.parameters(), gp):
                        p.grad = gg
                    nn.utils.clip_grad_norm_(rule.policy.parameters(), 1.0)
                    opt_pol.step()
                    opt_enc.zero_grad()
                    for p, gg in zip(params.values(), g):
                        p.grad = gg.detach()
                    nn.utils.clip_grad_norm_(enc.parameters(), 5.0)
                    opt_enc.step()
                else:
                    err = sample_errors(enc, xh, xt, w_s, cfg)
                    l_in = err[torch.from_numpy(valid.ravel())].mean()
                    opt_enc.zero_grad()
                    if opt_pol is not None:
                        opt_pol.zero_grad()
                    l_in.backward()
                    nn.utils.clip_grad_norm_(enc.parameters(), 5.0)
                    opt_enc.step()
                    if opt_pol is not None:
                        nn.utils.clip_grad_norm_(rule.policy.parameters(), 1.0)
                        opt_pol.step()
                    per = err.detach().mean(1).view(n_l, B)
                    hist, last_u = _update_hist(hist, last_u, per, valid, u_stats)
                if log and it % 100 == 0:
                    log(f"  [{rule.mode}] pass {ps} it {it}/{n_it} loss={l_in.item():.4f} "
                        f"w={w_blk.detach().mean().item():.1f}")
            else:
                with torch.no_grad():
                    err = sample_errors(enc, xh, xt, w_s, cfg)
                per = err.mean(1).view(n_l, B)
                hist, last_u = _update_hist(hist, last_u, per, valid, u_stats)
                if record:
                    for li, (s0, s, e) in enumerate(lanes):
                        sel = valid[li] & (idx[li] >= s)
                        ii = idx[li][sel]
                        out_w[ii] = w_blk[li].item()
                        out_l[ii] = per[li].numpy()[sel]
                        out_e[ii] = err.view(n_l, B, -1)[li].numpy()[sel]
            if rule.mode == "heuristic":
                u = loss_to_u(per, u_stats).numpy()
                for li in range(n_l):
                    for j in range(B):
                        if not valid[li, j]:
                            continue
                        cus_g[li] = max(0.0, cus_g[li] + u[li, j] - cfg["heur_k"])
                        if cus_g[li] > cfg["heur_h"]:
                            cus_w[li] = cfg["heur_reset"]
                            cus_g[li] = 0.0
                        else:
                            cus_w[li] = min(cus_w[li] + 1.0, cfg["w_max"])
    if record and not train:
        return dict(w=out_w, loss=out_l, err=out_e)
    return None


def loss_to_u(per, u_stats):
    """Policy input: standardised log-loss u = (log(L + 1e-4) - mu) / sd (stats from pretraining)."""
    return (torch.log(per.detach() + 1e-4) - u_stats[0]) / u_stats[1]


def _update_hist(hist, last_u, per, valid, u_stats):
    """Append the block's per-step losses (as standardised log-loss u and du) to the lane histories."""
    u = loss_to_u(per, u_stats).clamp(-10, 10)
    B = u.shape[1]
    new = []
    lu = last_u.clone()
    rows = []
    for j in range(B):
        vj = torch.from_numpy(valid[:, j])
        uj = torch.where(vj, u[:, j], lu)
        rows.append(torch.stack([uj, uj - lu], -1))
        lu = uj
    blk = torch.stack(rows, 1)                     # P x B x 2
    hist = torch.cat([hist[:, B:], blk], 1)
    return hist, lu


# ------------------------------------------------------------------------------------------------
class ScoreCalibrator:
    """Robustly normalised prediction error: per-feature scaling + log + median/MAD on validation."""

    def fit(self, err_val):
        m = np.nanmean(err_val, 0)
        self.scale = np.maximum(m, max(1e-2 * np.nanmean(m), 1e-4))
        raw = self._raw(err_val)
        self.med = np.nanmedian(raw)
        self.mad = 1.4826 * np.nanmedian(np.abs(raw - self.med)) + 1e-9
        z = (raw - self.med) / self.mad
        self.thr = {q: float(np.nanpercentile(z, q)) for q in (90, 95, 99, 99.5)}
        return self

    def _raw(self, err):
        with np.errstate(all="ignore"):
            return np.log(np.nanmean(err / self.scale, 1) + 1e-6)

    def score(self, err):
        return (self._raw(err) - self.med) / self.mad


def train_variant(mode, enc0, stream, train_range, cfg, seed, w_fixed=100.0, passes=2, P=8, log=None,
                  u_stats=(0.0, 1.0)):
    """Fine-tune a copy of the pretrained encoder (+ policy) chronologically with the given window rule."""
    import copy
    torch.manual_seed(seed)
    enc = copy.deepcopy(enc0)
    pol = Policy(cfg["pol_hidden"], cfg["w_max"]) if mode in ("meta", "nometa") else None
    rule = WindowRule(mode, cfg, pol, w_fixed=w_fixed)
    opt_enc = torch.optim.Adam(enc.parameters(), lr=cfg["lr_enc"])
    opt_pol = torch.optim.Adam(pol.parameters(), lr=cfg["lr_pol"]) if pol is not None else None
    run_online(enc, stream, train_range, rule, P=P, train=True, passes=passes, opt_enc=opt_enc, opt_pol=opt_pol,
               u_stats=u_stats, log=log, record=False)
    rule.u_stats = u_stats
    return enc, rule


def score_variant(enc, rule, stream, rng_range, P=16, rate=None, floor=None, w_fixed=None):
    import copy
    r = copy.copy(rule)
    r.rate, r.floor = rate, floor
    if w_fixed is not None:
        r.mode, r.w_fixed = "fixed", w_fixed
    return run_online(enc, stream, rng_range, r, P=P, train=False, u_stats=getattr(rule, "u_stats", (0.0, 1.0)))


def loss_stats(enc, stream, rng_range, cfg, w=50.0):
    """Mean/sd of log-loss of the pretrained encoder at a fixed window (standardises the policy input)."""
    r = WindowRule("fixed", cfg, w_fixed=w)
    out = run_online(enc, stream, rng_range, r, P=16, train=False)
    lg = np.log(out["loss"][rng_range[0]:rng_range[1]] + 1e-4)
    lg = lg[np.isfinite(lg)]
    return float(lg.mean()), float(lg.std() + 1e-6)


# ------------------------------------------------------------------------------------------------
class LSTMAE(nn.Module):
    """Baseline: LSTM autoencoder over a fixed window of W steps (reconstruction error of the window)."""

    def __init__(self, d, hidden=32):
        super().__init__()
        self.enc = nn.LSTM(d, hidden, batch_first=True)
        self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, d)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        z = h[-1].unsqueeze(1).repeat(1, x.shape[1], 1)
        y, _ = self.dec(z)
        return self.out(y)


def train_lstm_ae(Xs, train_range, W=30, n_updates=800, batch=128, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = LSTMAE(Xs.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    sw = np.lib.stride_tricks.sliding_window_view(Xs, W, axis=0)    # (N-W+1, d, W)
    lo, hi = train_range
    for it in range(n_updates):
        idx = rng.integers(lo, hi - W, batch)
        x = torch.from_numpy(np.ascontiguousarray(sw[idx].transpose(0, 2, 1)))
        loss = ((m(x) - x) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m


def score_lstm_ae(m, Xs, W=30, batch=2048):
    """Per-step error (mean over the window ending at t); first W-1 steps padded."""
    sw = np.lib.stride_tricks.sliding_window_view(Xs, W, axis=0)
    out = np.full((Xs.shape[0], Xs.shape[1]), np.nan, np.float32)
    with torch.no_grad():
        for a in range(0, sw.shape[0], batch):
            x = torch.from_numpy(np.ascontiguousarray(sw[a:a + batch].transpose(0, 2, 1)))
            e = ((m(x) - x) ** 2)[:, -5:].mean(1).numpy()    # error of the last 5 steps of the window
            out[a + W - 1: a + W - 1 + len(e)] = e
    out[: W - 1] = out[W - 1]
    return out
