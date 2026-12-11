"""Tier 2: O5 topological-tensor engine adapted to Modbus/TCP token semantics, coupled to the Tier-1 window.

For a flagged time t with Tier-1 window w_t (in Tier-1 steps):
  edge weights   c_ij = sum_tx K(t, tau_tx, w_t) * (syn_ij(tx) + temp_ij(tx))   (kernel-weighted counts)
                 a_ij = S * c_ij / sqrt(m_i m_j),  m_i = sum_tx K(t,tau_tx,w_t) [token i in tx]
                 (cosine-type association, S = 3; raw counts let ubiquitous "hub" tokens such as
                 src:hmi / exc:none / dir:* cone off every cycle so that H1 is empty - see DEVIATIONS.md)
  soft threshold a~_ij = max(0, a_ij - eps_edge)                       (1-Lipschitz; removes weak edges)
  distance       d_ij = 1 / (1 + a~_ij),  absent edges -> d = 1          (|dd/da| <= 1, dense matrix)
  persistence    ripser on the dense distance matrix of the tokens present in the window, maxdim = 1
  landscapes     k_land = 5 layers x 50 grid points on [0, 1] for H0 and H1 (implemented directly)
  tensor         X in R^{n_sub x V x F}: per sub-window frequency of token v in transactions of
                 function-code group f ("transaction field" mode, see DEVIATIONS.md)
  CP             non-negative CP of a large NORMAL calibration tensor; rank R* by O5's topologically
                 regularised criterion, CORCONDIA or fixed; per-window least-squares loadings + residual.
"""
from __future__ import annotations

import itertools
import math
import numpy as np
import ripser
import tensorly as tl
from tensorly.decomposition import non_negative_parafac_hals
from tensorly.tenalg import khatri_rao, multi_mode_dot

import ics_tokens as IT
from testbed import STEP

V, F = IT.V, IT.F
GRID = np.linspace(0.0, 1.0, 50)
K_LAND = 5
_PAIRS = list(itertools.combinations(range(len(IT.FIELDS)), 2))
_TEMP_COLS = [IT.FIELDS.index(f) for f in IT.TEMPORAL_FIELDS]


def landscape(dgm, k=K_LAND, grid=GRID):
    """Persistence landscape lambda_1..k sampled on grid (O5 eqs. 1-2): kth largest tent max(0, min(t-b, d-t))."""
    out = np.zeros((k, len(grid)))
    if dgm is None or len(dgm) == 0:
        return out
    b = dgm[:, 0][:, None]
    d = dgm[:, 1][:, None]
    tents = np.maximum(0.0, np.minimum(grid[None, :] - b, d - grid[None, :]))
    m = min(k, tents.shape[0])
    srt = -np.sort(-tents, axis=0)
    out[:m] = srt[:m]
    return out


class Tier2:
    def __init__(self, tok, t, fcg, kappa=0.5, n_sub=8, eps_edge=0.05, scale=3.0, src_token=True, temporal=True):
        self.tok = tok                  # (n_tx, 8) int16 token ids
        self.t = t                      # (n_tx,) seconds, sorted
        self.fcg = fcg                  # (n_tx,) fc group (tensor mode 3)
        self.kappa, self.n_sub, self.eps_edge, self.scale = kappa, n_sub, eps_edge, scale
        self.src_token, self.temporal = src_token, temporal
        self.pers_thr = (0.0, 0.0)      # noise thresholds (H0, H1) - 5th percentile on train
        self.cp = None

    # -------------------------------------------------------------------------------------------
    def window_slice(self, t_end, w_steps):
        sig = self.kappa * max(float(w_steps), 1.0) * STEP
        a = np.searchsorted(self.t, t_end - 3 * sig, side="left")
        b = np.searchsorted(self.t, t_end, side="right")
        return a, b, sig

    def graph(self, t_end, w_steps, extra=None):
        """Weighted token adjacency (V x V, symmetric), kernel mass, token presence, sub-window tensor.
        `extra` = optional (tok_extra, t_extra, fcg_extra) records injected into the window (A2)."""
        a, b, sig = self.window_slice(t_end, w_steps)
        tok = self.tok[a:b].astype(np.int64)
        tt = self.t[a:b]
        fg = self.fcg[a:b].astype(np.int64)
        if extra is not None:
            et, ett, efg = extra
            m = (ett > t_end - 3 * sig) & (ett <= t_end)
            if m.any():
                tok = np.concatenate([tok, et[m].astype(np.int64)])
                tt = np.concatenate([tt, ett[m]])
                fg = np.concatenate([fg, efg[m].astype(np.int64)])
                o = np.argsort(tt, kind="stable")
                tok, tt, fg = tok[o], tt[o], fg[o]
        n = len(tt)
        if not self.src_token:
            tok = tok[:, :-1]
        if n == 0:
            return dict(A=np.zeros((V, V)), M=0.0, counts=np.zeros(V, int), X=np.zeros((self.n_sub, V, F)), n=0,
                        rate=0.0)
        K = np.exp(-((t_end - tt) ** 2) / (2 * sig ** 2))
        M = K.sum()
        nf = tok.shape[1]
        pairs = [(i, j) for (i, j) in _PAIRS if i < nf and j < nf]
        ids = np.concatenate([tok[:, i] * V + tok[:, j] for i, j in pairs])
        wts = np.tile(K, len(pairs))
        A = np.bincount(ids, wts, minlength=V * V)
        if self.temporal and n > 1:
            for c in _TEMP_COLS:
                u, v = tok[:-1, c], tok[1:, c]
                m = u != v
                A += np.bincount(u[m] * V + v[m], K[1:][m], minlength=V * V)
        A = A.reshape(V, V)
        A = A + A.T
        np.fill_diagonal(A, 0.0)
        mass = np.bincount(tok.ravel(), np.repeat(K, tok.shape[1]), minlength=V)
        A = self.scale * A / (np.sqrt(np.outer(mass, mass)) + 1e-12)
        counts = np.bincount(tok.ravel(), minlength=V)
        # sub-window tensor (frequencies per sub-window)
        t0 = t_end - 3 * sig
        sub = np.clip(((tt - t0) / (3 * sig / self.n_sub)).astype(np.int64), 0, self.n_sub - 1)
        X = np.zeros((self.n_sub, V, F))
        idx = (sub[:, None] * V + tok) * F + fg[:, None]
        X = np.bincount(idx.ravel(), minlength=self.n_sub * V * F).reshape(self.n_sub, V, F).astype(float)
        ns = np.bincount(sub, minlength=self.n_sub).astype(float)
        X /= np.maximum(ns, 1.0)[:, None, None]
        return dict(A=A, M=M, counts=counts, X=X, n=n, rate=n / (3 * sig))

    def distance(self, A, eps_edge=None):
        e = self.eps_edge if eps_edge is None else eps_edge
        return 1.0 / (1.0 + np.maximum(0.0, A - e))

    def persistence(self, A, present):
        """H0/H1 diagrams of the Rips (flag) filtration on the dense distance matrix of present tokens."""
        idx = np.flatnonzero(present)
        if len(idx) < 2:
            return np.zeros((0, 2)), np.zeros((0, 2))
        D = self.distance(A[np.ix_(idx, idx)])
        np.fill_diagonal(D, 0.0)
        r = ripser.ripser(D, maxdim=1, distance_matrix=True)
        h0 = r["dgms"][0]
        h0 = h0[np.isfinite(h0[:, 1])]
        h1 = r["dgms"][1]
        h1 = h1[np.isfinite(h1[:, 1])]
        return h0, h1

    # -------------------------------------------------------------------------------------------
    def features(self, t_end, w_steps, extra=None, want_tensor=True):
        g = self.graph(t_end, w_steps, extra)
        if g is None:
            return None
        present = g["counts"] > 0
        h0, h1 = self.persistence(g["A"], present)
        p0 = h0[:, 1] - h0[:, 0] if len(h0) else np.zeros(0)
        p1 = h1[:, 1] - h1[:, 0] if len(h1) else np.zeros(0)
        h0f = h0[p0 >= self.pers_thr[0]] if len(h0) else h0
        h1f = h1[p1 >= self.pers_thr[1]] if len(h1) else h1
        L0 = landscape(h0f)
        L1 = landscape(h1f)
        L1raw = landscape(h1)               # unfiltered: used by the certified classifier
        topo_stats = np.array([len(h1f), p1.sum() if len(p1) else 0.0, p1.max() if len(p1) else 0.0,
                               len(h0f), p0.sum() if len(p0) else 0.0])
        out = dict(L0=L0.ravel(), L1=L1.ravel(), L1raw=L1raw.ravel(), topo_stats=topo_stats,
                   rate=np.log(g["rate"] + 1e-3), p0=p0, p1=p1, n=g["n"], A=g["A"] if extra is not None else None)
        if want_tensor:
            out["X"] = g["X"]
            if self.cp is not None:
                out["cp"] = self.cp_features(g["X"])
        return out

    # -------------------------------------------------------------------------------------------
    def set_cp(self, factors):
        """factors = (A, B, C) of the calibrated CP model; precompute the LS projector for loadings."""
        _, B, C = factors
        KR = khatri_rao([B, C])                          # (V*F, R): unfold(X,0) ~ A @ KR.T
        self.cp = dict(B=B, C=C, KR=KR, P=np.linalg.pinv(KR.T), R=B.shape[1])

    def cp_features(self, X):
        X1 = X.reshape(X.shape[0], -1)                   # == tl.unfold(X, 0) (C-order)
        L = X1 @ self.cp["P"]                            # (n_sub, R) least-squares loadings
        res = np.linalg.norm(X1 - L @ self.cp["KR"].T) / (np.linalg.norm(X1) + 1e-9)
        return np.concatenate([L.mean(0), L[-1], L.std(0), [res]])


# ------------------------------------------------------------------------------------------------
def corcondia(X, factors, weights=None):
    """Core consistency diagnostic (Bro & Kiers 2003), in percent."""
    A, B, C = [f.copy() for f in factors]
    if weights is not None:
        A = A * weights[None, :]
    R = A.shape[1]
    G = multi_mode_dot(X, [np.linalg.pinv(A), np.linalg.pinv(B), np.linalg.pinv(C)], modes=[0, 1, 2])
    T = np.zeros((R, R, R))
    for r in range(R):
        T[r, r, r] = 1.0
    return 100.0 * (1.0 - ((G - T) ** 2).sum() / R)


def fit_cp(X, R, seed=0, n_iter=150):
    cp = non_negative_parafac_hals(tl.tensor(X), rank=R, n_iter_max=n_iter, init="svd", random_state=seed,
                                   tol=1e-7)
    w, fac = cp
    Xh = tl.cp_to_tensor(cp)
    relerr = float(((X - Xh) ** 2).sum() / (X ** 2).sum())
    return w, fac, relerr


def select_rank(X, pers_profile, r_max=12, lam=0.1, c=1.0, seed=0, cc_thr=80.0, n_iter=150):
    """O5 topologically regularised rank R* = argmin relerr(R) + lam * sum_{r<=R} (s~_r - c*pi~_r)^2
    (s~: singular values of the mode-1 unfolding / s_1; pi~: H1 persistence profile / pi_1), plus
    CORCONDIA rank (largest R with core consistency >= cc_thr)."""
    X1 = X.reshape(X.shape[0], -1)
    sv = np.linalg.svd(X1, compute_uv=False)[:r_max]
    s_t = sv / sv[0]
    pi = np.zeros(r_max)
    pp = np.asarray(pers_profile, float)[:r_max]
    pi[: len(pp)] = pp
    pi_t = pi / pi[0] if pi[0] > 0 else pi
    rel, cc, fits = [], [], {}
    for R in range(1, r_max + 1):
        w, fac, e = fit_cp(X, R, seed, n_iter)
        rel.append(e)
        cc.append(corcondia(X, fac, w))
        fits[R] = (w, fac)
    pen = np.cumsum((s_t - c * pi_t) ** 2)
    J = np.asarray(rel) + lam * pen
    r_star = int(np.argmin(J)) + 1
    ok = [R for R in range(1, r_max + 1) if cc[R - 1] >= cc_thr]
    r_cc = max(ok) if ok else 1
    return dict(r_star=r_star, r_cc=r_cc, relerr=rel, corcondia=cc, J=J.tolist(), penalty=pen.tolist(),
                s_tilde=s_t.tolist(), pi_tilde=pi_t.tolist()), fits


def absorb(w, fac):
    A, B, C = fac
    return (A * w[None, :], B, C)


# ------------------------------------------------------------------------------------------------
def bag_of_tokens(tok, t, t_end, horizon_s=600.0):
    a = np.searchsorted(t, t_end - horizon_s, side="left")
    b = np.searchsorted(t, t_end, side="right")
    return np.log1p(np.bincount(tok[a:b].astype(np.int64).ravel(), minlength=V))


# ------------------------------------------------------------------------------------------------
class PollingConformance:
    """T2-B (rounds): generic polling-conformance features of Modbus/TCP request traffic.

    SCADA masters poll each (unit, function code, start address, quantity) "key" periodically.  For every
    request the gap g to the previous request with the same key is compared with a CAUSAL template of that
    key: the median m and the robust dispersion (MAD/m) of its previous `hist` gaps.  A key is "periodic" when
    MAD/m < `per_disp`; a request on a periodic key is "off-grid" when g < `off_frac`·m (an extra read inserted
    between two polls).  The template adapts on its own when the polling period changes (e.g. an HMI update),
    because it is re-estimated from the last `hist` gaps.  Requests on non-periodic or new keys are counted
    separately.  Features of a window [t_end - L, t_end] (L = the Tier-2 window support):
      0 log(1 + off-grid requests / min)          1 off-grid / periodic requests
      2 log(1 + non-periodic requests / min)      3 mean |g/m - 1| (v2: mean robust z) of periodic requests
      4 log(1 + max over units of off-grid / min) 5 log(1 + periodic requests / min)
    Responses (dir = 1) are ignored; the source role is NOT used (spoofed sources are common)."""
    N_FEAT = 6

    def __init__(self, tx, hist=31, per_disp=0.25, off_frac=0.75, robust=False, z_off=5.0, z_cap=10.0):
        """robust=True (rounds R2, "v2"): conformance is measured relative to each key's OWN template jitter
        sigma = 1.4826 * MAD of its previous gaps: off-grid iff g < m - max((1 - off_frac) m, z_off sigma), and the
        irregularity feature is the mean robust z = min(|g - m| / max(sigma, 0.02 m), z_cap) instead of |g/m - 1|.
        Motivation: a benign change of polling jitter (e.g. an HMI software update) must not look like extra
        reads; with the training-regime jitter both definitions coincide (5 sigma < 0.25 m)."""
        req = np.flatnonzero(tx["dir"] == 0)
        t = tx["t"][req]
        key = (((tx["uid"][req].astype(np.int64) * 256 + tx["fc"][req]) * 64 + (tx["sub"][req] + 1)) * 100000
               + tx["addr"][req].astype(np.int64)) * 1000 + tx["qty"][req]
        o = np.lexsort((t, key))
        ks, ts = key[o], t[o]
        same = np.r_[False, ks[1:] == ks[:-1]]
        gap = np.where(same, np.r_[np.inf, np.diff(ts)], np.inf)
        # causal rolling median / MAD of the previous `hist` gaps of the same key
        import pandas as pd
        grp = np.cumsum(~same)
        s = pd.Series(np.where(np.isfinite(gap), gap, np.nan))
        prev = s.groupby(grp).shift(1)
        med = prev.groupby(grp).rolling(hist, min_periods=5).median().reset_index(level=0, drop=True)
        med = med.sort_index().to_numpy()
        dev = (prev - pd.Series(med)).abs()
        mad = dev.groupby(grp).rolling(hist, min_periods=5).median().reset_index(level=0, drop=True)
        mad = mad.sort_index().to_numpy()
        periodic = np.isfinite(med) & (mad / np.maximum(med, 1e-9) < per_disp) & np.isfinite(gap)
        if robust:
            sig = 1.4826 * np.nan_to_num(mad)
            thr = med - np.maximum((1.0 - off_frac) * med, z_off * sig)
            offgrid = periodic & (gap < thr)
            zz = np.abs(gap - med) / np.maximum(sig, 0.02 * np.nan_to_num(med, nan=1.0))
            absdev = np.where(periodic, np.minimum(np.nan_to_num(zz), z_cap), 0.0)
        else:
            offgrid = periodic & (gap < off_frac * med)
            absdev = np.where(periodic, np.minimum(np.abs(gap / np.maximum(med, 1e-9) - 1.0), 1.0), 0.0)
        back = np.empty_like(o)
        back[o] = np.arange(len(o))
        self.t = t                                   # time-sorted (tx is sorted by t)
        self.uid = tx["uid"][req]
        self.periodic = periodic[back]
        self.offgrid = offgrid[back]
        self.absdev = absdev[back]
        self._c = {k: np.r_[0.0, np.cumsum(v)] for k, v in
                   dict(per=self.periodic.astype(float), off=self.offgrid.astype(float),
                        aper=(~self.periodic).astype(float), dev=self.absdev).items()}
        self._cu = {u: np.r_[0.0, np.cumsum((self.offgrid & (self.uid == u)).astype(float))] for u in (1, 2, 3)}

    def features(self, t_end, L):
        """Features for windows ending at t_end (array) with support length L (array, seconds)."""
        t_end = np.atleast_1d(np.asarray(t_end, float))
        L = np.broadcast_to(np.asarray(L, float), t_end.shape)
        a = np.searchsorted(self.t, t_end - L, side="left")
        b = np.searchsorted(self.t, t_end, side="right")
        c = {k: v[b] - v[a] for k, v in self._c.items()}
        mins = np.maximum(L / 60.0, 1e-9)
        off_u = np.max(np.stack([v[b] - v[a] for v in self._cu.values()]), 0)
        return np.stack([np.log1p(c["off"] / mins), c["off"] / np.maximum(c["per"], 1.0),
                         np.log1p(c["aper"] / mins), c["dev"] / np.maximum(c["per"], 1.0),
                         np.log1p(off_u / mins), np.log1p(c["per"] / mins)], 1)
