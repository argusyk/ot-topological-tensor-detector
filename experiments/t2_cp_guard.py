"""Technical-failure policy for the frozen CP calibration (track T2, addendum "T2.technical_failure_policy").

The frozen tier2.fit_cp (non-negative CP by HALS, SVD initialisation) can return non-finite factors when the
calibration tensor has all-zero slices (tokens or time slices that never occur in the normal-train windows, as
with the short or erratic a+c window on development seed 2).  That crashes tier2.select_rank (CORCONDIA) and
Tier2.set_cp.  Rule: any non-finite CP fit is refitted ONCE with init="random" and the same seed; if the refit is
still non-finite, the run stops.  Finite fits are returned unchanged (bit-identical), so the guard changes nothing
where the frozen code works.  Installed at run time (no frozen file is modified); every refit is logged.
"""
from __future__ import annotations

import numpy as np

import tier2 as T2

LOG = []                 # one dict per guarded refit
CONTEXT = {}             # set by the caller: seed, variant / graph variant, stage


def _finite(w, fac, e):
    return bool(np.isfinite(e) and np.all(np.isfinite(w)) and all(np.all(np.isfinite(f)) for f in fac))


def install():
    if getattr(T2.fit_cp, "_guarded", False):
        return
    import tensorly as tl
    from tensorly.decomposition import non_negative_parafac_hals
    orig = T2.fit_cp

    def fit_cp_guarded(X, R, seed=0, n_iter=150):
        w, fac, e = orig(X, R, seed, n_iter)
        if _finite(w, fac, e):
            return w, fac, e
        cp = non_negative_parafac_hals(tl.tensor(X), rank=R, n_iter_max=n_iter, init="random", random_state=seed,
                                       tol=1e-7)
        w2, fac2 = cp
        Xh = tl.cp_to_tensor(cp)
        e2 = float(((X - Xh) ** 2).sum() / (X ** 2).sum())
        X = np.asarray(X)
        rec = dict(CONTEXT, rank=int(R), seed_cp=int(seed), tensor_shape=list(X.shape),
                   zero_slices=[int((X.sum(axis=tuple(j for j in range(3) if j != m)) == 0).sum()) for m in range(3)],
                   relerr_refit=e2, finite_after_refit=_finite(w2, fac2, e2))
        LOG.append(rec)
        if not rec["finite_after_refit"]:
            raise RuntimeError(f"CP fit still non-finite after the guarded refit: {rec}")
        return w2, fac2, e2

    fit_cp_guarded._guarded = True
    T2.fit_cp = fit_cp_guarded
