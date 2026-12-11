"""Protocol patch (written by the protocol owner): add the sealed benign stress test R4 to the D2 testbed generator.

Usage:  python apply_r4.py <path to src/testbed.py>
Applied only after FROZEN_CONFIG.json holds both the T1 and the T2 sections (see protocol/R4_spec.md).

Design (paired with the standard run of the same seed):
  * every draw of the main RNG stream is unchanged, so all traffic before t4 and all attack traffic
    are identical to the standard dataset of the same seed; R4 uses its own stream (seed + 4444);
  * t4 = test day 4 (day index 4) 06:30; R4 lasts until the end of the record;
  * (1) HMI polling in [t4, T) is regenerated with jitter sigma x4, in-cycle spacing 70 ms and response
        latency U[10, 45] ms (the same regime logic: maintenance, R3 order/timing);
    (2) a benign historian client (role 'hmi') polls PLC 1 and PLC 3 with FC3 hr0 qty10 and FC4 ir0 qty10
        every 10 s (jitter sigma 0.05 s, random phase), same latency;
    (3) three in-range operator FC6 chlorine set-point changes at random times in [t4, T);
  * stage-D effects of campaigns (listen-only suppression, flood exceptions) are applied to the new
    polling responses as in the standard generator;
  * all R4 traffic is labelled normal.
"""
import sys
from pathlib import Path

p = Path(sys.argv[1])
s = p.read_text(encoding="utf-8")


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, f"expected {count} occurrence(s), found {n}: {old[:60]!r}"
    s = s.replace(old, new)


rep("""    a1_minutes: tuple = (20, 40)
""", """    a1_minutes: tuple = (20, 40)
    r4: bool = False                  # sealed benign stress test R4 (final evaluation only)
""")

rep("""    rng_a1 = np.random.default_rng(cfg.seed + 7777)    # separate stream: A1 does not perturb the rest
    events = _setpoint_events(cfg, reg, camps, rng, rng_a1)
""", """    rng_a1 = np.random.default_rng(cfg.seed + 7777)    # separate stream: A1 does not perturb the rest
    events = _setpoint_events(cfg, reg, camps, rng, rng_a1)
    # ---- R4 (sealed stress test): own RNG stream, so the standard run of the seed is unchanged --------
    t4 = 4 * DAY + 6.5 * 3600 if (cfg.r4 and T > 4 * DAY + 6.5 * 3600) else None
    if t4 is not None:
        reg["r4"] = t4
    rng4 = np.random.default_rng(cfg.seed + 4444)
    if t4 is not None:
        for tt in np.sort(rng4.uniform(t4, T - 600, 3)):
            hr = (tt % DAY) / 3600
            rngcl = NOM["cl_day"] if 6 <= hr < 22 else NOM["cl_night"]
            events.append(dict(t=float(tt), uid=2, table=3, addr=0, value=round(float(rng4.uniform(*rngcl)), 2),
                               src=0, stage=0, camp=-1, fc=6))
        events.sort(key=lambda e: e["t"])
""")

rep("""    rval = _lookup_values(rt, pu, pf, pa, regs, config_vals)
    rval[rexc != 0] = np.nan
    R.add(rt[keep], 0, pu[keep], pf[keep], -1, pa[keep], pq[keep], rval[keep], rexc[keep], 1, 0, -1)
""", """    rval = _lookup_values(rt, pu, pf, pa, regs, config_vals)
    rval[rexc != 0] = np.nan
    if t4 is not None:
        # R4: drop the standard polling in [t4, T) (requests were added above) and regenerate it
        m4 = pt >= t4
        R.parts = {c: [v[~m4] if (len(v) == len(pt) and i == 0) else v for i, v in enumerate(R.parts[c])]
                   for c in R.cols}
        keep &= ~m4
    R.add(rt[keep], 0, pu[keep], pf[keep], -1, pa[keep], pq[keep], rval[keep], rexc[keep], 1, 0, -1)
    if t4 is not None:
        _add_r4_polling(R, cfg, reg, camps, regs, config_vals, t4, T, rng4)
""")

rep("""def generate(cfg: TestbedConfig):""", '''def _add_r4_polling(R, cfg, reg, camps, regs, config_vals, t4, T, rng4):
    """R4: HMI polling in [t4, T) with jitter x4, in-cycle spacing 70 ms, latency 10-45 ms, plus a benign
    historian client (role hmi) polling PLC 1 and 3 (FC3 hr0 qty10, FC4 ir0 qty10) every 10 s."""
    cuts = sorted({t4, T} | {x for se in reg["r2"] for x in se if t4 < x < T} |
                  ({reg["r3"]} if (reg["r3"] is not None and t4 < reg["r3"] < T) else set()))
    parts = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        mid = 0.5 * (a + b)
        maint = bool(_is_maint(np.array([mid]), reg["r2"])[0])
        post_r3 = reg["r3"] is not None and mid >= reg["r3"]
        order = [2, 3, 1] if post_r3 else [1, 2, 3]
        fcs = [4, 1, 3] if post_r3 else [3, 4, 1]
        if maint:
            period, jit = 5.0, 0.10
        elif post_r3:
            period, jit = 1.6, 0.15
        else:
            period, jit = 2.0, 0.03
        q = _poll(a, b, period, 4 * jit, 0.07, _seq(order, fcs, 20 if maint else 10), rng4)
        if q is not None:
            parts.append(q)
    q = _poll(t4, T, 10.0, 0.05, 0.07, [(1, 3, 0, 10), (1, 4, 0, 10), (3, 3, 0, 10), (3, 4, 0, 10)], rng4)
    if q is not None:
        parts.append(q)
    pt, pu, pf, pa, pq = (np.concatenate([x[i] for x in parts]) for i in range(5))
    R.add(pt, 0, pu, pf, -1, pa, pq, np.nan, 0, 0, 0, -1)
    rt = pt + rng4.uniform(0.010, 0.045, len(pt))
    rexc = np.where(rng4.random(len(pt)) < 2e-5, 6, 0).astype(np.int8)
    keep = rng4.random(len(pt)) > 2e-5
    for c in camps:
        for s, a, b in c["stages"]:
            if s != 4:
                continue
            m = (pu == c["d_target"]) & (pt >= a) & (pt < b)
            if c["d_kind"] == "listen_only":
                keep &= ~m
            else:
                rexc[m & (rng4.random(len(pt)) < 0.5)] = 6
    rval = _lookup_values(rt, pu, pf, pa, regs, config_vals)
    rval[rexc != 0] = np.nan
    R.add(rt[keep], 0, pu[keep], pf[keep], -1, pa[keep], pq[keep], rval[keep], rexc[keep], 1, 0, -1)


def generate(cfg: TestbedConfig):''')

rep("""def get_dataset(seed, a1=False, cache_dir=None, n_days=5.0):
    \"\"\"Generate (or load from cache) the dataset for a seed.\"\"\"""",
    """def get_dataset(seed, a1=False, cache_dir=None, n_days=5.0, r4=False):
    \"\"\"Generate (or load from cache) the dataset for a seed (r4: sealed stress test R4, final seeds only).\"\"\"""")
rep("""    tag = f"testbed_s{seed}{'_a1' if a1 else ''}.npz\"""",
    """    tag = f"testbed_s{seed}{'_a1' if a1 else ''}{'_r4' if r4 else ''}.npz\"""")
rep("""    cfg = TestbedConfig(seed=seed if not a1 else seed, n_days=n_days, a1_injection=a1)""",
    """    cfg = TestbedConfig(seed=seed if not a1 else seed, n_days=n_days, a1_injection=a1, r4=r4)""")

p.write_text(s, encoding="utf-8")
print("R4 patch applied to", p)
