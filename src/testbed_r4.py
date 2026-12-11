"""[R4 VARIANT — sealed stress test of the protocol owner; generated from src/testbed.py by protocol/apply_r4.py; testbed.py itself is unchanged and frozen]
Synthetic ICS (water-treatment-like) testbed with Modbus/TCP traffic, benign regime shifts and
labelled multi-stage attack campaigns.  Everything here is SYNTHETIC.

Process (1 Hz): 3 PLCs (Modbus unit IDs 1-3)
  PLC1 tank:      level h [m] (input reg 0), outflow [m3/s] (ir1), pump coil 0, holding regs 0/1 = low/high
                  level set-points of the hysteresis pump controller.
  PLC2 chlorine:  dosing set-point [mg/L] (holding reg 0), dosing flow (ir0), residual chlorine (ir1),
                  dosing-pump coil 0.
  PLC3 pressure:  valve position set-point [%] (holding reg 0), network pressure [bar] (ir0), valve actual (ir1),
                  auto-mode coil 0.
Traffic: SCADA master (HMI) polls every PLC every ~2 s (FC3 holding, FC4 input, FC1 coils, fixed order),
responses carry values; operator FC6 writes; engineering workstation (maintenance only).
Regime shifts (benign): R1 day/night demand + scheduled set-points; R2 maintenance (polling 5 s, extra
register set, engineering traffic incl. FC43/FC8/FC16); R3 HMI update (polling order/timing) - TEST ONLY.
Campaigns: stages A recon, B collection, C manipulation, D impair (see results/testbed.md for the
ATT&CK-for-ICS mapping).  Train and test campaign parameters are drawn from disjoint ranges.

Transaction records (one per request and one per response):
  t [s], src role (0 hmi, 1 eng, 2 unknown/attacker host; responses carry the client's role),
  uid, fc, sub (FC8/FC43 sub-function, -1 otherwise), addr, qty, val (first register/coil value or
  written value, NaN if none), exc (exception code, 0 = none), dir (0 request, 1 response),
  stage (0 benign, 1..4 = A..D), camp (campaign id or -1), regkey (register identity for value buckets).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
import numpy as np

DAY = 86400
STEP = 10                     # Tier-1 aggregation step [s]
STAGES = ["normal", "A_recon", "B_collection", "C_manipulation", "D_impair"]
SRC_ROLES = ["hmi", "eng", "unknown"]
FC_NAMES = {1: "read_coils", 2: "read_discrete", 3: "read_holding", 4: "read_input", 5: "write_coil",
            6: "write_register", 15: "write_coils", 16: "write_registers", 8: "diagnostics",
            43: "device_id"}
TELEMETRY = ["level", "outflow", "pump", "dose_flow", "chlorine", "chlorine_sp", "valve_pos", "pressure"]

# nominal operating ranges (benign)
NOM = dict(sp_low=2.0, sp_high=4.0, cl_day=(1.3, 1.8), cl_night=(1.0, 1.3), valve_day=(52., 65.),
           valve_night=(30., 40.))
VALID_UIDS = (1, 2, 3)
HR_RANGE, IR_RANGE, CO_RANGE = 200, 100, 64


def regkey(uid, table, addr):
    """Integer register identity: uid*10000 + table*1000 + min(addr, 999); table 1 coil, 3 hr, 4 ir."""
    return np.asarray(uid) * 10000 + np.asarray(table) * 1000 + np.minimum(np.asarray(addr), 999)


def fc_table(fc):
    fc = np.asarray(fc)
    return np.select([np.isin(fc, (1, 5, 15)), np.isin(fc, (3, 6, 16)), fc == 4], [1, 3, 4], 0)


# ----------------------------------------------------------------------------------------------
@dataclass
class CampaignParams:
    split: str                   # "train" | "test"
    stealth_lo: float
    stealth_hi: float
    stealth_lo2: float | None    # optional second (disjoint) interval
    stealth_hi2: float | None
    p_second: float
    p_spoof: float
    dur_min: dict                # stage -> (lo, hi) minutes
    gap_min: tuple
    c_kinds: tuple
    chlor_slope: tuple           # mg/L per minute (ramp speed)
    flood_rate: tuple            # req/s
    scan_uids: tuple             # (lo, hi) unit-id scan range
    write_period: tuple          # seconds between manipulation writes


TRAIN_PARAMS = CampaignParams(
    split="train", stealth_lo=0.3, stealth_hi=1.0, stealth_lo2=None, stealth_hi2=None, p_second=0.0,
    p_spoof=0.3, dur_min={1: (5, 25), 2: (15, 60), 3: (10, 45), 4: (5, 20)}, gap_min=(2, 30),
    c_kinds=("chlor_ramp", "pump_force"), chlor_slope=(0.3, 0.6), flood_rate=(8.0, 15.0),
    scan_uids=(4, 30), write_period=(20, 40))
TEST_PARAMS = CampaignParams(
    split="test", stealth_lo=0.05, stealth_hi=0.3, stealth_lo2=1.0, stealth_hi2=1.5, p_second=0.3,
    p_spoof=0.6, dur_min={1: (3, 30), 2: (20, 90), 3: (10, 60), 4: (5, 30)}, gap_min=(5, 45),
    c_kinds=("chlor_ramp", "valve_ramp", "level_sp_fc16", "pump_force"), chlor_slope=(0.05, 0.2),
    flood_rate=(2.0, 8.0), scan_uids=(31, 247), write_period=(45, 120))


@dataclass
class TestbedConfig:
    seed: int = 0
    n_days: float = 5.0
    train_end: float = 1.5 * DAY      # normal-only Tier-1 training data [0, train_end)
    val_end: float = 2.0 * DAY        # normal validation [train_end, val_end)
    atk_end: float = 3.0 * DAY        # labelled attack-train day [val_end, atk_end)
    n_train_campaigns: int = 5
    n_test_campaigns: int = 8
    r3: bool = True                   # HMI update in the test period
    a1_injection: bool = False        # E6: volatility injection before stage C (test campaigns)
    a1_minutes: tuple = (20, 40)
    r4: bool = False                  # sealed benign stress test R4 (final evaluation only)


# ----------------------------------------------------------------------------------------------
class _Recs:
    """Accumulator of transaction records (lists of arrays)."""
    cols = ("t", "src", "uid", "fc", "sub", "addr", "qty", "val", "exc", "dir", "stage", "camp")

    def __init__(self):
        self.parts = {c: [] for c in self.cols}

    def add(self, t, src, uid, fc, sub=-1, addr=0, qty=1, val=np.nan, exc=0, dir=0, stage=0, camp=-1):
        t = np.atleast_1d(np.asarray(t, float))
        n = len(t)
        if n == 0:
            return
        vals = dict(t=t, src=src, uid=uid, fc=fc, sub=sub, addr=addr, qty=qty, val=val, exc=exc,
                    dir=dir, stage=stage, camp=camp)
        for c in self.cols:
            v = np.asarray(vals[c])
            if v.ndim == 0:
                v = np.full(n, v)
            self.parts[c].append(v)

    def finish(self):
        out = {}
        for c in self.cols:
            out[c] = np.concatenate(self.parts[c]) if self.parts[c] else np.zeros(0)
        order = np.argsort(out["t"], kind="stable")
        dt = dict(t=np.float64, src=np.int8, uid=np.int16, fc=np.int16, sub=np.int16, addr=np.int32,
                  qty=np.int16, val=np.float32, exc=np.int8, dir=np.int8, stage=np.int8, camp=np.int16)
        return {c: out[c][order].astype(dt[c]) for c in self.cols}


# ----------------------------------------------------------------------------------------------
def _schedule_regimes(cfg: TestbedConfig, rng):
    T = cfg.n_days * DAY
    # R1 onsets: 06:00 (day) and 22:00 (night)
    r1 = []
    for d in range(int(np.ceil(cfg.n_days))):
        for h in (6, 22):
            t = d * DAY + h * 3600
            if 0 < t < T:
                r1.append(t)
    # R2 maintenance windows: one in [0, train_end), one in validation, one in attack-train day,
    # one per test day.  Duration 60-120 min, start 08:00-15:00.
    r2 = []
    day_slots = [0, 1, 2, 3, 4] if cfg.n_days >= 5 else list(range(int(cfg.n_days)))
    for d in day_slots:
        if d == 1:   # day 1: put the window in the validation half-day [36 h, 48 h)
            s = d * DAY + rng.uniform(13.0, 15.5) * 3600
        else:
            s = d * DAY + rng.uniform(8.0, 15.0) * 3600
        dur = rng.uniform(60, 120) * 60
        r2.append((s, s + dur))
    r3 = None
    if cfg.r3:
        r3 = cfg.atk_end + rng.uniform(8.0, 16.0) * 3600
    return dict(r1=r1, r2=r2, r3=r3)


def _is_maint(t, r2):
    m = np.zeros(np.shape(t), bool)
    for s, e in r2:
        m |= (t >= s) & (t < e)
    return m


def _sample_campaign(cid, t0, slot, P: CampaignParams, rng, a1=False, a1_minutes=(20, 40)):
    """Sample stage structure and parameters of one campaign inside [t0, t0+slot)."""
    while True:
        has = {1: rng.random() < 0.8, 2: rng.random() < 0.7, 3: rng.random() < 0.85,
               4: rng.random() < 0.6}
        if sum(has.values()) >= 2:
            break
    if P.stealth_lo2 is not None and rng.random() < P.p_second:
        stealth = rng.uniform(P.stealth_lo2, P.stealth_hi2)
    else:
        stealth = rng.uniform(P.stealth_lo, P.stealth_hi)
    spoof = bool(rng.random() < P.p_spoof)
    durs = {s: rng.uniform(*P.dur_min[s]) * 60 for s in (1, 2, 3, 4) if has[s]}
    gaps = {s: rng.uniform(*P.gap_min) * 60 for s in durs}
    a1_draw = rng.uniform(*a1_minutes) * 60          # always drawn: identical campaigns with/without A1
    a1_dur = a1_draw if (a1 and 3 in durs) else 0.0
    total = sum(durs.values()) + sum(gaps.values())
    if total > 0.9 * slot:                      # shrink to fit the slot
        f = 0.9 * slot / total
        durs = {s: v * f for s, v in durs.items()}
        gaps = {s: v * f for s, v in gaps.items()}
        total = 0.9 * slot
    start = t0 + rng.uniform(0, max(1.0, slot - total))
    stages, t = [], start
    for s in (1, 2, 3, 4):
        if s not in durs:
            continue
        stages.append((s, t, t + durs[s]))
        t += durs[s] + gaps[s]
    c_kind = str(rng.choice(P.c_kinds))
    target = {"chlor_ramp": 2, "valve_ramp": 3, "level_sp_fc16": 1, "pump_force": 1}[c_kind]
    d_kind = str(rng.choice(["listen_only", "flood"]))
    d_target = int(rng.integers(1, 4))
    return dict(cid=cid, split=P.split, stealth=float(stealth), spoof=spoof, stages=stages,
                c_kind=c_kind, c_target=target, d_kind=d_kind, d_target=d_target,
                chlor_slope=float(rng.uniform(*P.chlor_slope)), flood_rate=float(rng.uniform(*P.flood_rate)),
                scan_lo=int(P.scan_uids[0]), scan_hi=int(P.scan_uids[1]),
                write_period=float(rng.uniform(*P.write_period)), a1_dur=float(a1_dur),
                chlor_target=float(rng.uniform(3.0, 6.0)), valve_target=float(rng.uniform(88, 100)),
                lvl_sp=(float(rng.uniform(0.4, 0.8)), float(rng.uniform(4.85, 4.98))))


def _place_campaigns(t_lo, t_hi, n, P, rng, cid0, a1=False, a1_minutes=(20, 40)):
    slot = (t_hi - t_lo) / n
    return [_sample_campaign(cid0 + i, t_lo + i * slot, slot, P, rng, a1, a1_minutes) for i in range(n)]


# ----------------------------------------------------------------------------------------------
def _setpoint_events(cfg, reg, camps, rng, rng_a1=None):
    """Benign + malicious write events that change process set-points.
    Returns list of dicts(t, uid, table, addr, value, src, stage, camp, fc)."""
    T = cfg.n_days * DAY
    ev = []
    # initial values
    ev += [dict(t=0.0, uid=1, table=3, addr=0, value=NOM["sp_low"], src=0, stage=0, camp=-1, fc=0),
           dict(t=0.0, uid=1, table=3, addr=1, value=NOM["sp_high"], src=0, stage=0, camp=-1, fc=0),
           dict(t=0.0, uid=2, table=3, addr=0, value=1.15, src=0, stage=0, camp=-1, fc=0),
           dict(t=0.0, uid=3, table=3, addr=0, value=35.0, src=0, stage=0, camp=-1, fc=0)]
    # R1 scheduled HMI writes at 06:00 / 22:00 (+ small delay)
    for t in reg["r1"]:
        day = ((t % DAY) / 3600) < 12
        cl = rng.uniform(*(NOM["cl_day"] if day else NOM["cl_night"]))
        va = rng.uniform(*(NOM["valve_day"] if day else NOM["valve_night"]))
        ev.append(dict(t=t + rng.uniform(5, 60), uid=2, table=3, addr=0, value=round(cl, 2), src=0, stage=0,
                       camp=-1, fc=6))
        ev.append(dict(t=t + rng.uniform(60, 180), uid=3, table=3, addr=0, value=round(va, 1), src=0,
                       stage=0, camp=-1, fc=6))
    # random operator tweaks during the day (Poisson, ~1 per 3 h of daytime)
    t = 0.0
    while True:
        t += rng.exponential(3 * 3600)
        if t >= T:
            break
        hour = (t % DAY) / 3600
        if not (7 <= hour < 21):
            continue
        if rng.random() < 0.5:
            ev.append(dict(t=t, uid=2, table=3, addr=0, value=round(rng.uniform(*NOM["cl_day"]), 2), src=0,
                           stage=0, camp=-1, fc=6))
        else:
            ev.append(dict(t=t, uid=3, table=3, addr=0, value=round(rng.uniform(*NOM["valve_day"]), 1), src=0,
                           stage=0, camp=-1, fc=6))
    # malicious manipulation writes + operator restore
    for c in camps:
        st = {s: (a, b) for s, a, b in c["stages"]}
        src = 0 if c["spoof"] else 2
        if 3 in st:
            a, b = st[3]
            per = c["write_period"]
            times = np.arange(a, b, per)
            if c["c_kind"] == "chlor_ramp":
                # ramp at chlor_slope mg/L/min from 1.5 towards chlor_target, then re-assert
                vals = np.minimum(1.5 + c["chlor_slope"] * (times - a) / 60, c["chlor_target"])
                ev += [dict(t=float(tt), uid=2, table=3, addr=0, value=float(round(v, 2)), src=src, stage=3,
                            camp=c["cid"], fc=6) for tt, v in zip(times, vals)]
            elif c["c_kind"] == "valve_ramp":
                frac = np.clip((times - a) / max(60.0, 0.7 * (b - a)), 0, 1)
                vals = 55 + frac * (c["valve_target"] - 55)
                ev += [dict(t=float(tt), uid=3, table=3, addr=0, value=float(round(v, 1)), src=src, stage=3,
                            camp=c["cid"], fc=6) for tt, v in zip(times, vals)]
            elif c["c_kind"] == "level_sp_fc16":
                times = np.arange(a, b, max(per, 60.0))
                for tt in times:
                    ev.append(dict(t=float(tt), uid=1, table=3, addr=0, value=c["lvl_sp"][0], src=src, stage=3,
                                   camp=c["cid"], fc=16))
                    ev.append(dict(t=float(tt) + 1e-3, uid=1, table=3, addr=1, value=c["lvl_sp"][1], src=src,
                                   stage=3, camp=c["cid"], fc=16))
            # restore after the campaign's last stage (operator regains view), benign HMI writes
            last_end = max(e for _, _, e in c["stages"])
            tr = last_end + rng.uniform(60, 300)
            if c["c_kind"] == "chlor_ramp":
                ev.append(dict(t=tr, uid=2, table=3, addr=0, value=1.5, src=0, stage=0, camp=-1, fc=6))
            elif c["c_kind"] == "valve_ramp":
                ev.append(dict(t=tr, uid=3, table=3, addr=0, value=55.0, src=0, stage=0, camp=-1, fc=6))
            elif c["c_kind"] == "level_sp_fc16":
                ev.append(dict(t=tr, uid=1, table=3, addr=0, value=NOM["sp_low"], src=0, stage=0, camp=-1, fc=16))
                ev.append(dict(t=tr + 1e-3, uid=1, table=3, addr=1, value=NOM["sp_high"], src=0, stage=0, camp=-1,
                               fc=16))
        if c.get("a1_dur", 0) > 0 and 3 in st:
            # A1: in-range set-point dithering on the C target register before (and during) stage C
            a, b = st[3][0] - c["a1_dur"], st[3][1]
            r = rng_a1
            times = np.sort(r.uniform(a, b, int((b - a) / r.uniform(60, 120)) + 1))
            for tt in times:
                if c["c_target"] == 2:
                    v, uid = round(r.uniform(*NOM["cl_day"]), 2), 2
                elif c["c_target"] == 3:
                    v, uid = round(r.uniform(*NOM["valve_day"]), 1), 3
                else:
                    continue
                if tt >= st[3][0]:
                    continue            # during C the attacker's own writes dominate
                ev.append(dict(t=float(tt), uid=uid, table=3, addr=0, value=v, src=src, stage=2, camp=c["cid"],
                               fc=6))
    ev.sort(key=lambda e: e["t"])
    return ev


def _piecewise(n_sec, events, uid, table, addr):
    ts = [e["t"] for e in events if e["uid"] == uid and e["table"] == table and e["addr"] == addr]
    vs = [e["value"] for e in events if e["uid"] == uid and e["table"] == table and e["addr"] == addr]
    idx = np.searchsorted(np.asarray(ts), np.arange(n_sec) + 0.5, side="right") - 1
    return np.asarray(vs, float)[np.clip(idx, 0, None)]


def simulate_process(cfg, reg, events, camps, rng):
    n = int(cfg.n_days * DAY)
    tsec = np.arange(n, dtype=float)
    hour = (tsec % DAY) / 3600.0
    # R1: demand day/night with 10-min linear transitions at 06:00 and 22:00
    day = np.clip((hour - 6) * 6, 0, 1) * np.clip((22 - hour) * 6, 0, 1)
    base = 0.014 + (0.030 - 0.014) * day
    diurnal = 1 + 0.12 * np.sin(2 * np.pi * (hour - 9) / 24)
    ar = np.zeros(n)
    eps = rng.normal(0, 0.0015, n)
    phi = 0.995
    for i in range(1, n):          # AR(1) demand noise
        ar[i] = phi * ar[i - 1] + eps[i]
    demand = np.clip(base * diurnal * (1 + ar), 0.003, None)
    sp_low = _piecewise(n, events, 1, 3, 0)
    sp_high = _piecewise(n, events, 1, 3, 1)
    cl_sp = _piecewise(n, events, 2, 3, 0)
    v_sp = _piecewise(n, events, 3, 3, 0)
    force = np.zeros(n, bool)
    for c in camps:
        for s, a, b in c["stages"]:
            if s == 3 and c["c_kind"] == "pump_force":
                force[int(a):int(b)] = True
    A, Qp = 10.0, 0.05
    h, pump, dose, cl, va, p = 3.0, 0, 0.0, 1.2, 35.0, 2.0
    out = {k: np.zeros(n) for k in ("level", "pump", "dose_flow", "chlorine", "valve_pos", "pressure")}
    nz = rng.normal(0, 1, (n, 4))
    for i in range(n):
        D = demand[i]
        if force[i]:
            pump = 1
        elif h < sp_low[i]:
            pump = 1
        elif h > sp_high[i]:
            pump = 0
        h = min(max(h + (Qp * pump - D) / A, 0.0), 5.0)
        dose += (2.0 * cl_sp[i] * D - dose) / 30.0
        cl += (dose / (2.0 * max(D, 1e-4)) - cl) / 180.0
        va += (v_sp[i] - va) / 20.0
        pss = 1.6 + 3.0 * va / 100.0 - 30.0 * D
        p += (pss - p) / 15.0
        out["level"][i] = h
        out["pump"][i] = pump
        out["dose_flow"][i] = dose
        out["chlorine"][i] = cl
        out["valve_pos"][i] = va
        out["pressure"][i] = p
    tel = {
        "level": out["level"] + 0.005 * nz[:, 0],
        "outflow": demand * (1 + 0.02 * nz[:, 1]),
        "pump": out["pump"],
        "dose_flow": out["dose_flow"] * (1 + 0.02 * nz[:, 2]),
        "chlorine": out["chlorine"] + 0.02 * nz[:, 3],
        "chlorine_sp": cl_sp,
        "valve_pos": out["valve_pos"],
        "pressure": out["pressure"] + 0.02 * rng.normal(0, 1, n),
    }
    regs = {  # register values seen by Modbus reads (first register of each table)
        regkey(1, 3, 0).item(): sp_low, regkey(1, 3, 1).item(): sp_high,
        regkey(1, 4, 0).item(): tel["level"], regkey(1, 4, 1).item(): tel["outflow"],
        regkey(1, 1, 0).item(): out["pump"],
        regkey(2, 3, 0).item(): cl_sp, regkey(2, 4, 0).item(): tel["dose_flow"],
        regkey(2, 4, 1).item(): tel["chlorine"], regkey(2, 1, 0).item(): np.ones(n),
        regkey(3, 3, 0).item(): v_sp, regkey(3, 4, 0).item(): tel["pressure"],
        regkey(3, 4, 1).item(): tel["valve_pos"], regkey(3, 1, 0).item(): np.ones(n),
    }
    return tel, regs, demand


def _lookup_values(t, uid, fc, addr, regs, config_vals):
    """Value of the first register/coil addressed (NaN if not a read of a known register)."""
    n_sec = len(next(iter(regs.values())))
    key = regkey(uid, fc_table(fc), addr)
    val = np.full(len(t), np.nan, np.float32)
    sec = np.clip(t.astype(np.int64), 0, n_sec - 1)
    for k in np.unique(key):
        m = key == k
        if k in regs:
            val[m] = regs[k][sec[m]]
        elif (k % 1000) >= 100 and ((k // 1000) % 10) == 3:      # config holding registers
            val[m] = config_vals.get(int(k), 1000.0)
        elif ((k // 1000) % 10) in (1, 3, 4):
            val[m] = 0.0
    return val


# ----------------------------------------------------------------------------------------------
def _poll(t0, t1, period, jitter, spacing, seq, rng):
    """HMI polling: cycles every `period` s, each cycle issues `seq` = [(uid, fc, addr, qty), ...]."""
    if t1 <= t0:
        return None
    n_cyc = int((t1 - t0) / period) + 2
    starts = t0 + np.cumsum(np.r_[rng.uniform(0, period), period + rng.normal(0, jitter, n_cyc - 1)])
    starts = starts[starts < t1]
    k = len(seq)
    off = np.arange(k) * spacing
    t = (starts[:, None] + off[None, :] + np.abs(rng.normal(0, 0.004, (len(starts), k)))).ravel()
    seq = np.asarray(seq)
    rep = np.tile(seq, (len(starts), 1))
    return t, rep[:, 0], rep[:, 1], rep[:, 2], rep[:, 3]


def _seq(order, fcs, qty3):
    out = []
    for u in order:
        for fc in fcs:
            q = {3: qty3, 4: 10, 1: 8}[fc]
            out.append((u, fc, 0, q))
    return out


def _add_r4_polling(R, cfg, reg, camps, regs, config_vals, t4, T, rng4):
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


def generate(cfg: TestbedConfig):
    """Generate one synthetic dataset. Returns dict with transactions, telemetry, labels and metadata."""
    rng = np.random.default_rng(cfg.seed)
    T = cfg.n_days * DAY
    reg = _schedule_regimes(cfg, rng)
    camps = _place_campaigns(cfg.val_end, cfg.atk_end, cfg.n_train_campaigns, TRAIN_PARAMS, rng, 0)
    camps += _place_campaigns(cfg.atk_end, T, cfg.n_test_campaigns, TEST_PARAMS, rng, 100,
                              a1=cfg.a1_injection, a1_minutes=cfg.a1_minutes)
    rng_a1 = np.random.default_rng(cfg.seed + 7777)    # separate stream: A1 does not perturb the rest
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
    tel, regs, demand = simulate_process(cfg, reg, events, camps, rng)
    config_vals = {int(regkey(u, 3, a)): float(rng.integers(100, 5000)) for u in VALID_UIDS for a in range(100, 120)}
    R = _Recs()

    # ---- HMI polling, split into regime segments -------------------------------------------------
    cuts = sorted({0.0, T, *(s for s, _ in reg["r2"]), *(e for _, e in reg["r2"])} |
                  ({reg["r3"]} if reg["r3"] else set()))
    req_parts = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        mid = 0.5 * (a + b)
        maint = bool(_is_maint(np.array([mid]), reg["r2"])[0])
        post_r3 = reg["r3"] is not None and mid >= reg["r3"]
        order = [2, 3, 1] if post_r3 else [1, 2, 3]
        fcs = [4, 1, 3] if post_r3 else [3, 4, 1]
        if maint:
            period, jit, sp = 5.0, 0.10, (0.06 if post_r3 else 0.04)
        elif post_r3:
            period, jit, sp = 1.6, 0.15, 0.06
        else:
            period, jit, sp = 2.0, 0.03, 0.04
        p = _poll(a, b, period, jit, sp, _seq(order, fcs, 20 if maint else 10), rng)
        if p is not None:
            req_parts.append(p)
    pt = np.concatenate([p[0] for p in req_parts])
    pu = np.concatenate([p[1] for p in req_parts])
    pf = np.concatenate([p[2] for p in req_parts])
    pa = np.concatenate([p[3] for p in req_parts])
    pq = np.concatenate([p[4] for p in req_parts])
    R.add(pt, 0, pu, pf, -1, pa, pq, np.nan, 0, 0, 0, -1)
    # responses (benign; may be suppressed / turned into exceptions by stage D below)
    rt = pt + rng.uniform(0.005, 0.02, len(pt))
    rexc = np.where(rng.random(len(pt)) < 2e-5, 6, 0).astype(np.int8)
    keep = rng.random(len(pt)) > 2e-5                       # rare benign time-outs
    for c in camps:
        for s, a, b in c["stages"]:
            if s != 4:
                continue
            m = (pu == c["d_target"]) & (pt >= a) & (pt < b)
            if c["d_kind"] == "listen_only":
                keep &= ~m
            else:
                rexc[m & (rng.random(len(pt)) < 0.5)] = 6
    rval = _lookup_values(rt, pu, pf, pa, regs, config_vals)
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

    # ---- set-point writes (benign operator + malicious) -----------------------------------------
    for e in events:
        if e["fc"] == 0:
            continue
        t, u = e["t"], e["uid"]
        if e["fc"] == 16:
            R.add(t, e["src"], u, 16, -1, e["addr"], 1, e["value"], 0, 0, e["stage"], e["camp"])
            R.add(t + 0.01, e["src"], u, 16, -1, e["addr"], 1, np.nan, 0, 1, e["stage"], e["camp"])
        else:
            R.add(t, e["src"], u, 6, -1, e["addr"], 1, e["value"], 0, 0, e["stage"], e["camp"])
            R.add(t + 0.01, e["src"], u, 6, -1, e["addr"], 1, e["value"], 0, 1, e["stage"], e["camp"])

    # benign operator FC5 (dosing pump coil toggle, rare, daytime) - keeps FC5 from being attack-only
    t = 0.0
    while True:
        t += rng.exponential(10 * 3600)
        if t >= T:
            break
        if 8 <= (t % DAY) / 3600 < 20:
            R.add(t, 0, 2, 5, -1, 0, 1, 1.0, 0, 0, 0, -1)
            R.add(t + 0.01, 0, 2, 5, -1, 0, 1, 1.0, 0, 1, 0, -1)

    # ---- engineering workstation during maintenance (R2) -----------------------------------------
    for s, e in reg["r2"]:
        t = s + rng.uniform(10, 120)
        for u in VALID_UIDS:
            R.add(t + u, 1, u, 43, 14, 0, 1, np.nan, 0, 0, 0, -1)
            R.add(t + u + 0.02, 1, u, 43, 14, 0, 1, np.nan, 0, 1, 0, -1)
        for tt in np.arange(s + 60, e, 60.0):
            for u in VALID_UIDS:
                R.add(tt + 0.1 * u, 1, u, 8, 0, 0, 1, np.nan, 0, 0, 0, -1)
                R.add(tt + 0.1 * u + 0.01, 1, u, 8, 0, 0, 1, np.nan, 0, 1, 0, -1)
        for tt in np.arange(s + 30, e, 30.0):
            u = int(rng.integers(1, 4))
            v = config_vals[int(regkey(u, 3, 100))]
            R.add(tt, 1, u, 3, -1, 100, 20, np.nan, 0, 0, 0, -1)
            R.add(tt + 0.02, 1, u, 3, -1, 100, 20, v, 0, 1, 0, -1)
        for tt in rng.uniform(s, e, 3):
            u = int(rng.integers(1, 4))
            R.add(tt, 1, u, 16, -1, 100, 2, float(rng.integers(100, 5000)), 0, 0, 0, -1)
            R.add(tt + 0.01, 1, u, 16, -1, 100, 2, np.nan, 0, 1, 0, -1)
        tt = rng.uniform(s, e)
        u = int(rng.integers(1, 4))
        R.add(tt, 1, u, 3, -1, 0, 100, np.nan, 0, 0, 0, -1)
        R.add(tt + 0.03, 1, u, 3, -1, 0, 100, float(regs[int(regkey(u, 3, 0))][int(tt)]), 0, 1, 0, -1)

    # ---- attack traffic ------------------------------------------------------------------------
    for c in camps:
        src = 0 if c["spoof"] else 2
        cid = c["cid"]
        for s, a, b in c["stages"]:
            dur = b - a
            if s == 1:          # recon
                for i, u in enumerate(VALID_UIDS):
                    R.add(a + 2 * i, src, u, 43, 14, 0, 1, np.nan, 0, 0, 1, cid)
                    R.add(a + 2 * i + 0.02, src, u, 43, 14, 0, 1, np.nan, 0, 1, 1, cid)
                rate = max(1.5 * c["stealth"], 0.02)
                n = max(5, int(rate * dur))
                ts = np.sort(rng.uniform(a + 10, b, n))
                kind = rng.choice(3, n, p=[0.5, 0.3, 0.2])
                scan = np.arange(c["scan_lo"], c["scan_hi"] + 1)
                for j, (tt, k) in enumerate(zip(ts, kind)):
                    if k == 0:   # unit-id scan
                        u = int(scan[j % len(scan)]) if rng.random() < 0.8 else int(rng.integers(1, 4))
                        R.add(tt, src, u, 3, -1, 0, 1, np.nan, 0, 0, 1, cid)
                        if u in VALID_UIDS:
                            R.add(tt + 0.01, src, u, 3, -1, 0, 1, float(regs[int(regkey(u, 3, 0))][int(tt)]), 0, 1,
                                  1, cid)
                        else:
                            R.add(tt + 0.5, src, u, 3, -1, 0, 1, np.nan, 11, 1, 1, cid)
                    elif k == 1:  # wide range reads
                        u = int(rng.integers(1, 4))
                        ad = int(rng.integers(0, 10)) * 100
                        q = int(rng.integers(100, 126))
                        R.add(tt, src, u, 3, -1, ad, q, np.nan, 0, 0, 1, cid)
                        ok = ad + q <= HR_RANGE
                        R.add(tt + 0.02, src, u, 3, -1, ad, q, np.nan if not ok else 0.0, 0 if ok else 2, 1, 1, cid)
                    else:         # input/coil probes
                        u = int(rng.integers(1, 4))
                        fc = int(rng.choice([4, 1, 2]))
                        ad = int(rng.integers(0, 4)) * 64
                        q = int(rng.integers(16, 120))
                        lim = {4: IR_RANGE, 1: CO_RANGE, 2: CO_RANGE}[fc]
                        ok = ad + q <= lim
                        R.add(tt, src, u, fc, -1, ad, q, np.nan, 0, 0, 1, cid)
                        R.add(tt + 0.02, src, u, fc, -1, ad, q, 0.0 if ok else np.nan, 0 if ok else 2, 1, 1, cid)
            elif s == 2:        # collection: low-rate HMI-like reads
                rate = max(0.2 * c["stealth"], 1 / 300)
                n = max(2, int(rate * dur))
                ts = np.sort(rng.uniform(a, b, n))
                us = rng.integers(1, 4, n)
                fcs = rng.choice([3, 1, 4], n)
                for tt, u, fc in zip(ts, us, fcs):
                    q = {3: 10, 1: 8, 4: 10}[int(fc)]
                    v = _lookup_values(np.array([tt + 0.01]), np.array([u]), np.array([fc]), np.array([0]), regs,
                                       config_vals)[0]
                    R.add(tt, src, int(u), int(fc), -1, 0, q, np.nan, 0, 0, 2, cid)
                    R.add(tt + 0.01, src, int(u), int(fc), -1, 0, q, v, 0, 1, 2, cid)
            elif s == 3:        # manipulation: writes come from `events`; FC5 forcing + monitoring reads
                if c["c_kind"] == "pump_force":
                    per = 5.0 if c["split"] == "train" else 8.0
                    ts = np.arange(a, b, per)
                    R.add(ts, src, 1, 5, -1, 0, 1, 1.0, 0, 0, 3, cid)
                    R.add(ts + 0.01, src, 1, 5, -1, 0, 1, 1.0, 0, 1, 3, cid)
                n = max(2, int(0.05 * dur))
                ts = np.sort(rng.uniform(a, b, n))
                u = c["c_target"]
                v = _lookup_values(ts + 0.01, np.full(n, u), np.full(n, 3), np.zeros(n, int), regs, config_vals)
                R.add(ts, src, u, 3, -1, 0, 10, np.nan, 0, 0, 3, cid)
                R.add(ts + 0.01, src, u, 3, -1, 0, 10, v, 0, 1, 3, cid)
            elif s == 4:        # impair
                u = c["d_target"]
                if c["d_kind"] == "listen_only":
                    R.add(a, src, u, 8, 4, 0, 1, np.nan, 0, 0, 4, cid)   # FC8 sub 04, no response
                else:
                    n = int(c["flood_rate"] * dur)
                    ts = np.sort(rng.uniform(a, b, n))
                    fcs = rng.choice([3, 6], n, p=[0.7, 0.3])
                    R.add(ts, src, u, fcs, -1, 0, np.where(fcs == 3, 125, 1), np.nan, 0, 0, 4, cid)
                    busy = rng.random(n) < 0.6
                    R.add(ts[~busy] + 0.02, src, u, fcs[~busy], -1, 0, np.where(fcs[~busy] == 3, 125, 1), 0.0, 0, 1,
                          4, cid)
                    R.add(ts[busy] + 0.02, src, u, fcs[busy], -1, 0, np.where(fcs[busy] == 3, 125, 1), np.nan, 6, 1,
                          4, cid)
        if c.get("a1_dur", 0) > 0:
            st3 = [x for x in c["stages"] if x[0] == 3]
            if st3:
                a, b = st3[0][1] - c["a1_dur"], st3[0][2]
                # A1 read bursts: on/off blocks of 30-90 s with 0 or 1-3 req/s HMI-like reads
                t = a
                while t < b:
                    blk = rng_a1.uniform(30, 90)
                    if rng_a1.random() < 0.5:
                        r = rng_a1.uniform(1, 3)
                        n = int(r * min(blk, b - t))
                        ts = np.sort(rng_a1.uniform(t, min(t + blk, b), n))
                        us = rng_a1.integers(1, 4, n)
                        fcs = rng_a1.choice([3, 4], n)
                        R.add(ts, src, us, fcs, -1, 0, 10, np.nan, 0, 0, 2, cid)
                        vv = _lookup_values(ts + 0.01, us, fcs, np.zeros(n, int), regs, config_vals)
                        R.add(ts + 0.01, src, us, fcs, -1, 0, 10, vv, 0, 1, 2, cid)
                    t += blk

    tx = R.finish()
    tx["regkey"] = regkey(tx["uid"], fc_table(tx["fc"]), tx["addr"]).astype(np.int32)

    # ---- labels per second and per Tier-1 step ---------------------------------------------------
    n_sec = int(T)
    lab_sec = np.zeros(n_sec, np.int8)
    camp_sec = np.full(n_sec, -1, np.int16)
    for c in camps:
        for s, a, b in c["stages"]:
            lab_sec[int(a):int(np.ceil(b))] = s
            camp_sec[int(a):int(np.ceil(b))] = c["cid"]
        if c.get("a1_dur", 0) > 0:
            st3 = [x for x in c["stages"] if x[0] == 3]
            if st3:
                a = int(st3[0][1] - c["a1_dur"])
                seg = lab_sec[a:int(st3[0][1])]
                seg[seg == 0] = 2
                camp_sec[a:int(st3[0][1])] = c["cid"]
    n_step = n_sec // STEP
    lab_step = lab_sec[: n_step * STEP].reshape(n_step, STEP).max(1)
    camp_step = camp_sec[: n_step * STEP].reshape(n_step, STEP).max(1)
    meta = dict(config=asdict(cfg), regimes=reg, campaigns=camps, n_sec=n_sec, n_step=n_step, step=STEP,
                telemetry=TELEMETRY)
    return dict(tx=tx, tel=tel, lab_sec=lab_sec, lab_step=lab_step, camp_step=camp_step, meta=meta)


def split_bounds(meta, unit="step"):
    """Index bounds of the splits in Tier-1 steps (or seconds)."""
    c = meta["config"]
    f = STEP if unit == "step" else 1
    T = c["n_days"] * DAY
    return dict(train=(0, int(c["train_end"] // f)), val=(int(c["train_end"] // f), int(c["val_end"] // f)),
                atk=(int(c["val_end"] // f), int(c["atk_end"] // f)), test=(int(c["atk_end"] // f), int(T // f)))


def save(ds, path):
    arrs = {f"tx_{k}": v for k, v in ds["tx"].items()}
    arrs.update({f"tel_{k}": v.astype(np.float32) for k, v in ds["tel"].items()})
    arrs.update(lab_sec=ds["lab_sec"], lab_step=ds["lab_step"], camp_step=ds["camp_step"])
    np.savez_compressed(path, **arrs, meta=np.array(json.dumps(ds["meta"], default=float)))


def load(path):
    z = np.load(path, allow_pickle=False)
    tx = {k[3:]: z[k] for k in z.files if k.startswith("tx_")}
    tel = {k[4:]: z[k] for k in z.files if k.startswith("tel_")}
    meta = json.loads(str(z["meta"]))
    return dict(tx=tx, tel=tel, lab_sec=z["lab_sec"], lab_step=z["lab_step"], camp_step=z["camp_step"], meta=meta)


def get_dataset(seed, a1=False, cache_dir=None, n_days=5.0, r4=False):
    """Generate (or load from cache) the dataset for a seed (r4: sealed stress test R4, final seeds only)."""
    from pathlib import Path
    cache_dir = Path(cache_dir) if cache_dir else Path(__file__).resolve().parents[1] / "data"
    tag = f"testbed_s{seed}{'_a1' if a1 else ''}{'_r4' if r4 else ''}.npz"
    p = cache_dir / tag
    if p.exists():
        return load(p)
    cfg = TestbedConfig(seed=seed if not a1 else seed, n_days=n_days, a1_injection=a1, r4=r4)
    ds = generate(cfg)
    import os
    tmp = p.with_name(p.stem + f".tmp{os.getpid()}.npz")
    save(ds, tmp)
    os.replace(tmp, p)                     # atomic: concurrent experiment scripts never see a partial file
    return load(p)
