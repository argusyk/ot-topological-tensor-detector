"""Tokenisation of Modbus/TCP transaction records (ICS analogue of the HTTP tokens of O5).

Each transaction record is mapped to one token per field:
  uid, fc(+sub-function), start-address bucket, quantity bucket, value bucket (per-register quantiles
  fitted on benign TRAIN data), direction, exception code, source role (hmi/eng/unknown).
Temporal edges are built later (tier2) between consecutive records for the fields uid, fc, addr.
"""
from __future__ import annotations

import numpy as np

FIELDS = ["uid", "fc", "addr", "qty", "val", "dir", "exc", "src"]
TEMPORAL_FIELDS = ["uid", "fc", "addr"]

_UID = ["uid:1", "uid:2", "uid:3", "uid:0", "uid:other"]
_FC = ["fc:1", "fc:2", "fc:3", "fc:4", "fc:5", "fc:6", "fc:15", "fc:16", "fc:8/0", "fc:8/4", "fc:8/x",
       "fc:43/14", "fc:43/x", "fc:other"]
_ADDR_EDGES = np.array([8, 16, 32, 64, 128, 256, 1024])
_ADDR = ["a:0-7", "a:8-15", "a:16-31", "a:32-63", "a:64-127", "a:128-255", "a:256-1023", "a:1024+"]
_QTY = ["q:1", "q:2-10", "q:11-50", "q:51+"]
_VAL = ["val:none", "val:q0", "val:q1", "val:q2", "val:q3", "val:q4", "val:lo", "val:hi", "val:unk"]
_DIR = ["dir:req", "dir:resp"]
_EXC_CODES = [0, 1, 2, 3, 4, 6, 11]
_EXC = ["exc:none", "exc:01", "exc:02", "exc:03", "exc:04", "exc:06", "exc:0B", "exc:other"]
_SRC = ["src:hmi", "src:eng", "src:unknown"]
FIELD_TOKENS = dict(uid=_UID, fc=_FC, addr=_ADDR, qty=_QTY, val=_VAL, dir=_DIR, exc=_EXC, src=_SRC)
VOCAB = [tok for f in FIELDS for tok in FIELD_TOKENS[f]]
V = len(VOCAB)
OFFSET = {}
_o = 0
for _f in FIELDS:
    OFFSET[_f] = _o
    _o += len(FIELD_TOKENS[_f])
SRC_TOKEN_IDS = list(range(OFFSET["src"], OFFSET["src"] + len(_SRC)))

FC_GROUPS = ["read_bits", "read_holding", "read_input", "write_single", "write_multi", "diag", "dev_id", "other"]
F = len(FC_GROUPS)


def fc_group(fc):
    fc = np.asarray(fc)
    return np.select([np.isin(fc, (1, 2)), fc == 3, fc == 4, np.isin(fc, (5, 6)), np.isin(fc, (15, 16)),
                      fc == 8, fc == 43], [0, 1, 2, 3, 4, 5, 6], 7).astype(np.int8)


class Tokenizer:
    """Fits per-register value quantiles on benign training records; maps records to token ids."""

    def __init__(self, n_q: int = 5, margin: float = 0.05):
        self.n_q = n_q
        self.margin = margin
        self.edges = {}     # regkey -> (inner edges, lo, hi)

    def fit(self, tx, mask):
        val, rk = tx["val"][mask], tx["regkey"][mask]
        ok = np.isfinite(val)
        val, rk = val[ok], rk[ok]
        order = np.argsort(rk, kind="stable")
        val, rk = val[order], rk[order]
        keys, starts = np.unique(rk, return_index=True)
        ends = np.r_[starts[1:], len(rk)]
        for k, a, b in zip(keys, starts, ends):
            v = val[a:b].astype(float)
            if len(v) > 20000:
                v = v[:: len(v) // 20000 + 1]
            qs = np.quantile(v, np.linspace(0, 1, self.n_q + 1)[1:-1])
            lo, hi = v.min(), v.max()
            pad = self.margin * max(hi - lo, 1e-6 + 0.05 * abs(hi))
            self.edges[int(k)] = (qs, lo - pad, hi + pad)
        return self

    def value_tokens(self, tx):
        val, rk = tx["val"], tx["regkey"]
        out = np.full(len(val), 8, np.int16)          # val:unk
        out[~np.isfinite(val)] = 0                    # val:none
        fin = np.isfinite(val)
        for k, (qs, lo, hi) in self.edges.items():
            m = fin & (rk == k)
            if not m.any():
                continue
            v = val[m]
            b = 1 + np.searchsorted(qs, v, side="right")        # 1..n_q
            b = np.where(v < lo, 6, np.where(v > hi, 7, b))
            out[m] = b
        return out

    def transform(self, tx):
        """Return (n, 8) int16 token-id matrix in the global vocabulary."""
        n = len(tx["t"])
        uid = tx["uid"].astype(int)
        t_uid = np.select([uid == 1, uid == 2, uid == 3, uid == 0], [0, 1, 2, 3], 4)
        fc, sub = tx["fc"].astype(int), tx["sub"].astype(int)
        t_fc = np.select([fc == 1, fc == 2, fc == 3, fc == 4, fc == 5, fc == 6, fc == 15, fc == 16,
                          (fc == 8) & (sub == 0), (fc == 8) & (sub == 4), fc == 8,
                          (fc == 43) & (sub == 14), fc == 43], list(range(13)), 13)
        t_addr = np.searchsorted(_ADDR_EDGES, tx["addr"], side="right")
        q = tx["qty"].astype(int)
        t_qty = np.select([q <= 1, q <= 10, q <= 50], [0, 1, 2], 3)
        t_val = self.value_tokens(tx)
        t_dir = tx["dir"].astype(int)
        exc = tx["exc"].astype(int)
        t_exc = np.full(n, 7)
        for i, c in enumerate(_EXC_CODES):
            t_exc[exc == c] = i
        t_src = tx["src"].astype(int)
        cols = dict(uid=t_uid, fc=t_fc, addr=t_addr, qty=t_qty, val=t_val, dir=t_dir, exc=t_exc, src=t_src)
        return np.stack([cols[f] + OFFSET[f] for f in FIELDS], 1).astype(np.int16)

    def state(self):
        return {str(k): [list(map(float, v[0])), float(v[1]), float(v[2])] for k, v in self.edges.items()}
