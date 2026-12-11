"""Readers for public ICS datasets (no download is performed here).

* HAI (HIL-based Augmented ICS security dataset, https://github.com/icsdataset/hai): CSV files with a
  timestamp column and process tags at 1 Hz; labels either as columns (`attack`, `attack_P1`..`attack_P3`,
  `Attack`; HAI 20.07-22.04) or in a separate label file (`timestamp,label`; HAI 23.05 test files).
  -> Tier-1 multivariate stream (telemetry only; Tier 2 is not applicable: no network traffic).
* Mississippi State University "gas pipeline" Modbus dataset (Morris & Gao, 2014), ARFF with attributes
  address, function, length, setpoint, gain, reset rate, deadband, cycle time, rate, system mode, control
  scheme, pump, solenoid, pressure measurement, crc rate, command response, time, binary result,
  categorized result, specific result.  -> transaction records in the testbed schema (Tier 2 tokens).
  The schema is taken from the dataset documentation as we know it; VERIFY against the real file before use
  (the reader is name-tolerant: lower-case, spaces/underscores ignored).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------------- HAI
_TIME_CANDIDATES = ("timestamp", "time", "datetime", "date_time")


def _find_time_col(cols):
    low = {c.lower().strip(): c for c in cols}
    for k in _TIME_CANDIDATES:
        if k in low:
            return low[k]
    raise ValueError("no timestamp column found")


def _label_cols(cols):
    return [c for c in cols if re.fullmatch(r"(attack(_p\d+)?|label)", c.lower().strip())]


def load_hai_csv(path, label_path=None):
    """Read one HAI CSV.  Returns dict(t: datetime64[ns] array, X: float32 (n, d), tags: list, y: int8 or None).
    Label precedence: separate label file (timestamp,label) > 'attack'/'label' column > None.
    Sub-process label columns (attack_P1..P3) are OR-ed into y when no global column exists."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    tcol = _find_time_col(df.columns)
    lcols = _label_cols(df.columns)
    tags = [c for c in df.columns if c != tcol and c not in lcols]
    t = pd.to_datetime(df[tcol].astype(str).str.strip()).values
    X = df[tags].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    y = None
    if label_path is not None:
        lab = pd.read_csv(label_path)
        lab.columns = [c.strip() for c in lab.columns]
        lt = pd.to_datetime(lab[_find_time_col(lab.columns)].astype(str).str.strip()).values
        lc = [c for c in lab.columns if c.lower() in ("label", "attack")]
        if not lc:
            raise ValueError("label file has no label/attack column")
        s = pd.Series(lab[lc[0]].to_numpy(), index=lt)
        if len(lt) == len(t) and np.all(lt == t):
            y = s.to_numpy().astype(np.int8)
        else:                                       # align by timestamp, missing -> 0
            y = s.reindex(t).fillna(0).to_numpy().astype(np.int8)
    elif lcols:
        glob = [c for c in lcols if c.lower() in ("attack", "label")]
        cols = glob if glob else lcols
        y = (df[cols].to_numpy() > 0).any(1).astype(np.int8)
    return dict(t=t, X=X, tags=tags, y=y)


def hai_select_tags(X_train, tags, rel_tol=1e-4):
    """Drop constant / near-constant tags on TRAIN: n_unique <= 1 or std < rel_tol * max(1, |mean|)."""
    keep = []
    for j, _ in enumerate(tags):
        x = X_train[:, j]
        x = x[np.isfinite(x)]
        if len(x) == 0:
            continue
        if np.unique(x[:: max(1, len(x) // 50000)]).size <= 1:
            continue
        if x.std() < rel_tol * max(1.0, abs(x.mean())):
            continue
        keep.append(j)
    return keep


def hai_standardise(X_train, *others, clip=20.0):
    mu = np.nanmean(X_train, 0)
    sd = np.nanstd(X_train, 0)
    sd = np.maximum(sd, np.maximum(1e-6, 1e-3 * np.abs(mu)))
    f = lambda X: np.clip(np.nan_to_num((X - mu) / sd), -clip, clip).astype(np.float32)
    return (f(X_train),) + tuple(f(X) for X in others) + ((mu, sd),)


# ----------------------------------------------------------------------------------------------- ARFF
def load_arff(path):
    """Minimal ARFF reader (numeric / nominal attributes, '?' missing, comma separated, % comments)."""
    names, types, rows, in_data = [], [], [], False
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            low = s.lower()
            if not in_data:
                if low.startswith("@attribute"):
                    m = re.match(r"@attribute\s+('([^']*)'|\"([^\"]*)\"|(\S+))\s+(.*)$", s, re.I)
                    if not m:
                        raise ValueError(f"bad attribute line: {s}")
                    name = m.group(2) or m.group(3) or m.group(4)
                    names.append(name)
                    types.append(m.group(5).strip())
                elif low.startswith("@data"):
                    in_data = True
                continue
            rows.append([v.strip().strip("'\"") for v in s.split(",")])
    df = pd.DataFrame(rows, columns=names)
    for n, ty in zip(names, types):
        if ty.lower() in ("numeric", "real", "integer") or ty.startswith("{"):
            df[n] = pd.to_numeric(df[n].replace("?", np.nan), errors="coerce")
    return df


def _norm(n):
    return re.sub(r"[\s_]+", "", n.lower())


GAS_CATEGORY_TO_STAGE = {0: 0, 7: 1, 1: 3, 2: 3, 3: 3, 4: 3, 5: 3, 6: 4}
GAS_CATEGORY_NAMES = {0: "normal", 1: "NMRI", 2: "CMRI", 3: "MSCI", 4: "MPCI", 5: "MFCI", 6: "DoS", 7: "Recon"}


def gas_pipeline_to_records(df):
    """Map gas-pipeline ARFF rows to the testbed transaction schema used by the tokenizer / Tier 2.
    command_response: 1 = command (request, dir 0), 0 = response (dir 1).  Value = setpoint for commands,
    pressure measurement for responses.  Stage from 'categorized result' (Recon->A, injections->C, DoS->D)."""
    col = {_norm(c): c for c in df.columns}
    need = ["address", "function", "length", "commandresponse", "time"]
    miss = [k for k in need if k not in col]
    if miss:
        raise ValueError(f"missing gas-pipeline attributes: {miss}")
    n = len(df)
    get = lambda k, default=np.nan: df[col[k]].to_numpy(float) if k in col else np.full(n, default)
    t = get("time")
    t = t - np.nanmin(t)
    cr = get("commandresponse", 1).astype(int)
    direction = np.where(cr == 1, 0, 1).astype(np.int8)
    val = np.where(direction == 0, get("setpoint"), get("pressuremeasurement")).astype(np.float32)
    cat = get("categorizedresult", 0)
    cat = np.nan_to_num(cat).astype(int)
    stage = np.vectorize(lambda c: GAS_CATEGORY_TO_STAGE.get(int(c), 3))(cat).astype(np.int8)
    fc = np.nan_to_num(get("function", 0)).astype(np.int16)
    uid = np.nan_to_num(get("address", 0)).astype(np.int16)
    order = np.argsort(t, kind="stable")
    rec = dict(t=t, src=np.zeros(n, np.int8), uid=uid, fc=fc, sub=np.full(n, -1, np.int16),
               addr=np.zeros(n, np.int32), qty=np.nan_to_num(get("length", 1)).astype(np.int16), val=val,
               exc=np.zeros(n, np.int8), dir=direction, stage=stage, camp=np.full(n, -1, np.int16))
    rec = {k: v[order] for k, v in rec.items()}
    from testbed import fc_table, regkey
    rec["regkey"] = regkey(rec["uid"].astype(int), fc_table(rec["fc"]), rec["addr"]).astype(np.int32)
    rec["category"] = cat[order]
    return rec


# ----------------------------------------------------------------------------------------------- fixtures
def write_fixtures(folder):
    """Tiny synthetic files that mimic the HAI CSV / label and gas-pipeline ARFF schemas (for unit tests)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    ts = pd.date_range("2022-08-04 18:00:01", periods=120, freq="s")
    tags = ["P1_FCV01D", "P1_LIT01", "P2_SIT01", "P4_ST_PT01", "P1_CONST"]
    X = np.column_stack([rng.normal(50, 1, 120), rng.normal(300, 5, 120), rng.normal(720, 2, 120),
                         rng.normal(10000, 30, 120), np.full(120, 524320.0)])
    tr = pd.DataFrame(X, columns=tags)
    tr.insert(0, "timestamp", ts.strftime("%Y-%m-%d %H:%M:%S"))
    tr.to_csv(folder / "hai_mini_train.csv", index=False)
    te = tr.copy()
    te.to_csv(folder / "hai_mini_test.csv", index=False)
    lab = pd.DataFrame({"timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                        "label": ((np.arange(120) >= 40) & (np.arange(120) < 55)).astype(int)})
    lab.to_csv(folder / "hai_mini_label.csv", index=False)
    old = tr.copy()                                     # HAI 21.03-style: attack columns inside the CSV
    old["attack"] = lab["label"]
    old["attack_P1"] = lab["label"]
    old["attack_P2"] = 0
    old["attack_P3"] = 0
    old.to_csv(folder / "hai_mini_2103style.csv", index=False)
    lines = ["% mini file mimicking the MSU gas-pipeline ARFF schema (synthetic)", "@relation gas_pipeline_mini"]
    attrs = ["address", "function", "length", "setpoint", "gain", "reset rate", "deadband", "cycle time", "rate",
             "system mode", "control scheme", "pump", "solenoid", "pressure measurement", "crc rate",
             "command response", "time"]
    lines += [f"@attribute '{a}' numeric" for a in attrs]
    lines += ["@attribute 'binary result' {0,1}", "@attribute 'categorized result' {0,1,2,3,4,5,6,7}",
              "@attribute 'specific result' numeric", "@data"]
    for i in range(40):
        cmd = i % 2 == 0
        cat = 0 if i < 24 else (7 if i < 30 else (3 if i < 36 else 6))
        row = [4, 3 if cmd else 3, 46 if cmd else 16, 20 if cmd else "?", 0.5, 0.2, 0.5, 1, 0.1, 2, 1, 0, 0,
               "?" if cmd else round(18 + rng.normal(0, 0.3), 3), 0, 1 if cmd else 0, round(1418682000 + i * 0.5, 3),
               int(cat > 0), cat, 0]
        lines.append(",".join(str(v) for v in row))
    (folder / "gas_pipeline_mini.arff").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder
