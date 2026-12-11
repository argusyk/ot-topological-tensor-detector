"""Runner for the FROZEN aggregate of experiments/r3_t2_final.py (DEVIATIONS "T2 technical: undefined metric
serialised as null").

A metric that is undefined for a seed is stored as JSON null: recall_campaigns_without_A of seed 5, which has no
campaign without stage A.  The frozen aggregate() means missing values to be NaN (`.get(k, np.nan)`), but an explicit
null reaches np.isfinite(None) and raises TypeError.  This runner imports the frozen module unchanged and wraps the
JSON loading at run time: in the per-seed result files results/r3_t2_s<seed>.json only, a top-level metric value of a
variant that is null becomes NaN.  Nothing else is touched.  Then it calls the frozen aggregate().
Neutrality check (--check, writes nothing to r3_t2.json): the frozen aggregate() is run on (a) the NaN input, (b) input
with the null keys deleted, (c) input with the null values replaced by an arbitrary finite sentinel; every output number
of (a) is compared with (b) and (c).
Run:  python experiments/r3_t2_aggregate_runner.py [--check]
"""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C

import numpy as np

import r3_t2_final as R3

_load, _save = C.load_json, C.save_json
SEED_FILE = re.compile(r"r3_t2_s\d+\.json$")
MODE = {"mode": "nan", "mapped": []}


def _fix(obj, path):
    for name, v in obj.get("variants", {}).items():
        for k in [k for k, x in v.items() if x is None]:
            MODE["mapped"].append(dict(file=Path(path).name, variant=name, key=k))
            if MODE["mode"] == "nan":
                v[k] = float("nan")
            elif MODE["mode"] == "delete":
                del v[k]
            else:
                v[k] = 0.123456
    return obj


def load_json(path):
    obj = _load(path)
    return _fix(obj, path) if SEED_FILE.search(str(path)) else obj


C.load_json = load_json


def run(mode, capture):
    MODE["mode"], MODE["mapped"] = mode, []
    out = {}
    if capture:
        C.save_json = lambda obj, path: out.update(obj=copy.deepcopy(obj), path=str(path))
    try:
        R3.aggregate(R3.FINAL_SEEDS)
        err = None
    except Exception as ex:                                   # reported, not hidden
        err = repr(ex)
    finally:
        C.save_json = _save
    return out.get("obj"), err, list(MODE["mapped"])


def flat(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            if k != "env":
                yield from flat(v, f"{p}/{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from flat(v, f"{p}[{i}]")
    else:
        yield p, o


def same(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return (np.isnan(a) and np.isnan(b)) or a == b
    return a == b


def compare(a, b):
    fa, fb = dict(flat(a)), dict(flat(b))
    diff = sorted(k for k in set(fa) | set(fb) if k not in fa or k not in fb or not same(fa[k], fb[k]))
    return diff


def main():
    if "--check" not in sys.argv:
        obj, err, mapped = run("nan", capture=False)
        if err:
            raise SystemExit(err)
        C.log(f"frozen aggregate written (null -> NaN for {len(mapped)} values: "
              f"{sorted({(m['file'], m['key']) for m in mapped})})")
        return
    a, ea, mapped = run("nan", capture=True)
    b, eb, _ = run("delete", capture=True)
    c, ec, _ = run("sentinel", capture=True)
    res = dict(mapped=mapped, nan_run_error=ea, delete_run_error=eb, sentinel_run_error=ec)
    if b is not None:
        res["diff_nan_vs_delete"] = compare(a, b)
    if c is not None:
        d = compare(a, c)
        res["diff_nan_vs_sentinel_n"] = len(d)
        res["diff_nan_vs_sentinel_outside_metric"] = [k for k in d if "recall_campaigns_without_A" not in k]
    # n behind the affected metric
    per = {s: _load(C.RESULTS / f"r3_t2_s{s}.json") for s in R3.FINAL_SEEDS}
    res["n_seeds_with_metric"] = {n: sum(per[s]["variants"][n].get("recall_campaigns_without_A") is not None
                                         for s in per) for n in per[R3.FINAL_SEEDS[0]]["variants"]}
    C.save_json(res, C.RESULTS / "r3_t2_aggregate_check.json")
    print(json.dumps({k: (v if not isinstance(v, list) or len(v) < 12 else f"{len(v)} entries") for k, v in res.items()},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
