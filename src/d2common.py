"""Shared helpers for the D2 experiments: paths, thread limits, seeding, JSON I/O, timing.

Import this module FIRST in every experiment script (it sets OMP/MKL thread limits before
numpy/torch are imported when called via ``setup_threads``).
"""
from __future__ import annotations

import json
import os
import platform
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # .../D2_ot_detector
SRC = ROOT / "src"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CACHE = RESULTS / "cache"
FIGURES = ROOT / "figures"
for _p in (DATA, RESULTS, CACHE, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)


def setup_threads(n: int = 2) -> None:
    """Limit BLAS/OpenMP/torch threads (default 2; override with the D2_THREADS environment variable)."""
    n = int(os.environ.get("D2_THREADS", n))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(n)
    try:
        import torch
        torch.set_num_threads(n)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def seed_all(seed: int) -> None:
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass


def to_jsonable(o):
    import numpy as np
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float):
        return None if o != o else o
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    return o


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def env_info() -> dict:
    import numpy as np
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor(), "numpy": np.__version__}
    for mod in ("torch", "scipy", "sklearn", "tensorly", "ripser", "pandas", "matplotlib"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:
            info[mod] = None
    try:
        import torch
        info["torch_threads"] = torch.get_num_threads()
    except Exception:
        pass
    info["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS")
    return info


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def lap(self) -> float:
        t = time.perf_counter()
        dt = t - self.t0
        self.t0 = t
        return dt


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def mean_std(vals):
    import numpy as np
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
