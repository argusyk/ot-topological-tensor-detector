"""Generate the synthetic testbed datasets (deterministic; nothing is downloaded).

  python tools/make_testbed.py                        # seeds 0-7, standard datasets -> data/testbed_s<seed>.npz
  python tools/make_testbed.py --seeds 3 4 5 6 7 --r4 # sealed stress test R4 -> data/testbed_s<seed>_r4.npz
  python tools/make_testbed.py --seeds 0 1 2 --a1     # A1 volatility-injection variant (E6) -> testbed_s<seed>_a1.npz
  python tools/make_testbed.py --seeds 0 --out DIR    # write to another folder

Existing files are loaded, not regenerated. The experiment scripts call the same functions
(testbed.get_dataset / testbed_r4.get_dataset) and generate a missing dataset on first use.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--r4", action="store_true", help="R4 datasets (src/testbed_r4.py); final seeds 3-7 only")
    g.add_argument("--a1", action="store_true", help="A1 injection variant used by E6")
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.r4:
        import testbed_r4 as tb
    else:
        import testbed as tb
    for s in a.seeds:
        t0 = time.time()
        if a.r4:
            tb.get_dataset(s, cache_dir=a.out, r4=True)
            name = f"testbed_s{s}_r4.npz"
        else:
            tb.get_dataset(s, a1=a.a1, cache_dir=a.out)
            name = f"testbed_s{s}{'_a1' if a.a1 else ''}.npz"
        p = a.out / name
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        print(f"{name}: {p.stat().st_size / 1e6:.1f} MB, sha256 {h}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
