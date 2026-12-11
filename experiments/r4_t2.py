"""Sealed benign stress test R4 (coordinator; spec committed before any R2 result): EVALUATION ONLY of the frozen
track-T2 pipelines on the R4 variant of the final testbed seeds 3-7.

R4 (from t4 = 102.5 h to the end of the test period, all benign and labelled normal): HMI network path change
(polling jitter x4, in-cycle spacing 70 ms, response latency 10-45 ms), a new benign historian client (role hmi)
polling PLC 1 and PLC 3 with FC3 / FC4 every 10 s, and three in-range chlorine set-point writes.  Datasets
data/testbed_s<seed>_r4.npz, made by src/testbed_r4.py (a separate copy; the frozen src/testbed.py is untouched).
Before t4 every R4 dataset is identical to the standard one.

This wrapper runs the frozen experiments/r3_t2_final.py UNCHANGED through the frozen runtime wrapper
experiments/r3_t2_final_guarded.py (CP technical-failure policy), with three run-time redirections:
  * dataset loading  testbed.get_dataset(seed)  ->  testbed_r4.get_dataset(seed, r4=True);
  * Tier-1 inputs: original O4-meta stream results/cache/t1_s<seed>_r4.npz, refined Tier 1 (frozen coupling
    all_fix2) results/cache/t1r_s<seed>_r4.npz (both scored by track T1 with its frozen models);
  * outputs and feature caches -> results/r4/ and results/r4/cache/ (the standard final results are not touched).
Nothing is retrained on new data: the models are fitted, as in the frozen run, on the normal-train, validation and
attack-train days, which lie before t4 and are identical in both datasets (checked by r4_t2_analyse.py).

Run (one seed per job):   python -W ignore experiments/r4_t2.py --seed 3 --go
Code check (no pipeline): python experiments/r4_t2.py --seed 3 --dry
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import d2common as C

import numpy as np

import testbed as tb
import testbed_r4 as TR4

FINAL_SEEDS = (3, 4, 5, 6, 7)
STD_CACHE, STD_RESULTS = C.CACHE, C.RESULTS
R4_RESULTS = C.RESULTS / "r4"
R4_CACHE = R4_RESULTS / "cache"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def t1_paths(seed):
    return dict(original=STD_CACHE / f"t1_s{seed}_r4.npz", refined=STD_CACHE / f"t1r_s{seed}_r4.npz")


def get_dataset_r4(seed, a1=False, cache_dir=None, n_days=5.0):
    if a1 or cache_dir is not None or n_days != 5.0:
        raise SystemExit("R4 redirection: unexpected get_dataset arguments")
    return TR4.get_dataset(seed, r4=True)


def tier1_original_r4(seed):
    p = t1_paths(seed)["original"]
    if not p.exists():                      # never fall back to re-scoring (the frozen code would run E2)
        raise SystemExit(f"R4 Tier-1 stream {p} not found")
    z = np.load(p)
    return dict(z=z["z_meta"], w=z["w_meta"])


def frozen_hashes():
    cfg = C.load_json(STD_RESULTS / "FROZEN_CONFIG.json")["T2"]
    h = hashlib.sha256()
    for f in cfg["code_files"]:
        b = (C.ROOT / f).read_bytes()
        h.update(f.encode() + b"\0" + b)
    guard = {f: sha256(C.ROOT / f) == v for f, v in cfg["technical_failure_policy"]["code_sha256"].items()}
    return dict(frozen_code_hash_ok=h.hexdigest() == cfg["code_sha256"], guard_code_hash_ok=guard)


def provenance(seed):
    ds_p = C.DATA / f"testbed_s{seed}_r4.npz"
    return dict(seed=seed, dataset=str(ds_p.relative_to(C.ROOT)), dataset_sha256=sha256(ds_p),
                t1_streams={k: dict(path=str(p.relative_to(C.ROOT)), sha256=sha256(p)) for k, p in t1_paths(seed).items()},
                **frozen_hashes())


def install_redirections():
    R4_CACHE.mkdir(parents=True, exist_ok=True)
    C.RESULTS, C.CACHE = R4_RESULTS, R4_CACHE        # frozen modules read C.RESULTS / C.CACHE at call time
    tb.get_dataset = get_dataset_r4
    import r3_t2_final_guarded as GW                   # installs the CP guard, wraps build/extend_variant
    GW.R3.tier1_original = tier1_original_r4
    return GW


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.seed not in FINAL_SEEDS:
        raise SystemExit("R4 is defined for the final seeds 3-7 only")
    prov = provenance(a.seed)
    if not (prov["frozen_code_hash_ok"] and all(prov["guard_code_hash_ok"].values())):
        raise SystemExit(f"frozen / guard code hash mismatch: {prov}")
    GW = install_redirections()
    ds = tb.get_dataset(a.seed)
    if not ds["meta"]["config"].get("r4") or "r4" not in ds["meta"]["regimes"]:
        raise SystemExit("redirection failed: dataset is not the R4 variant")
    prov["t4_s"] = float(ds["meta"]["regimes"]["r4"])
    C.log(f"R4 seed {a.seed}: t4 = {prov['t4_s'] / 3600:.2f} h; outputs -> {C.RESULTS}; frozen hashes OK")
    if a.dry:
        z = tier1_original_r4(a.seed)
        C.log(f"  dry: dataset {len(ds['tx']['t'])} records, Tier-1 stream {len(z['z'])} steps; nothing run")
        return
    if not a.go:
        raise SystemExit("needs --go (or --dry)")
    C.save_json(prov, R4_RESULTS / f"r4_t2_provenance_s{a.seed}.json")
    sys.argv = [str(HERE / "r3_t2_final_guarded.py"), "--seed", str(a.seed), "--go",
                "--t1ref", str(STD_CACHE / "t1r_s{seed}_r4.npz"), "--config", str(STD_RESULTS / "FROZEN_CONFIG.json")]
    GW.main()


if __name__ == "__main__":
    main()
