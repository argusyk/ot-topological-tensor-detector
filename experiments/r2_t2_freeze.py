"""Freeze the T2 part of results/FROZEN_CONFIG.json from the R2 selection (results/r2_t2.json).

Writes/merges the section "T2" (the T1 section, if present, is left untouched): original (E3) configuration,
refined configuration chosen by the pre-registered R2 rule, the selection rules and grids, the certificate
settings, and a SHA-256 hash of the T2 code (src/*.py used by Tier 2 and experiments/r*_t2*.py).
Run: python experiments/r2_t2_freeze.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d2common as C

import r1_t2_analyse as RA

T2_FILES = ["src/campaign.py", "src/tier2.py", "src/pipeline.py", "src/adversarial.py", "src/testbed.py",
            "src/ics_tokens.py", "src/evalmetrics.py", "src/d2common.py", "experiments/r1_t2_fit.py",
            "experiments/r1_t2_analyse.py", "experiments/r1_t2_cert.py", "experiments/r2_t2_fit.py",
            "experiments/r2_t2_analyse.py", "experiments/r2_t2_threat_export.py", "experiments/r3_t2_final.py",
            "experiments/r3_t2_latency.py", "experiments/r2_t2_freeze.py"]


def code_hash(files):
    h = hashlib.sha256()
    per = {}
    for f in files:
        b = (C.ROOT / f).read_bytes()
        per[f] = hashlib.sha256(b).hexdigest()
        h.update(f.encode() + b"\0" + b)
    return h.hexdigest(), per


def main():
    r2 = C.load_json(C.RESULTS / "r2_t2.json")
    ch = r2["chosen"]
    fv, fam = ch["key"].split("/")
    feat = {"base": (None, False), "R4": (4, False), "poll": (None, True), "poll2": (None, True),
            "poll2_R4": (4, True)}[fv]
    cascade = dict(family=fam, **ch["params"])
    if fam in ("kca", "kcb", "kcc"):
        cascade.setdefault("q_hi", 90)
    total, per = code_hash(T2_FILES)
    t2 = dict(
        frozen_on=__import__("datetime").datetime.now().isoformat(timespec="seconds"),
        original=dict(description="E3 two-tier: original O4 meta Tier 1; Tier-2 full features with CP rank R* from "
                                  "the O5 criterion (J = relerr + 0.1*penalty, c = 1); HGB; gate = Tier-1 window score > "
                                  "q90 of validation; decision = argmax", cascade=dict(family="base", q_hi=90)),
        refined=dict(feature_set=fv, rank=feat[0] or "R* (O5 criterion)", poll=feat[1],
                     poll_version=2 if fv.startswith("poll2") else (1 if fv == "poll" else None), cascade=cascade,
                     loco_f1=ch["loco_f1"]),
        selection=dict(rule_r2=r2["rule"], rule_r1=dict(fpr_loco=RA.FPR_MAX, fpr_val=RA.FPR_MAX),
                       grids=RA.GRIDS, data="LOCO on the attack-train day + validation day of seeds 0-2"),
        certificate=dict(method="PointGuard-style subsampling (Liu, Jia & Gong, CVPR 2021, Cor. 2), insertions",
                         k_grid=[16, 64, 256], n_mc=1000, alpha=0.001, base="HGB on token histogram of k records"),
        final=dict(seeds=[3, 4, 5, 6, 7], script="experiments/r3_t2_final.py",
                   comparisons=["refined_t2 vs original", "refined_all vs original", "refined_all vs refined_t2"],
                   ci="paired bootstrap 95 % over seeds (window metrics) and campaigns (detection, delay)"),
        code_sha256=total, code_files=per)
    if isinstance(t2["refined"]["rank"], str):
        t2["refined"]["rank"] = None
    p = C.RESULTS / "FROZEN_CONFIG.json"
    if "--provisional" in sys.argv:                      # code check of the final scripts before the real freeze
        p = C.CACHE / "t2_config_provisional.json"
    cfg = C.load_json(p) if p.exists() else {}
    cfg["T2"] = t2
    C.save_json(cfg, p)
    C.log(f"T2 frozen: {fv}/{fam} {ch['params']}  code sha256 {total[:16]}...")


if __name__ == "__main__":
    main()
