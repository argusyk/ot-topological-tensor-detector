"""Verify the hash commitments of the evaluation protocol.

Checks, against the values recorded before the corresponding runs:
  1. every code file listed in results/FROZEN_CONFIG.json
       T2.code_files (+ the combined T2.code_sha256), T2.technical_failure_policy.code_sha256, T1.code_hashes;
  2. the protocol addenda: scripts written after the freeze, whose sha256 was logged in results/ROUNDS_T1.md or
     results/ROUNDS_T2.md before their first run, and the sealed R4 specification committed in ROUNDS_PLAN.md
     (each recorded hash must also appear verbatim in the log that registered it);
  3. that src/testbed_r4.py is src/testbed.py patched by protocol/apply_r4.py (apart from its one-line banner).
Trained model files listed in FROZEN_CONFIG.json (results/cache/...) and the R4 datasets listed in
protocol/IMPLEMENTATION.md are not distributed; they are checked only if present.

Run (from any folder):  python tools/verify_hashes.py
Exit code 0 = every distributed file matches.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Post-freeze scripts and the sealed specification: (file, sha256, log that registered the hash).
ADDENDA = [
    ("protocol/R4_spec.md", "d5b8b093a3ecb0485ca2a5c708d2d3ca2231f9d56847838fa3b49c751e9806d3", "ROUNDS_PLAN.md"),
    ("experiments/r3_hai_iforest.py", "6423e24c08993361c98dce933066c6099b0a8f6df1f024b14230624535dfa469", "results/ROUNDS_T1.md"),
    ("experiments/r4_tier1.py", "93ffb6d2e43359ffeabae136d62ec8d4ac54839560c22b4e4ecb99c6edc1b30c", "results/ROUNDS_T1.md"),
    ("experiments/r3_t2_alignment.py", "243ce521805f887982ede0077ef8681b20c8faeaa63fff33a0c6326f602a743e", "results/ROUNDS_T2.md"),
    ("experiments/r3_t2_aggregate_runner.py", "161b04105e5885a8cea2e404e267c8015a4f2abc16e3423c21ea75530a74f82c", "results/ROUNDS_T2.md"),
    ("experiments/r4_t2.py", "a77509eac2219a648536ddb339ac8c48903c9cc6e4d4691a295cf6160738358a", "results/ROUNDS_T2.md"),
    ("experiments/r4_t2_analyse.py", "e0daf162f4b75268837f138f97b51b203b0a9cba7e189d584fe7526cda114f91", "results/ROUNDS_T2.md"),
    ("experiments/r3_t2_latency_refined_all.py", "77696804841d145ca4c75795085b3f874708406b70259a9e59f51baa80d744dd", "results/ROUNDS_T2.md"),
    ("experiments/r4_t2_polling_diag.py", "c98b39dba5eb8a6c1a966215d720c280a2e9aa458329f3cb5eb4c8ff679453ae", "results/ROUNDS_T2.md"),
    ("experiments/r3_t2_ablation_posthoc.py", "0f2fb4b53ab31b4f59b48d6fb4d77bc8039df42a43525cdec162f3b5d6b8e6dc", "results/ROUNDS_T2.md"),
    ("experiments/r3_t2_ablation_single_posthoc.py", "b437def007ecb4f1ceb8cd6651ff659291edac85c92c8ea1f018fdf0e88e508c", "results/ROUNDS_T2.md"),
]
# Earlier hashes of two scripts, replaced by a logged fix before the run that produced the reported results.
SUPERSEDED = {
    "experiments/r4_tier1.py": "836de800e84e9e306573fd820124bca8e365f8e425d0e1557f14bd3bd8a5aab2",
    "experiments/r3_t2_ablation_single_posthoc.py": "6360b8656062a4dac1fec19d111e358019cb8191d9f10d9be98b53e3d9d3719d",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Report:
    def __init__(self):
        self.n_ok = self.n_bad = self.n_absent = 0

    def check(self, label: str, rel: str, expected: str, required: bool = True):
        p = ROOT / rel
        if not p.exists():
            if required:
                self.n_bad += 1
                print(f"  MISSING   {rel}  [{label}]")
            else:
                self.n_absent += 1
            return
        got = sha256_file(p)
        if got == expected:
            self.n_ok += 1
            print(f"  ok        {rel}  [{label}]")
        else:
            self.n_bad += 1
            print(f"  MISMATCH  {rel}  [{label}]\n            expected {expected}\n            got      {got}")

    def flag(self, ok: bool, msg: str):
        if ok:
            self.n_ok += 1
            print(f"  ok        {msg}")
        else:
            self.n_bad += 1
            print(f"  FAILED    {msg}")


def check_testbed_r4(rep: Report):
    """src/testbed_r4.py == protocol/apply_r4.py applied to src/testbed.py (line endings normalised, banner removed)."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "testbed.py"
        shutil.copyfile(ROOT / "src" / "testbed.py", tmp)
        r = subprocess.run([sys.executable, str(ROOT / "protocol" / "apply_r4.py"), str(tmp)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            rep.flag(False, f"protocol/apply_r4.py failed on src/testbed.py: {r.stderr.strip()[-300:]}")
            return
        patched = tmp.read_bytes().replace(b"\r\n", b"\n")
    r4 = (ROOT / "src" / "testbed_r4.py").read_bytes().replace(b"\r\n", b"\n")
    banner = r4.startswith(b'"""[R4 VARIANT')
    if banner:
        r4 = b'"""' + r4.split(b"\n", 1)[1]
    rep.flag(banner and r4 == patched,
             "src/testbed_r4.py = protocol/apply_r4.py applied to src/testbed.py (apart from the banner line)")


def main():
    cfg = json.loads((ROOT / "results" / "FROZEN_CONFIG.json").read_text(encoding="utf-8"))
    rep = Report()

    print("1. Frozen code (results/FROZEN_CONFIG.json)")
    t2 = cfg["T2"]
    for rel, h in t2["code_files"].items():
        rep.check("T2.code_files", rel, h)
    tot = hashlib.sha256()                                   # as in experiments/r2_t2_freeze.py: code_hash()
    for rel in t2["code_files"]:
        tot.update(rel.encode() + b"\0" + (ROOT / rel).read_bytes() if (ROOT / rel).exists() else b"")
    rep.flag(tot.hexdigest() == t2["code_sha256"], f"T2.code_sha256 (combined over {len(t2['code_files'])} files) "
                                                   f"= {t2['code_sha256'][:16]}...")
    for rel, h in t2["technical_failure_policy"]["code_sha256"].items():
        rep.check("T2.technical_failure_policy", rel, h)
    for rel, h in cfg["T1"]["code_hashes"].items():
        rep.check("T1.code_hashes", rel, h)

    print("2. Protocol addenda (hashes logged before the first run)")
    for rel, h, log in ADDENDA:
        rep.check(f"logged in {log}", rel, h)
        rep.flag(h in (ROOT / log).read_text(encoding="utf-8"), f"   hash of {rel} appears verbatim in {log}")
    for rel, h in SUPERSEDED.items():
        print(f"  note      {rel}: earlier logged hash {h[:16]}... was superseded by a logged fix before the reported run")

    print("3. R4 generator")
    check_testbed_r4(rep)

    print("4. Not distributed (checked only if present)")
    models = dict(cfg["T1"].get("hai_model_hashes", {}))
    models.update(cfg.get("T1_hai_models", {}).get("hashes", {}))
    n0 = rep.n_absent
    for rel, h in models.items():
        rep.check("trained HAI model", rel, h, required=False)
    impl = (ROOT / "protocol" / "IMPLEMENTATION.md").read_text(encoding="utf-8")
    for seed, h in re.findall(r"^\| (\d) \|.*`([0-9a-f]{64})` \|$", impl, flags=re.M):
        rep.check("R4 dataset, protocol/IMPLEMENTATION.md", f"data/testbed_s{seed}_r4.npz", h, required=False)
    print(f"  {rep.n_absent - n0} listed artefact(s) not present (trained models, R4 datasets)")

    print(f"\nResult: {rep.n_ok} checks passed, {rep.n_bad} failed.")
    sys.exit(0 if rep.n_bad == 0 else 1)


if __name__ == "__main__":
    main()
