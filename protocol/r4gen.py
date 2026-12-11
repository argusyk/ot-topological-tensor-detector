import sys, json, hashlib, numpy as np
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
from src import testbed as tb, testbed_r4 as t4m
out = {}
for s in (3, 4, 5, 6, 7):
    std = tb.load(root / "data" / f"testbed_s{s}.npz")
    # standard regenerated with the R4 module (r4=False) must equal the cached standard file
    a = t4m.generate(t4m.TestbedConfig(seed=s))
    same_std = all(np.array_equal(a["tx"][k], std["tx"][k], equal_nan=True) for k in std["tx"])
    r = t4m.get_dataset(s, r4=True)
    t4 = r["meta"]["regimes"]["r4"]
    ta, tr = std["tx"]["t"], r["tx"]["t"]
    pre = all(np.array_equal(std["tx"][k][ta < t4], r["tx"][k][tr < t4], equal_nan=True) for k in std["tx"])
    lab = np.array_equal(std["lab_step"], r["lab_step"])
    aa, bb = std["tx"]["stage"] > 0, r["tx"]["stage"] > 0
    diff = {k: int((~((std["tx"][k][aa] == r["tx"][k][bb]) | (np.isnan(std["tx"][k][aa].astype(float)) & np.isnan(r["tx"][k][bb].astype(float))))).sum()) for k in std["tx"]}
    diff = {k: v for k, v in diff.items() if v}
    n_add = int((tr >= t4).sum() - (ta >= t4).sum())
    out[s] = dict(t4_h=t4 / 3600, std_regen_identical=same_std, pre_t4_identical=pre, labels_identical=lab,
                  attack_record_diffs=diff, extra_records_after_t4=n_add,
                  sha256=hashlib.sha256((root / "data" / f"testbed_s{s}_r4.npz").read_bytes()).hexdigest())
    print(s, out[s], flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
