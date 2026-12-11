"""E7 - Real-data readiness: loaders for HAI CSV and the gas-pipeline ARFF + unit tests on tiny synthetic
fixture files (data/fixtures/).  No download.  Output: results/e7_tests.txt, results/e7_loaders.json."""
from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
import d2common as C


def main():
    import test_loaders
    buf = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_loaders)
    r = unittest.TextTestRunner(stream=buf, verbosity=2).run(suite)
    txt = buf.getvalue()
    (C.RESULTS / "e7_tests.txt").write_text(txt, encoding="utf-8")
    print(txt)
    C.save_json(dict(tests_run=r.testsRun, failures=len(r.failures), errors=len(r.errors),
                     skipped=len(r.skipped), ok=r.wasSuccessful(),
                     fixtures=sorted(p.name for p in (ROOT / "data" / "fixtures").iterdir())),
                C.RESULTS / "e7_loaders.json")


if __name__ == "__main__":
    main()
