"""Unit tests for src/loaders.py on tiny synthetic files mimicking the HAI CSV and gas-pipeline ARFF schemas.
Run (from the repository root):  python -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

import ics_tokens as IT
import loaders as LD

FIX = ROOT / "data" / "fixtures"


class TestHAI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        LD.write_fixtures(FIX)

    def test_separate_label_file(self):
        d = LD.load_hai_csv(FIX / "hai_mini_test.csv", FIX / "hai_mini_label.csv")
        self.assertEqual(d["X"].shape, (120, 5))
        self.assertEqual(len(d["t"]), 120)
        self.assertEqual(int(d["y"].sum()), 15)
        self.assertEqual(d["tags"][0], "P1_FCV01D")

    def test_label_columns_inside_csv(self):
        d = LD.load_hai_csv(FIX / "hai_mini_2103style.csv")
        self.assertEqual(d["X"].shape[1], 5)          # attack columns are not tags
        self.assertEqual(int(d["y"].sum()), 15)

    def test_no_labels(self):
        d = LD.load_hai_csv(FIX / "hai_mini_train.csv")
        self.assertIsNone(d["y"])

    def test_misaligned_label_file(self):
        import pandas as pd
        lab = pd.read_csv(FIX / "hai_mini_label.csv").iloc[10:]       # missing first 10 timestamps
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "lab.csv"
            lab.to_csv(p, index=False)
            d = LD.load_hai_csv(FIX / "hai_mini_test.csv", p)
        self.assertEqual(len(d["y"]), 120)
        self.assertEqual(int(d["y"][:10].sum()), 0)
        self.assertEqual(int(d["y"].sum()), 15)

    def test_tag_selection_and_standardisation(self):
        d = LD.load_hai_csv(FIX / "hai_mini_train.csv")
        keep = LD.hai_select_tags(d["X"], d["tags"])
        self.assertNotIn(d["tags"].index("P1_CONST"), keep)
        self.assertEqual(len(keep), 4)
        Xtr, Xte, (mu, sd) = LD.hai_standardise(d["X"][:, keep], d["X"][:, keep])
        self.assertTrue(np.allclose(Xtr.mean(0), 0, atol=1e-4))
        self.assertTrue(np.all(np.abs(Xte) <= 20))


class TestGasPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        LD.write_fixtures(FIX)

    def test_arff_parse(self):
        df = LD.load_arff(FIX / "gas_pipeline_mini.arff")
        self.assertEqual(df.shape, (40, 20))
        self.assertIn("command response", df.columns)
        self.assertTrue(np.isnan(df["setpoint"].iloc[1]))          # '?' -> NaN

    def test_records_and_tokens(self):
        rec = LD.gas_pipeline_to_records(LD.load_arff(FIX / "gas_pipeline_mini.arff"))
        self.assertEqual(len(rec["t"]), 40)
        self.assertTrue(np.all(np.diff(rec["t"]) >= 0))
        self.assertEqual(set(np.unique(rec["dir"])), {0, 1})
        self.assertEqual(set(np.unique(rec["stage"])), {0, 1, 3, 4})       # normal, recon, MSCI, DoS
        tokz = IT.Tokenizer().fit(rec, rec["stage"] == 0)
        tok = tokz.transform(rec)
        self.assertEqual(tok.shape, (40, len(IT.FIELDS)))
        self.assertTrue(np.all((tok >= 0) & (tok < IT.V)))

    def test_missing_attribute_raises(self):
        import pandas as pd
        with self.assertRaises(ValueError):
            LD.gas_pipeline_to_records(pd.DataFrame({"address": [1], "function": [3]}))


class TestRealHAIIfPresent(unittest.TestCase):
    """Schema check on the real HAI 23.05 files if they are on disk (read-only, first rows only)."""

    def test_header(self):
        p = Path(os.environ.get("D2_HAI_DIR", ROOT / "data" / "raw_hai_23.05")) / "hai-test1.csv"
        if not p.exists():
            self.skipTest("HAI 23.05 not present")
        import pandas as pd
        df = pd.read_csv(p, nrows=5)
        self.assertEqual(df.columns[0], "timestamp")
        self.assertEqual(df.shape[1], 87)


if __name__ == "__main__":
    unittest.main()
