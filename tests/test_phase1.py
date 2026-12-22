"""Offline smoke tests for the Phase 1 audit. Fixtures are not research data."""
import hashlib
import tempfile
import unittest
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase1 import audit, verify


class Phase1Tests(unittest.TestCase):
    def test_hash_verification(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "sample.csv"
            file.write_bytes(b"sample")
            item = {"size": 6, "sha256": hashlib.sha256(b"sample").hexdigest()}
            self.assertTrue(verify(file, item))
            file.write_bytes(b"altered")
            self.assertFalse(verify(file, item))

    def test_audit_preserves_zero_and_negative_readings(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for directory in ("metadata", "weather", "meters/raw"):
                (root / "data" / directory).mkdir(parents=True)
            pd.DataFrame({
                "building_id": ["A", "B"], "site_id": ["S", "S"],
                "primaryspaceusage": ["Office", "Education"], "sqm": [100, 200]
            }).to_csv(root / "data/metadata/metadata.csv", index=False)
            timestamps = pd.date_range("2017-01-01", periods=4, freq="h")
            pd.DataFrame({"timestamp": timestamps, "site_id": "S",
                          "airTemperature": 20, "dewTemperature": 10
                          }).to_csv(root / "data/weather/weather.csv", index=False)
            pd.DataFrame({"timestamp": timestamps, "A": [0, 1, -1, None],
                          "B": [2, 2, 2, 2]
                          }).to_csv(root / "data/meters/raw/electricity.csv", index=False)
            summary = audit(root, root / "results", enforce_manifest=False)
            stats = summary["meters"]["electricity"]
            self.assertEqual(stats["zero"], 1)
            self.assertEqual(stats["negative"], 1)
            self.assertEqual(stats["missing"], 1)
            self.assertFalse(summary["source_verified"])
            self.assertTrue((root / "results/fig_building_use.png").exists())


if __name__ == "__main__":
    unittest.main()
