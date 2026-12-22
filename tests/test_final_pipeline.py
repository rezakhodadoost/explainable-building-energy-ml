import unittest
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from phase6_prepare import zero_flags, add_features
from phase6_final_evaluation import FEATURES, metrics, split_data, evaluate_protocol
from phase8_report import cluster_intervals, paired_interval


class FinalPipelineTests(unittest.TestCase):
    def test_long_zero_threshold_and_missing_break(self):
        values = [1, 0, 0, float("nan"), 0, 0, 0, 1, 0]
        self.assertEqual(zero_flags(values, 3).tolist(),
                         [False, False, False, False, True, True, True, False, False])

    def test_macro_mae_weights_buildings_equally(self):
        m = metrics([1, 1, 1, 10], [0, 0, 0, 0], ["a", "a", "a", "b"])
        self.assertAlmostEqual(m["MAE"], 3.25)
        self.assertAlmostEqual(m["Macro_MAE"], 5.5)

    def test_zero_only_metrics_are_defined_where_possible(self):
        m = metrics([0, 0], [1, 2], ["a", "b"])
        self.assertIsNone(m["WAPE"])
        self.assertIsNone(m["MAPE_positive"])
        self.assertEqual(m["MAPE_coverage_pct"], 0)

    def test_protocol_leakage_fails_closed(self):
        df = pd.DataFrame({"timestamp": pd.to_datetime(["2016-01-01", "2016-11-01", "2017-01-01"]),
                           "building_id": ["a", "a", "c"], "building_split": ["train", "validation", "test"],
                           "temporal_split": ["train", "validation", "test"], "hash_bucket": [1, 2, 99]})
        with self.assertRaises(AssertionError):
            split_data(df, "building")
        tr, va, te = split_data(df, "temporal")
        self.assertEqual((len(tr), len(va), len(te)), (1, 1, 1))

    def test_feature_transform_no_target_and_valid_rh(self):
        frame = pd.DataFrame({"timestamp": pd.to_datetime(["2016-01-02","2016-02-01"]),
                              "airTemperature": [20., 20.], "dewTemperature": [10., 21.],
                              "windSpeed": [1.,2.], "primaryspaceusage": ["office", None],
                              "sqm": [100., -1.]})
        d = add_features(frame)
        self.assertTrue(set(FEATURES) <= set(d.columns))
        self.assertTrue(0 < d.relative_humidity.iloc[0] < 100)
        self.assertTrue(pd.isna(d.relative_humidity.iloc[1]))
        self.assertTrue(pd.isna(d.sqm.iloc[1]))
        self.assertNotIn("electricity_kwh", FEATURES)

    def test_paired_clusters_and_reproducibility(self):
        d = pd.DataFrame({"building_id": ["a","a","b"],
                          "timestamp": pd.date_range("2017-01-01", periods=3, freq="h"),
                          "electricity_kwh": [1.,2.,3.], "predicted_kwh": [1.,2.,3.]})
        self.assertEqual(cluster_intervals(d, 10), cluster_intervals(d, 10))
        other = d.assign(predicted_kwh=0.)
        x = paired_interval(d, other, 50)
        self.assertAlmostEqual(x["selected_minus_comparator_macro_mae"], -2.25)

    def test_small_end_to_end_and_frozen_choice(self):
        rng = np.random.default_rng(42)
        rows = []
        for b in range(9):
            for split, date in [("train","2016-01-01"),("validation","2016-11-01"),("test","2017-01-01")]:
                for h in range(8):
                    rows.append({"timestamp": pd.Timestamp(date)+pd.Timedelta(hours=h),
                                 "building_id": str(b), "site_id": "site",
                                 "primaryspaceusage": "office", "sqm": 100+b,
                                 "airTemperature": 15+h, "dewTemperature": 10+h, "windSpeed": 1+h,
                                 "electricity_kwh": 10+b+h+rng.random(), "weather_available": True,
                                 "hash_bucket": h, "long_zero_24h": False,
                                 "temporal_split": split, "building_split": ["train","validation","test"][b//3]})
        data = add_features(pd.DataFrame(rows))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            evaluate_protocol(data, out, "building", ["lr"], 1, quick=True, sensitivity=False)
            self.assertTrue((out / "frozen_selection.json").exists())
            preds = pd.read_parquet(out / "selected_test_predictions.parquet")
            self.assertEqual(set(preds.building_id), {"6","7","8"})
            self.assertTrue((preds.predicted_kwh >= 0).all())


if __name__ == "__main__":
    unittest.main()
