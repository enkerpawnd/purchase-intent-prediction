# check the PIP-09 PageValues study: tuning, pairing, subgroups and test isolation

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.pagevalues_study import (
    FULL,
    LOGISTIC_SETTINGS,
    NO_PV,
    PV_ONLY,
    VARIANTS,
    logistic_pipeline,
    run_study,
)
from src.split_data import ROOT


class PageValuesStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        base = Path(cls.temp.name)
        read_csv = pd.read_csv

        def guarded(source, *args, **kwargs):
            if Path(str(source)).name == "test.csv":
                raise AssertionError("The PageValues study read the test manifest.")
            return read_csv(source, *args, **kwargs)

        with patch("pandas.read_csv", guarded):
            cls.result = run_study("logistic_regression", logistic_pipeline,
                                   LOGISTIC_SETTINGS, base / "results", base / "models")
        cls.out = cls.result["output_dir"]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_each_variant_is_tuned_separately_on_the_same_grid(self):
        cv = pd.read_csv(self.out / "cv_settings.csv")
        self.assertEqual(len(cv), len(VARIANTS) * len(LOGISTIC_SETTINGS))
        for variant, rows in cv.groupby("variant"):
            selected = rows.loc[rows["selected"]]
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected["mean_average_precision"].iloc[0],
                             rows["mean_average_precision"].max())

    def test_full_variant_reproduces_pip07(self):
        pip07 = pd.read_csv(ROOT / "results/logistic_regression/metrics.csv")
        pip07_ap = pip07.loc[pip07["threshold_rule"].eq("reference_0.5"),
                             "average_precision"].iloc[0]
        summary = self.result["summary"].set_index("variant")
        self.assertAlmostEqual(summary.loc[FULL, "val_average_precision"], pip07_ap,
                               places=12)

    def test_paired_deltas_are_per_fold_differences(self):
        paired = pd.read_csv(self.out / "paired_cv.csv")
        self.assertEqual(list(paired["fold"]), [0, 1, 2, 3, 4])
        np.testing.assert_allclose(
            paired["delta_full_minus_no_pv"],
            paired[f"ap_{FULL}"] - paired[f"ap_{NO_PV}"], atol=1e-12)
        stats = json.loads((self.out / "results.json").read_text())[
            "paired_cv_ap_full_minus_no_pv"]
        self.assertAlmostEqual(stats["mean"], paired["delta_full_minus_no_pv"].mean())

    def test_subgroups_split_validation_with_counts(self):
        validation = pd.read_csv(self.out / "validation_by_group.csv")
        for variant, rows in validation.groupby("variant"):
            rows = rows.set_index("group")
            self.assertEqual(rows.loc["all", "n"], 1849)
            self.assertEqual(rows.loc["all", "n_purchases"], 286)
            parts = rows.loc[["pagevalues_zero", "pagevalues_positive"]]
            self.assertEqual(parts["n"].sum(), 1849)
            self.assertEqual(parts["n_purchases"].sum(), 286)

    def test_variants_see_only_their_inputs(self):
        names = {v: self.result["models"][v][:-1].get_feature_names_out()
                 for v in VARIANTS}
        self.assertTrue(any("PageValues" in n for n in names[FULL]))
        self.assertFalse(any("PageValues" in n for n in names[NO_PV]))
        self.assertEqual(list(names[PV_ONLY]), ["numeric__PageValues"])
        self.assertTrue(self.result["checks"]["no_pv_model_ignores_pagevalues"])

    def test_permutation_importance_covers_every_input(self):
        importance = pd.read_csv(self.out / "permutation_importance.csv")
        self.assertEqual(len(importance), 17)
        self.assertIn("PageValues", set(importance["feature"]))

    def test_checks_pass_and_outputs_carry_run_keys(self):
        self.assertTrue(all(self.result["checks"].values()))
        run_id = self.result["run"]["run_id"]
        for name in ("summary", "paired_cv", "validation_by_group",
                     "permutation_importance", "cv_settings"):
            frame = pd.read_csv(self.out / f"{name}.csv")
            self.assertEqual(list(frame.columns[:3]), ["run_id", "split_id", "seed"])
            self.assertEqual(set(frame["run_id"]), {run_id})
        self.assertGreater((self.out / "pagevalues.png").stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
