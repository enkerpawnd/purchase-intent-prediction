# check the PIP-15 PageValues analysis: matched table, pairing, subgroups, importance, isolation

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import analyze_pagevalues
from src.analyze_pagevalues import FAMILIES, FULL, INPUTS, NO_PV, run_analysis
from src.pagevalues_study import PV_ONLY
from src.split_data import ROOT
from src.tune_models import GRIDS, NEG_POS_RATIO

# Small grids (each with both weightings) for the exploratory 14-input tuning
# only. The 17- and 16-input models are refit with the PIP-14 settings, so they
# must match PIP-14 exactly.
SMALL_GRIDS = {
    "logistic_regression": {"class_weight": [None, "balanced"], "log_skewed": [True],
                            "C": [0.1]},
    "random_forest": {"class_weight": [None, "balanced"], "min_samples_leaf": [20]},
    "xgboost": {"scale_pos_weight": [1.0, NEG_POS_RATIO], "max_depth": [3]},
}
REAL_TUNE_FAMILY = analyze_pagevalues.tune_family


def _small_tune_family(*args, **kwargs):
    with patch.dict(GRIDS, SMALL_GRIDS, clear=True):
        return REAL_TUNE_FAMILY(*args, **kwargs)


class PageValuesAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        base = Path(cls.temp.name)
        read_csv = pd.read_csv

        def guarded(source, *args, **kwargs):
            if Path(str(source)).name == "test.csv":
                raise AssertionError("The PIP-15 analysis read the test manifest.")
            return read_csv(source, *args, **kwargs)

        with patch("pandas.read_csv", guarded), \
                patch.object(analyze_pagevalues, "tune_family", _small_tune_family), \
                patch.object(analyze_pagevalues, "PERMUTATION_REPEATS", 2):
            cls.result = run_analysis(base / "results", base / "models")
        cls.out = cls.result["output_dir"]

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_checks_pass_and_refits_reproduce_pip14(self):
        self.assertTrue(self.result["checks"]["refits_match_pip14_validation_scores"])
        self.assertTrue(all(self.result["checks"].values()))

    def test_matched_table_has_every_model_reference_and_baseline(self):
        table = pd.read_csv(self.out / "matched_table.csv")
        expected = {(f, i) for f in FAMILIES for i in INPUTS}
        expected |= {("class_prior_dummy", "none"), ("random_baseline", "none")}
        self.assertEqual(set(zip(table["model"], table["inputs"])), expected)
        full = table.loc[table["inputs"].eq(FULL)]
        np.testing.assert_allclose(full["cv_ap_loss_vs_all_17_mean"], 0.0)

    def test_cv_numbers_come_from_the_pip14_selections(self):
        table = pd.read_csv(self.out / "matched_table.csv").set_index(["model", "inputs"])
        short = pd.read_csv(ROOT / "results/tuning/shortlist.csv")
        for _, row in short.iterrows():
            self.assertAlmostEqual(table.loc[(row["model"], row["feature_set"]), "cv_ap_mean"],
                                   row["mean_average_precision"], places=12)

    def test_paired_loss_matches_fold_differences(self):
        paired = pd.read_csv(self.out / "paired_cv.csv")
        table = pd.read_csv(self.out / "matched_table.csv").set_index(["model", "inputs"])
        self.assertEqual(len(paired), len(FAMILIES) * 5)
        for family, rows in paired.groupby("model"):
            loss = rows[f"ap_{FULL}"] - rows[f"ap_{NO_PV}"]
            np.testing.assert_allclose(rows["loss_without_pagevalues"], loss)
            self.assertAlmostEqual(table.loc[(family, NO_PV), "cv_ap_loss_vs_all_17_mean"],
                                   loss.mean(), places=12)
        comparison = pd.read_csv(self.out / "family_comparison.csv")
        row = comparison.loc[comparison["quantity"].eq("loss_without_pagevalues")
                             & comparison["family"].eq("random_forest")
                             & comparison["minus_family"].eq("logistic_regression")].iloc[0]
        by = paired.set_index(["model", "fold"])["loss_without_pagevalues"]
        diff = by.loc["random_forest"] - by.loc["logistic_regression"]
        self.assertAlmostEqual(row["mean"], diff.mean(), places=12)

    def test_subgroups_cover_every_model_and_counts_add_up(self):
        groups = pd.read_csv(self.out / "validation_by_group.csv")
        self.assertEqual(len(groups), len(FAMILIES) * len(INPUTS) * 3)
        for _, rows in groups.groupby(["model", "inputs"]):
            rows = rows.set_index("group")
            for count in ("n", "n_purchases"):
                self.assertEqual(rows.loc["pagevalues_zero", count]
                                 + rows.loc["pagevalues_positive", count],
                                 rows.loc["all", count])
        # PageValues alone gives every PV = 0 session the same score.
        zero_pv_only = groups.loc[groups["inputs"].eq(PV_ONLY)
                                  & groups["group"].eq("pagevalues_zero")]
        np.testing.assert_allclose(zero_pv_only["roc_auc"], 0.5)

    def test_permutation_importance_uses_one_method_for_every_model(self):
        importance = pd.read_csv(self.out / "permutation_importance.csv")
        self.assertEqual(importance.groupby(["model", "inputs"]).size().tolist(), [17] * 9)
        pv = importance.loc[importance["feature"].eq("PageValues")]
        self.assertTrue((pv.loc[pv["inputs"].eq(FULL), "ap_drop_mean"] > 0).all())
        np.testing.assert_array_equal(pv.loc[pv["inputs"].ne(FULL), "ap_drop_mean"], 0.0)

    def test_outputs_record_keys_inputs_and_versions(self):
        results = json.loads((self.out / "results.json").read_text())
        run = results["run"]
        self.assertEqual(run["seed"], 42)
        self.assertIn("results/tuning/cv_folds.csv", run["published_inputs_sha256"])
        self.assertIn("xgboost", run["versions"])
        self.assertEqual(set(results["cv_ap_loss_without_pagevalues"]), set(FAMILIES))
        for name in ("matched_table", "paired_cv", "family_comparison",
                     "validation_by_group", "permutation_importance"):
            frame = pd.read_csv(self.out / f"{name}.csv")
            self.assertEqual(list(frame.columns[:3]), ["run_id", "split_id", "seed"])
        self.assertTrue((self.out / "pagevalues_analysis.png").exists())


if __name__ == "__main__":
    unittest.main()
