# check PIP-12 random forest: CV selection, OOF export, validation outputs, test isolation

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.pagevalues_study import FULL, NO_PV, PV_ONLY, VARIANTS, run_study
from src.split_data import DEFAULT_SPLIT_DIR
from src.train_random_forest import FIXED_PARAMS, SETTINGS, forest_pipeline, train_and_evaluate

# Fewer trees keep the suite fast; the logic under test does not depend on forest size.
SMALL_FOREST = {"n_estimators": 25}


def _guarded_read_csv():
    read_csv = pd.read_csv

    def guarded(source, *args, **kwargs):
        if Path(str(source)).name == "test.csv":
            raise AssertionError("PIP-12 code read the test manifest.")
        return read_csv(source, *args, **kwargs)

    return patch("pandas.read_csv", guarded)


class RandomForestRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        base = Path(cls.temp.name)
        cls.out = base / "results"
        with patch.dict(FIXED_PARAMS, SMALL_FOREST), _guarded_read_csv():
            cls.result = train_and_evaluate(cls.out, base / "models")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_each_feature_set_selects_its_best_cv_setting(self):
        summary = pd.read_csv(self.out / "cv_summary.csv")
        folds = pd.read_csv(self.out / "cv_folds.csv")
        self.assertEqual(len(summary), 2 * len(SETTINGS))
        self.assertEqual(len(folds), len(summary) * 5)
        for _, rows in summary.groupby("feature_set"):
            selected = rows.loc[rows["selected"]]
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected["mean_average_precision"].iloc[0],
                             rows["mean_average_precision"].max())

    def test_oof_scores_cover_training_rows_and_match_fold_ap(self):
        oof = pd.read_csv(self.out / "oof_predictions.csv")
        train = pd.read_csv(DEFAULT_SPLIT_DIR / "train.csv")
        folds = pd.read_csv(self.out / "cv_folds.csv")
        for (fs, setting), rows in oof.groupby(["feature_set", "setting"]):
            self.assertEqual(sorted(rows["row_index"]), sorted(train["row_index"]))
            fold_of = train.set_index("row_index").loc[rows["row_index"], "cv_fold"]
            np.testing.assert_array_equal(rows["cv_fold"], fold_of)
            for fold, part in rows.groupby("cv_fold"):
                expected = folds.loc[folds["feature_set"].eq(fs)
                                     & folds["setting"].eq(setting)
                                     & folds["fold"].eq(fold), "average_precision"]
                self.assertAlmostEqual(
                    average_precision_score(part["y_true"], part["oof_score"]),
                    expected.iloc[0], places=12)
        # The best setting of each weighting, for both feature sets.
        self.assertEqual(oof.groupby("feature_set")["class_weight"].nunique().tolist(),
                         [3, 3])

    def test_only_validation_rows_are_scored(self):
        predictions = pd.read_csv(self.out / "predictions.csv")
        validation = pd.read_csv(DEFAULT_SPLIT_DIR / "validation.csv")
        self.assertEqual(set(predictions["row_index"]), set(validation["row_index"]))
        self.assertEqual(set(predictions["partition"]), {"validation"})

    def test_records_forest_controls_seed_and_runtime(self):
        run = json.loads((self.out / "results.json").read_text())["run"]
        for key in ("n_estimators", "max_depth", "criterion", "random_state"):
            self.assertIn(key, run["fixed_params"])
        self.assertEqual(set(run["grid"]), {"min_samples_leaf", "class_weight"})
        self.assertEqual(run["seed"], 42)
        log = json.loads((self.out / "run_log.json").read_text())
        self.assertEqual(log["run_id"], run["run_id"])
        self.assertGreater(log["total_seconds"], 0)

    def test_comparison_includes_logistic_and_dummies_for_both_sets(self):
        comparison = pd.read_csv(self.out / "comparison.csv")
        pairs = set(zip(comparison["model"], comparison["feature_set"]))
        self.assertLessEqual(
            {("random_forest", "all_17"), ("random_forest", "without_pagevalues_16"),
             ("logistic_regression", "all_17"),
             ("logistic_regression", "without_pagevalues_16"),
             ("majority_class", "none"), ("class_prior", "none")}, pairs)
        paired = pd.read_csv(self.out / "paired_cv_vs_logistic.csv")
        np.testing.assert_allclose(
            paired["delta_forest_minus_logistic"],
            paired["random_forest_ap"] - paired["logistic_regression_ap"], atol=1e-12)

    def test_checks_pass_and_outputs_carry_run_keys(self):
        self.assertTrue(all(self.result["checks"].values()))
        run_id = self.result["run"]["run_id"]
        for name in ("metrics", "predictions", "comparison", "cv_summary", "cv_folds",
                     "paired_cv_vs_logistic", "oof_predictions", "reliability"):
            frame = pd.read_csv(self.out / f"{name}.csv")
            self.assertEqual(list(frame.columns[:3]), ["run_id", "split_id", "seed"])
            self.assertEqual(set(frame["run_id"]), {run_id})
        self.assertGreater((self.out / "validation_curves.png").stat().st_size, 0)


class RandomForestPageValuesStudyTests(unittest.TestCase):
    def test_forest_plugs_into_the_pagevalues_study(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(FIXED_PARAMS, SMALL_FOREST), _guarded_read_csv():
            result = run_study("random_forest", forest_pipeline, SETTINGS[:1],
                               Path(temp) / "results", Path(temp) / "models")
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(list(result["summary"]["variant"]), list(VARIANTS))
        names = {v: result["models"][v][:-1].get_feature_names_out() for v in VARIANTS}
        self.assertTrue(any("PageValues" in n for n in names[FULL]))
        self.assertFalse(any("PageValues" in n for n in names[NO_PV]))
        self.assertEqual(list(names[PV_ONLY]), ["numeric__PageValues"])


if __name__ == "__main__":
    unittest.main()
