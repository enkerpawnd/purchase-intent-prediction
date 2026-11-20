# check PIP-13 XGBoost: CV selection, weighting, OOF export, validation outputs, test isolation

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.pagevalues_study import FULL, NO_PV, PV_ONLY, VARIANTS, run_study
from src.split_data import DEFAULT_SPLIT_DIR, load_development_splits
from src.train_xgboost import (
    FIXED_PARAMS,
    NEG_POS_RATIO,
    SETTINGS,
    train_and_evaluate,
    xgboost_pipeline,
)

# Fewer trees keep the suite fast; the logic under test does not depend on tree count.
SMALL_MODEL = {"n_estimators": 20}


def _guarded_read_csv():
    read_csv = pd.read_csv

    def guarded(source, *args, **kwargs):
        if Path(str(source)).name == "test.csv":
            raise AssertionError("PIP-13 code read the test manifest.")
        return read_csv(source, *args, **kwargs)

    return patch("pandas.read_csv", guarded)


class XGBoostRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        base = Path(cls.temp.name)
        cls.out = base / "results"
        cls.models = base / "models"
        with patch.dict(FIXED_PARAMS, SMALL_MODEL), _guarded_read_csv():
            cls.result = train_and_evaluate(cls.out, cls.models)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_weighting_uses_the_training_negative_positive_ratio(self):
        data, assignments, _ = load_development_splits()
        train_rows = assignments.loc[assignments["partition"].eq("train"), "row_index"]
        y = data.loc[train_rows, "Revenue"].astype(bool)
        self.assertAlmostEqual(NEG_POS_RATIO, (~y).sum() / y.sum(), places=12)
        self.assertEqual({s["scale_pos_weight"] for s in SETTINGS}, {1.0, NEG_POS_RATIO})
        self.assertEqual(SETTINGS[0]["scale_pos_weight"], 1.0)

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
        self.assertEqual(oof.groupby("feature_set")["weighting"].nunique().tolist(), [2, 2])

    def test_only_validation_rows_are_scored(self):
        predictions = pd.read_csv(self.out / "predictions.csv")
        validation = pd.read_csv(DEFAULT_SPLIT_DIR / "validation.csv")
        self.assertEqual(set(predictions["row_index"]), set(validation["row_index"]))
        self.assertEqual(set(predictions["partition"]), {"validation"})

    def test_records_boosting_controls_seed_versions_and_runtime(self):
        run = json.loads((self.out / "results.json").read_text())["run"]
        for key in ("objective", "n_estimators", "learning_rate", "reg_lambda",
                    "reg_alpha", "random_state"):
            self.assertIn(key, run["fixed_params"])
        self.assertEqual(set(run["grid"]), {"max_depth", "scale_pos_weight"})
        self.assertIn("xgboost", run["versions"])
        self.assertEqual(run["seed"], 42)
        log = json.loads((self.out / "run_log.json").read_text())
        self.assertEqual(log["run_id"], run["run_id"])
        self.assertGreater(log["total_seconds"], 0)

    def test_comparison_includes_all_three_families_and_dummies(self):
        comparison = pd.read_csv(self.out / "comparison.csv")
        pairs = set(zip(comparison["model"], comparison["feature_set"]))
        self.assertLessEqual(
            {(m, fs) for m in ("xgboost", "random_forest", "logistic_regression")
             for fs in ("all_17", "without_pagevalues_16")}
            | {("majority_class", "none"), ("class_prior", "none")}, pairs)
        paired = pd.read_csv(self.out / "paired_cv.csv")
        np.testing.assert_allclose(paired["delta_xgboost_minus_forest"],
                                   paired["xgboost_ap"] - paired["random_forest_ap"],
                                   atol=1e-12)

    def test_checks_pass_and_outputs_carry_run_keys(self):
        self.assertTrue(all(self.result["checks"].values()))
        run_id = self.result["run"]["run_id"]
        for name in ("metrics", "predictions", "comparison", "cv_summary", "cv_folds",
                     "paired_cv", "oof_predictions", "reliability"):
            frame = pd.read_csv(self.out / f"{name}.csv")
            self.assertEqual(list(frame.columns[:3]), ["run_id", "split_id", "seed"])
            self.assertEqual(set(frame["run_id"]), {run_id})
        self.assertGreater((self.out / "validation_curves.png").stat().st_size, 0)


class XGBoostPageValuesStudyTests(unittest.TestCase):
    def test_xgboost_plugs_into_the_pagevalues_study(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(FIXED_PARAMS, SMALL_MODEL), _guarded_read_csv():
            result = run_study("xgboost", xgboost_pipeline, SETTINGS[:1],
                               Path(temp) / "results", Path(temp) / "models")
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(list(result["summary"]["variant"]), list(VARIANTS))
        names = {v: result["models"][v][:-1].get_feature_names_out() for v in VARIANTS}
        self.assertTrue(any("PageValues" in n for n in names[FULL]))
        self.assertFalse(any("PageValues" in n for n in names[NO_PV]))
        self.assertEqual(list(names[PV_ONLY]), ["numeric__PageValues"])


if __name__ == "__main__":
    unittest.main()
