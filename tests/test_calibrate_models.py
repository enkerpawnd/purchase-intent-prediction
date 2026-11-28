# check PIP-16 calibration: OOF-only calibrators, nested CV, selection rule, test isolation

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import cross_val_predict

from src import calibrate_models, train_xgboost
from src.calibrate_models import (
    METHODS,
    VARIANTS,
    calibrated,
    expected_calibration_error,
    folds_from_labels,
    select_variant,
    train_and_evaluate,
)
from src.pagevalues_study import _scores
from src.preprocessing import split_features_target
from src.split_data import DEFAULT_SPLIT_DIR, iter_training_cv, load_development_splits
from src.tune_models import NEG_POS_RATIO, make_pipeline


def _guarded_read_csv():
    read_csv = pd.read_csv

    def guarded(source, *args, **kwargs):
        if Path(str(source)).name == "test.csv":
            raise AssertionError("PIP-16 code read the test manifest.")
        return read_csv(source, *args, **kwargs)

    return patch("pandas.read_csv", guarded)


class HelperTests(unittest.TestCase):
    def test_ece_is_the_count_weighted_gap_per_bin(self):
        y = np.array([True, False, False, False, True, True])
        scores = np.array([0.05, 0.05, 0.05, 0.05, 0.95, 0.95])
        # Bin 0: predicted 0.05, observed 0.25. Bin 9: predicted 0.95, observed 1.
        self.assertAlmostEqual(expected_calibration_error(y, scores),
                               (4 * 0.20 + 2 * 0.05) / 6)

    def test_folds_from_labels_hold_out_each_label_once(self):
        folds = folds_from_labels(np.array([2, 0, 1, 0, 2, 1]))
        self.assertEqual([held.tolist() for _, held in folds], [[1, 3], [2, 5], [0, 4]])
        for fit, held in folds:
            self.assertEqual(sorted(fit.tolist() + held.tolist()), list(range(6)))

    def test_uncalibrated_is_the_plain_pipeline(self):
        setting = {"class_weight": None, "log_skewed": True, "C": 0.1}
        pipeline = make_pipeline("logistic_regression", setting, "all_17")
        self.assertNotIsInstance(calibrated(pipeline, "none", []), CalibratedClassifierCV)
        wrapped = calibrated(pipeline, "sigmoid", [])
        self.assertIsInstance(wrapped, CalibratedClassifierCV)
        self.assertFalse(wrapped.ensemble)

    def test_selection_prefers_the_simplest_variant_within_the_spread(self):
        # Isotonic has the lowest mean Brier, but its paired gain over none per
        # fold (0.0015, 0.0005, 0.001, 0, -0.0005) is smaller than its SD.
        brier = {
            ("unweighted", "none"): [0.0700, 0.0710, 0.0690, 0.0700, 0.0700],
            ("unweighted", "sigmoid"): [0.0720] * 5,
            ("unweighted", "isotonic"): [0.0685, 0.0705, 0.0680, 0.0700, 0.0705],
            ("weighted", "none"): [0.1000] * 5,
            ("weighted", "sigmoid"): [0.0750] * 5,
            ("weighted", "isotonic"): [0.0720] * 5,
        }
        rows = []
        for (weighting, method), values in brier.items():
            for fold, value in enumerate(values):
                rows.append({"feature_set": "all_17", "model": "random_forest",
                             "weighting": weighting, "calibration": method, "setting": "s",
                             "fold": fold, "brier": value,
                             "log_loss": 0.2, "ece": 0.01, "average_precision": 0.7,
                             "roc_auc": 0.9, "mean_predicted": 0.15})
        summary = select_variant(pd.DataFrame(rows))
        lowest = summary.loc[summary["lowest_brier"]].iloc[0]
        chosen = summary.loc[summary["selected"]].iloc[0]
        self.assertEqual((lowest["weighting"], lowest["calibration"]), ("unweighted", "isotonic"))
        # 0.0005 lower Brier is within the fold noise, so the uncalibrated model is kept.
        self.assertEqual((chosen["weighting"], chosen["calibration"]), ("unweighted", "none"))
        self.assertEqual(summary["selected"].sum(), 1)


class OutOfFoldCalibratorTests(unittest.TestCase):
    def test_calibrator_learns_from_oof_scores_and_model_is_refit_on_all_rows(self):
        data, assignments, _ = load_development_splits()
        train = np.sort(assignments.loc[assignments["partition"].eq("train"), "row_index"])
        val = np.sort(assignments.loc[assignments["partition"].eq("validation"), "row_index"])
        X, y = split_features_target(data.loc[train])
        X_val, _ = split_features_target(data.loc[val])
        folds = list(iter_training_cv(assignments))
        setting = {"scale_pos_weight": NEG_POS_RATIO, "max_depth": 3}
        with patch.dict(train_xgboost.FIXED_PARAMS, {"n_estimators": 20}):
            pipeline = make_pipeline("xgboost", setting, "all_17")
        model = calibrated(pipeline, "isotonic", folds).fit(X, y)

        oof = cross_val_predict(pipeline, X, y, cv=folds, method="predict_proba")[:, 1]
        by_hand = IsotonicRegression(out_of_bounds="clip").fit(oof, y)
        refit = pipeline.fit(X, y)
        np.testing.assert_allclose(_scores(model, X_val),
                                   by_hand.predict(_scores(refit, X_val)), atol=1e-12)


class CalibrationRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        base = Path(cls.temp.name)
        cls.out = base / "results"
        # Logistic regression only keeps the suite fast; its uncalibrated folds
        # must still reproduce the published PIP-14 CV AP exactly.
        with patch.object(calibrate_models, "FAMILIES", ("logistic_regression",)), \
                _guarded_read_csv():
            cls.result = train_and_evaluate(cls.out, base / "models")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_checks_pass_and_pip14_folds_are_reproduced(self):
        self.assertTrue(all(self.result["checks"].values()))
        self.assertTrue(self.result["checks"]["uncalibrated_cv_reproduces_pip14"])

    def test_every_variant_has_five_nested_folds_and_one_pick(self):
        folds = pd.read_csv(self.out / "cv_folds.csv")
        self.assertEqual(len(folds), 2 * len(VARIANTS) * 5)
        self.assertEqual(set(folds["calibration"]), set(METHODS))
        summary = pd.read_csv(self.out / "cv_summary.csv")
        self.assertEqual(summary.groupby("feature_set")["selected"].sum().tolist(), [1, 1])

    def test_sigmoid_keeps_ranking_and_isotonic_adds_ties(self):
        metrics = pd.read_csv(self.out / "metrics.csv").set_index("model")
        for fs in ("all_17", "without_pagevalues_16"):
            key = f"logistic_regression_{fs}_unweighted"
            self.assertAlmostEqual(metrics.loc[f"{key}_sigmoid", "roc_auc"],
                                   metrics.loc[f"{key}_none", "roc_auc"], places=12)
            self.assertLess(metrics.loc[f"{key}_isotonic", "distinct_scores"],
                            metrics.loc[f"{key}_none", "distinct_scores"])

    def test_only_validation_rows_are_scored(self):
        predictions = pd.read_csv(self.out / "predictions.csv")
        validation = pd.read_csv(DEFAULT_SPLIT_DIR / "validation.csv")
        self.assertEqual(set(predictions["row_index"]), set(validation["row_index"]))
        self.assertEqual(set(predictions["partition"]), {"validation"})
        reliability = pd.read_csv(self.out / "reliability.csv")
        self.assertEqual(set(reliability.groupby("model")["count"].sum()), {len(validation)})

    def test_saved_pipelines_record_their_calibrator_fit(self):
        notes = json.loads((self.out / "results.json").read_text())["notes"]
        saved = notes["saved_pipelines"]
        self.assertEqual(len(saved), 2 * len(VARIANTS))
        for key, meta in saved.items():
            self.assertTrue((self.out.parent / "models" / f"{key}.joblib").exists())
            if meta["calibration"] == "none":
                self.assertEqual(meta["calibrator"], {})
            else:
                self.assertIn("OOF", meta["calibrator_fit_rows"])
                self.assertEqual(meta["calibrator"]["input"], "decision_function")
        log = json.loads((self.out / "run_log.json").read_text())
        self.assertGreater(log["total_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
