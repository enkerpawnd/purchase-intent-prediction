# check PIP-14 tuning: per-feature-set selection, log transform, weighting, shortlist, random baseline

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import train_random_forest, train_xgboost
from src.split_data import DEFAULT_SPLIT_DIR
from src.tune_models import (
    FAMILIES,
    GRIDS,
    NEG_POS_RATIO,
    RANDOM_BASELINE_SEEDS,
    SKEWED,
    log_skewed,
    make_pipeline,
    random_baseline,
    train_and_evaluate,
)

# Small grids and forests keep the suite fast; each still has both weightings
# and, for logistic regression, both input transforms.
SMALL_GRIDS = {
    "logistic_regression": {"class_weight": [None, "balanced"],
                            "log_skewed": [False, True], "C": [1.0]},
    "random_forest": {"class_weight": [None, "balanced"], "min_samples_leaf": [5]},
    "xgboost": {"scale_pos_weight": [1.0, NEG_POS_RATIO], "max_depth": [3]},
}
SMALL_TREES = {"n_estimators": 20}


def _guarded_read_csv():
    read_csv = pd.read_csv

    def guarded(source, *args, **kwargs):
        if Path(str(source)).name == "test.csv":
            raise AssertionError("PIP-14 code read the test manifest.")
        return read_csv(source, *args, **kwargs)

    return patch("pandas.read_csv", guarded)


class LogTransformTests(unittest.TestCase):
    def test_log_keeps_zeros_and_only_touches_skewed_inputs(self):
        frame = pd.DataFrame({"ProductRelated": [0.0, 9.0], "PageValues": [0.0, 1.0],
                              "ExitRates": [0.0, 0.2]})
        out = log_skewed(frame)
        np.testing.assert_allclose(out["ProductRelated"], [0.0, np.log(10.0)])
        np.testing.assert_allclose(out["PageValues"], [0.0, np.log(2.0)])
        pd.testing.assert_series_equal(out["ExitRates"], frame["ExitRates"])
        self.assertNotIn("ExitRates", SKEWED)

    def test_log_runs_before_scaling_inside_the_pipeline(self):
        setting = {"class_weight": None, "log_skewed": True, "C": 1.0}
        steps = make_pipeline("logistic_regression", setting, "all_17")
        names = [name for name, _ in steps.named_steps["preprocess"].steps]
        self.assertEqual(names, ["schema", "log", "columns"])


class TuningRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        base = Path(cls.temp.name)
        cls.out = base / "results"
        with patch.dict(GRIDS, SMALL_GRIDS), \
                patch.dict(train_random_forest.FIXED_PARAMS, SMALL_TREES), \
                patch.dict(train_xgboost.FIXED_PARAMS, SMALL_TREES), _guarded_read_csv():
            cls.result = train_and_evaluate(cls.out, base / "models")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_full_grids_search_weighting_and_the_log_transform(self):
        self.assertEqual(GRIDS["logistic_regression"]["log_skewed"], [False, True])
        for family, weight_key in (("logistic_regression", "class_weight"),
                                   ("random_forest", "class_weight"),
                                   ("xgboost", "scale_pos_weight")):
            self.assertEqual(len(GRIDS[family][weight_key]), 2)

    def test_each_feature_set_and_family_selects_one_setting_on_cv(self):
        summary = pd.read_csv(self.out / "cv_summary.csv")
        self.assertEqual(summary.groupby(["feature_set", "model"])["selected"].sum()
                         .tolist(), [1] * 6)
        for _, rows in summary.groupby(["feature_set", "model"]):
            chosen = rows.loc[rows["selected"]].iloc[0]
            # The pick is the best of its weighting group.
            same = rows.loc[rows["weighted"].eq(chosen["weighted"])]
            self.assertEqual(chosen["mean_average_precision"],
                             same["mean_average_precision"].max())

    def test_weighting_effect_records_ap_and_brier(self):
        effect = pd.read_csv(self.out / "weighting_effect.csv")
        self.assertEqual(len(effect), 6)
        np.testing.assert_allclose(effect["brier_change"],
                                   effect["weighted_brier"] - effect["unweighted_brier"])
        self.assertFalse(effect[["ap_gain_mean", "ap_gain_std"]].isna().any().any())

    def test_shortlist_recommends_the_simplest_family_within_the_spread(self):
        short = pd.read_csv(self.out / "shortlist.csv")
        for _, rows in short.groupby("feature_set"):
            self.assertEqual(list(rows["model"]), list(FAMILIES))
            self.assertEqual(rows["recommended"].sum(), 1)
            first = rows.loc[rows["shortlisted"]].iloc[0]
            self.assertTrue(first["recommended"])
            self.assertTrue(rows.loc[rows["model"].eq(rows["best_family"].iloc[0]),
                                     "shortlisted"].iloc[0])

    def test_random_baseline_uses_the_training_rate_over_several_seeds(self):
        table = pd.read_csv(self.out / "random_baseline.csv")
        self.assertEqual(sorted(table["baseline_seed"].unique()), list(RANDOM_BASELINE_SEEDS))
        self.assertEqual(len(table), len(RANDOM_BASELINE_SEEDS) * 6)  # 5 folds + validation
        y = np.array([True] * 20 + [False] * 80)
        scores = random_baseline(y, np.zeros(20000, dtype=bool), seed=0)
        self.assertAlmostEqual(scores.mean(), 0.2, delta=0.01)
        self.assertFalse(np.array_equal(scores, random_baseline(y, np.zeros(20000), seed=1)))

    def test_oof_scores_cover_training_rows_and_match_fold_ap(self):
        oof = pd.read_csv(self.out / "oof_predictions.csv")
        train = pd.read_csv(DEFAULT_SPLIT_DIR / "train.csv")
        folds = pd.read_csv(self.out / "cv_folds.csv")
        self.assertEqual(oof.groupby(["feature_set", "model"])["selected"].sum().tolist(),
                         [len(train)] * 6)
        for (fs, model, setting), rows in oof.groupby(["feature_set", "model", "setting"]):
            self.assertEqual(sorted(rows["row_index"]), sorted(train["row_index"]))
            part = rows.loc[rows["cv_fold"].eq(0)]
            expected = folds.loc[folds["feature_set"].eq(fs) & folds["model"].eq(model)
                                 & folds["setting"].eq(setting) & folds["fold"].eq(0),
                                 "average_precision"].iloc[0]
            self.assertAlmostEqual(average_precision_score(part["y_true"],
                                                           part["oof_score"]),
                                   expected, places=12)

    def test_only_validation_rows_are_scored_and_checks_pass(self):
        self.assertTrue(all(self.result["checks"].values()))
        predictions = pd.read_csv(self.out / "predictions.csv")
        validation = pd.read_csv(DEFAULT_SPLIT_DIR / "validation.csv")
        self.assertEqual(set(predictions["row_index"]), set(validation["row_index"]))
        self.assertEqual(set(predictions["partition"]), {"validation"})

    def test_records_search_space_seeds_versions_and_runtime(self):
        run = json.loads((self.out / "results.json").read_text())["run"]
        self.assertEqual(set(run["grids"]), set(FAMILIES))
        self.assertEqual(run["seed"], 42)
        self.assertEqual(len(run["random_baseline"]["seeds"]), len(RANDOM_BASELINE_SEEDS))
        self.assertIn("xgboost", run["versions"])
        log = json.loads((self.out / "run_log.json").read_text())
        self.assertEqual(log["run_id"], run["run_id"])
        self.assertGreater(log["total_seconds"], 0)
        for name in ("cv_summary", "cv_folds", "shortlist", "weighting_effect",
                     "random_baseline", "oof_predictions"):
            frame = pd.read_csv(self.out / f"{name}.csv")
            self.assertEqual(list(frame.columns[:3]), ["run_id", "split_id", "seed"])


if __name__ == "__main__":
    unittest.main()
