# check the PIP-23 selection: choices, thresholds, frozen models, reproducibility, isolation

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from src.evaluation import file_sha256, select_f1_threshold
from src.holdout import MODEL_KEYS
from src.preprocessing import split_features_target
from src.select_final import (
    FULL,
    NO_PV,
    random_baseline_scores,
    run_selection,
    save_if_changed,
)
from src.split_data import DEFAULT_SPLIT_DIR, ROOT, load_development_splits, split_id

SELECTED = f"random_forest_{FULL}"
COUNTERPART = f"random_forest_{NO_PV}"
FROZEN = {SELECTED, COUNTERPART, "majority_class", "class_prior", "random_baseline"}


class HelperTests(unittest.TestCase):
    def test_random_baseline_is_seeded_and_uses_the_rate(self):
        first = random_baseline_scores(0.155, 20000)
        np.testing.assert_array_equal(first, random_baseline_scores(0.155, 20000))
        self.assertTrue(set(np.unique(first)) <= {0.0, 1.0})
        self.assertAlmostEqual(first.mean(), 0.155, delta=0.01)

    def test_save_if_changed_keeps_identical_files(self):
        X = pd.DataFrame({"a": [0, 1, 2, 3]})
        y = np.array([0, 1, 0, 1])
        model = DummyClassifier(strategy="prior").fit(X, y)
        scores = model.predict_proba(X)[:, 1]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "m.joblib"
            self.assertTrue(save_if_changed(model, path, X, scores))
            before = path.stat().st_mtime_ns
            self.assertFalse(save_if_changed(model, path, X, scores))
            self.assertEqual(path.stat().st_mtime_ns, before)
            other = DummyClassifier(strategy="prior").fit(X, np.array([0, 0, 0, 1]))
            self.assertTrue(save_if_changed(other, path, X, other.predict_proba(X)[:, 1]))


class SelectionRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        read_csv = pd.read_csv

        def guarded(source, *args, **kwargs):
            if Path(str(source)).name == "test.csv":
                raise AssertionError("PIP-23 read the test manifest.")
            return read_csv(source, *args, **kwargs)

        cls.temp = tempfile.TemporaryDirectory()
        base = Path(cls.temp.name)
        cls.out, cls.models = base / "final_selection", base / "models"
        with patch("pandas.read_csv", guarded):
            cls.result = run_selection(output_dir=cls.out, model_dir=cls.models)
        cls.frozen = pd.read_csv(cls.out / "frozen_models.csv").set_index("model")
        cls.results = json.loads((cls.out / "results.json").read_text())

        data, assignments, _ = load_development_splits()
        val_rows = np.sort(assignments.loc[assignments["partition"].eq("validation"),
                                           "row_index"].to_numpy())
        X_val, y_val = split_features_target(data.loc[val_rows], FULL)
        cls.X_val, cls.y_val = X_val, y_val.to_numpy().astype(bool)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def scores(self, path):
        model = joblib.load(path)
        return model.predict_proba(self.X_val)[:, list(model.classes_).index(1)]

    def test_all_checks_pass(self):
        self.assertTrue(all(self.result["checks"].values()), self.result["checks"])

    def test_decisions_follow_pip14_to_pip16(self):
        d = self.results["decisions"]
        self.assertEqual(d["family"]["choice"], "random_forest")
        self.assertEqual((d["feature_set"]["choice"], d["feature_set"]["counterpart"]),
                         (FULL, NO_PV))
        self.assertEqual((d["weighting"]["choice"], d["calibration"]["choice"]),
                         ("unweighted", "none"))
        self.assertEqual(self.results["run"]["selected_model"], SELECTED)

    def test_frozen_thresholds_use_the_protocol_rule_on_validation(self):
        for name in (SELECTED, COUNTERPART):
            expected = select_f1_threshold(self.y_val, self.scores(self.models / f"{name}.joblib"))
            self.assertEqual(self.frozen.loc[name, "threshold"], expected)
            self.assertEqual(self.frozen.loc[name, "threshold_rule"], "validation_max_f1")
        self.assertAlmostEqual(self.frozen.loc[SELECTED, "threshold"], 0.330, places=3)
        for name in ("majority_class", "class_prior", "random_baseline"):
            self.assertEqual(self.frozen.loc[name, "threshold"], 0.5)

    def test_tradeoff_reports_every_rule_on_both_partitions(self):
        tradeoff = pd.read_csv(self.out / "threshold_tradeoff.csv")
        self.assertEqual(len(tradeoff), 2 * 3 * 2)
        self.assertEqual(set(tradeoff["threshold_rule"]),
                         {"reference_0.5", "validation_max_f1", "oof_max_f1"})
        self.assertEqual(set(tradeoff["partition"]), {"oof_train", "validation"})
        sizes = tradeoff.assign(n=tradeoff[["tn", "fp", "fn", "tp"]].sum(axis=1))
        self.assertEqual(set(sizes.loc[sizes["partition"].eq("validation"), "n"]), {1849})
        self.assertEqual(set(sizes.loc[sizes["partition"].eq("oof_train"), "n"]), {8632})

    def test_every_frozen_model_is_saved_and_hashed(self):
        self.assertEqual(set(self.frozen.index), FROZEN)
        for name, row in self.frozen.iterrows():
            self.assertEqual(file_sha256(row["artifact"]), row["artifact_sha256"], name)
        candidate = json.loads((self.out / "freeze_candidate.json").read_text())
        self.assertEqual(candidate["selected_model"], SELECTED)
        for entry in candidate["models"].values():
            self.assertEqual(set(entry) | {"artifact_sha256"}, MODEL_KEYS)

    def test_committed_models_match_a_fresh_run(self):
        committed = ROOT / "models/final"
        for name in (SELECTED, COUNTERPART, "majority_class", "class_prior"):
            np.testing.assert_array_equal(self.scores(committed / f"{name}.joblib"),
                                          self.scores(self.models / f"{name}.joblib"))
        self.assertEqual((committed / "random_baseline.json").read_text(),
                         (self.models / "random_baseline.json").read_text())

    def test_model_without_pagevalues_ignores_it(self):
        path = self.models / f"{COUNTERPART}.joblib"
        model = joblib.load(path)
        changed = model.predict_proba(self.X_val.assign(PageValues=999.0))[:, 1]
        np.testing.assert_array_equal(changed, self.scores(path))

    def test_outputs_record_run_keys(self):
        for name in ("threshold_tradeoff", "precision_recall_grid", "frozen_models"):
            frame = pd.read_csv(self.out / f"{name}.csv")
            self.assertEqual(list(frame.columns[:3]), ["run_id", "split_id", "seed"])
        self.assertEqual(self.results["run"]["split_id"], split_id(DEFAULT_SPLIT_DIR))
        self.assertTrue((self.out / "threshold_tradeoff.png").exists())


if __name__ == "__main__":
    unittest.main()
