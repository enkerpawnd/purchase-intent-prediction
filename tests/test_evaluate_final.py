# check the PIP-19 final evaluation without scoring the test partition again

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import evaluate_final
from src.evaluate_final import (
    OUTPUT_DIR,
    grouped_bootstrap,
    load_frozen_model,
    run_final_evaluation,
)
from src.evaluation import file_sha256
from src.holdout import FREEZE_MANIFEST_PATH, verify_freeze_manifest
from src.split_data import load_development_splits

MANIFEST = json.loads(FREEZE_MANIFEST_PATH.read_text())
CONFIGURATION = MANIFEST["configuration"]


class HelperTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.y = rng.random(400) < 0.2
        self.good = np.clip(self.y * 0.5 + rng.random(400) * 0.5, 0, 1)
        self.groups = np.arange(400).astype(str)

    def test_intervals_contain_the_estimate(self):
        intervals, _ = grouped_bootstrap(self.y, {"m": self.good}, {"m": 0.5},
                                         self.groups, "m", reps=200)
        self.assertTrue(((intervals["ci_low"] <= intervals["estimate"])
                         & (intervals["estimate"] <= intervals["ci_high"])).all())
        self.assertTrue(intervals["draws"].eq(200).all())

    def test_paired_difference_of_identical_models_is_zero(self):
        _, paired = grouped_bootstrap(self.y, {"a": self.good, "b": self.good.copy()},
                                      {"a": 0.5, "b": 0.5}, self.groups, "a", reps=100)
        self.assertTrue(np.allclose(paired[["difference", "ci_low", "ci_high"]], 0))

    def test_duplicate_groups_are_drawn_as_one_unit(self):
        # The two purchases share a group, one found and one missed. Drawn as a
        # unit, every resample finds exactly half of its purchases; drawn row by
        # row, recall would vary between 0 and 1.
        y = np.array([True, True, False, False])
        groups = np.array(["buy", "buy", "no", "no"])
        intervals, _ = grouped_bootstrap(y, {"m": np.array([0.9, 0.1, 0.2, 0.2])},
                                         {"m": 0.5}, groups, "m", reps=200)
        recall = intervals.set_index("metric").loc["recall"]
        self.assertEqual((recall["ci_low"], recall["ci_high"]), (0.5, 0.5))

    def test_frozen_models_load_and_score_probabilities(self):
        X = pd.DataFrame(np.zeros((5, 1)))
        spec = CONFIGURATION["models"]["random_baseline"]
        draws = load_frozen_model(spec)(np.zeros(3000))
        np.testing.assert_array_equal(draws, load_frozen_model(spec)(np.zeros(3000)))
        self.assertAlmostEqual(draws.mean(), 0.155, delta=0.02)
        prior = load_frozen_model(CONFIGURATION["models"]["class_prior"])(X)
        self.assertTrue(np.allclose(prior, prior[0]) and 0 < prior[0] < 1)


class DryRunTests(unittest.TestCase):
    """The same code on validation reproduces PIP-23 and never touches test rows."""

    @classmethod
    def setUpClass(cls):
        read_csv = pd.read_csv

        def guarded(source, *args, **kwargs):
            if Path(str(source)).name == "test.csv":
                raise AssertionError("The dry run read the test manifest.")
            return read_csv(source, *args, **kwargs)

        cls.temp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.temp.name) / "dry_run"
        with patch("pandas.read_csv", guarded), \
                patch.object(evaluate_final, "load_test_partition",
                             side_effect=AssertionError("dry run unlocked test")):
            cls.result = run_final_evaluation(dry_run=True, output_dir=cls.out, reps=200)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_checks_pass_and_reproduce_pip23(self):
        self.assertTrue(all(self.result["checks"].values()), self.result["checks"])
        self.assertTrue(self.result["checks"]["dry_run_reproduces_pip23_validation"])

    def test_dry_run_is_labelled_as_validation(self):
        self.assertEqual(self.result["counts"]["partition"], "validation")
        log = json.loads((self.out / "evaluation_log.json").read_text())
        self.assertEqual([run["partition"] for run in log["runs"]], ["validation"])


class RerunGuardTests(unittest.TestCase):
    def test_second_test_run_needs_a_reason_and_is_refused_before_unlocking(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "evaluation_log.json").write_text(json.dumps(
                {"runs": [{"partition": "test", "rerun_reason": None}]}))
            with patch.object(evaluate_final, "load_test_partition") as unlock:
                with self.assertRaisesRegex(SystemExit, "already evaluated"):
                    run_final_evaluation(output_dir=out)
                unlock.assert_not_called()


class CommittedTestResultTests(unittest.TestCase):
    """The committed results come from one run of the frozen configuration."""

    @classmethod
    def setUpClass(cls):
        cls.metrics = pd.read_csv(OUTPUT_DIR / "metrics.csv")
        cls.results = json.loads((OUTPUT_DIR / "results.json").read_text())
        cls.log = json.loads((OUTPUT_DIR / "evaluation_log.json").read_text())

    def test_test_was_evaluated_once_with_the_current_manifest(self):
        self.assertEqual(len(self.log["runs"]), 1)
        run = self.log["runs"][0]
        self.assertEqual((run["partition"], run["rerun_reason"]), ("test", None))
        self.assertEqual(run["freeze_manifest_sha256"], MANIFEST["configuration_sha256"])
        self.assertEqual(self.results["run"]["freeze_manifest_sha256"],
                         MANIFEST["configuration_sha256"])
        self.assertEqual(verify_freeze_manifest(), CONFIGURATION)

    def test_every_frozen_model_used_its_frozen_threshold(self):
        frozen = self.metrics.loc[self.metrics["threshold_rule"].eq("frozen")]
        self.assertEqual(set(frozen["model"]), set(CONFIGURATION["models"]))
        for _, row in frozen.iterrows():
            self.assertEqual(row["threshold"], CONFIGURATION["models"][row["model"]]["threshold"])
        selected = frozen.loc[frozen["role"].eq("selected"), "model"].tolist()
        self.assertEqual(selected, [CONFIGURATION["selected_model"]])

    def test_counts_and_rows_are_the_test_partition_only(self):
        self.assertEqual((self.results["counts"]["sessions"],
                          self.results["counts"]["purchases"]), (1849, 286))
        self.assertTrue(self.metrics["n"].eq(1849).all())
        predictions = pd.read_csv(OUTPUT_DIR / "predictions.csv")
        development, _, _ = load_development_splits()
        self.assertTrue(set(predictions["row_index"]).isdisjoint(development.index))
        self.assertEqual(predictions["row_index"].nunique(), 1849)

    def test_handoff_points_to_the_frozen_selected_artifact(self):
        handoff = json.loads((OUTPUT_DIR / "app_handoff.json").read_text())
        frozen = CONFIGURATION["models"][CONFIGURATION["selected_model"]]
        for key in ("artifact", "artifact_sha256", "feature_set", "threshold"):
            self.assertEqual(handoff[key], frozen[key])
        self.assertEqual(file_sha256(Path(FREEZE_MANIFEST_PATH).parents[1]
                                     / handoff["artifact"]), handoff["artifact_sha256"])
        self.assertEqual(handoff["fallback_without_pagevalues"]["feature_set"],
                         "without_pagevalues_16")

    def test_outputs_record_run_keys(self):
        for name in ("metrics", "confusion_matrices", "reliability", "intervals",
                     "paired_differences", "predictions"):
            frame = pd.read_csv(OUTPUT_DIR / f"{name}.csv")
            self.assertEqual(list(frame.columns[:3]), ["run_id", "split_id", "seed"])
            self.assertEqual(set(frame["split_id"]), {CONFIGURATION["split_id"]})
        self.assertTrue((OUTPUT_DIR / "final_test.png").exists())


if __name__ == "__main__":
    unittest.main()
