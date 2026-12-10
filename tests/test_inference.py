# check the PIP-18 inference interface and demo app against the offline pipeline

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.evaluate_final import PIP23_FROZEN, load_frozen_model
from src.inference import (
    HANDOFF_PATH,
    MANIFEST_PATH,
    OUTPUT_COLUMNS,
    ModelIntegrityError,
    PurchaseModel,
    model_specs,
    read_session_csv,
)
from src.split_data import ROOT, load_development_splits

SELECTED = "random_forest_all_17"
FALLBACK = "random_forest_without_pagevalues_16"
SAMPLE = ROOT / "data/sample/sample_sessions.csv"
EXPECTED = ROOT / "data/sample/sample_sessions_expected.csv"
INVALID = ROOT / "data/sample/invalid_sessions.csv"
APP = ROOT / "app.py"


def validation_sessions() -> pd.DataFrame:
    development, assignments, _ = load_development_splits()
    rows = assignments.loc[assignments["partition"].eq("validation"), "row_index"]
    return development.loc[np.sort(rows.to_numpy())]


class LoadingTests(unittest.TestCase):
    def test_handoff_names_the_selected_model_and_fallback(self):
        specs = model_specs()
        self.assertEqual(specs[SELECTED].role, "selected")
        self.assertEqual(specs[SELECTED].feature_set, "all_17")
        self.assertEqual(specs[FALLBACK].feature_set, "without_pagevalues_16")
        handoff = json.loads(HANDOFF_PATH.read_text())
        self.assertEqual(specs[SELECTED].threshold, handoff["threshold"])

    def test_a_changed_model_file_is_refused_before_unpickling(self):
        spec = model_specs()[SELECTED]
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / spec.artifact
            target.parent.mkdir(parents=True)
            shutil.copyfile(ROOT / spec.artifact, target)
            with target.open("ab") as handle:
                handle.write(b"tampered")
            with self.assertRaisesRegex(ModelIntegrityError, "SHA-256"):
                PurchaseModel.load(SELECTED, root=Path(tmp))

    def test_a_handoff_that_disagrees_with_the_freeze_is_refused(self):
        handoff = json.loads(HANDOFF_PATH.read_text())
        handoff["threshold"] = 0.5
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "handoff.json"
            path.write_text(json.dumps(handoff))
            with self.assertRaisesRegex(ModelIntegrityError, "freeze_manifest"):
                model_specs(path, MANIFEST_PATH)

    def test_learned_categories_match_the_display_contract(self):
        model = PurchaseModel.load()
        support = model.support["categories"]
        for col, levels in model.categories.items():
            contract = support[col]
            if isinstance(contract[0], float):
                contract = [int(v) for v in contract]
            self.assertEqual(sorted(contract), levels, col)


class OfflineParityTests(unittest.TestCase):
    """App predictions must equal the offline PIP-19 scoring of the same file."""

    @classmethod
    def setUpClass(cls):
        cls.validation = validation_sessions()
        cls.frozen = pd.read_csv(PIP23_FROZEN).set_index("model")

    def check_model(self, name):
        model = PurchaseModel.load(name)
        X = self.validation.drop(columns="Revenue")
        result, report = model.predict(X)
        self.assertTrue(report.ok, report.errors)
        offline = load_frozen_model({"artifact": model.spec.artifact})(X)
        np.testing.assert_array_equal(result["purchase_probability"].to_numpy(), offline)

        # The predicted class reproduces PIP-23's frozen validation confusion matrix.
        y = self.validation["Revenue"].to_numpy().astype(bool)
        predicted = result["predicted_class"].eq("purchase").to_numpy()
        counts = {"tp": predicted & y, "fp": predicted & ~y,
                  "fn": ~predicted & y, "tn": ~predicted & ~y}
        for key, mask in counts.items():
            self.assertEqual(int(mask.sum()), int(self.frozen.loc[name, key]), key)
        self.assertTrue(result["threshold"].eq(self.frozen.loc[name, "threshold"]).all())

    def test_selected_model_matches_offline_scores(self):
        self.check_model(SELECTED)

    def test_fallback_model_matches_offline_scores(self):
        self.check_model(FALLBACK)

    def test_csv_round_trip_gives_the_same_scores(self):
        # The app reads uploads as text; the parsed values must score identically.
        model = PurchaseModel.load()
        X = self.validation.drop(columns="Revenue")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.csv"
            X.to_csv(path, index=False)
            result, report = model.predict(read_session_csv(path))
        self.assertTrue(report.ok, report.errors)
        np.testing.assert_array_equal(result["purchase_probability"].to_numpy(),
                                      model.score(X))

    def test_sample_csv_matches_committed_offline_results(self):
        expected = pd.read_csv(EXPECTED)
        for name in (SELECTED, FALLBACK):
            result, report = PurchaseModel.load(name).predict(read_session_csv(SAMPLE))
            self.assertTrue(report.ok, report.errors)
            self.assertEqual(list(result["session_id"]), list(expected["session_id"]))
            np.testing.assert_allclose(result["purchase_probability"],
                                       expected[f"probability__{name}"], rtol=0, atol=1e-12)
            self.assertEqual(list(result["predicted_class"]),
                             list(expected[f"predicted__{name}"]))


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = PurchaseModel.load()
        cls.fallback = PurchaseModel.load(FALLBACK)
        cls.row = read_session_csv(SAMPLE).drop(columns="session_id").iloc[[2]]

    def with_value(self, col, value, model=None):
        frame = self.row.copy()
        frame[col] = value
        return (model or self.model).validate(frame)

    def assert_error(self, report, *fragments):
        self.assertFalse(report.ok)
        text = " ".join(report.errors)
        for fragment in fragments:
            self.assertIn(fragment, text)

    def test_revenue_is_never_required_and_is_ignored(self):
        report = self.model.validate(self.row)
        self.assertTrue(report.ok)
        with_target = self.row.assign(Revenue="TRUE")
        result, report = self.model.predict(with_target)
        self.assertTrue(report.ok)
        self.assertNotIn("Revenue", result.columns)
        self.assertTrue(any("Revenue" in note for note in report.notes))

    def test_fallback_never_asks_for_pagevalues(self):
        self.assertNotIn("PageValues", self.fallback.inputs)
        result, report = self.fallback.predict(self.row.drop(columns="PageValues"))
        self.assertTrue(report.ok, report.errors)
        self.assertNotIn("PageValues", result.columns)
        # A supplied PageValues is ignored, never used, whatever its value.
        ignored, report = self.fallback.predict(self.row.assign(PageValues="999"))
        self.assertEqual(ignored["purchase_probability"].iloc[0],
                         result["purchase_probability"].iloc[0])
        self.assertTrue(any("PageValues was ignored" in note for note in report.notes))

    def test_selected_model_requires_pagevalues(self):
        report = self.model.validate(self.row.drop(columns="PageValues"))
        self.assert_error(report, "Missing required column(s): PageValues")

    def test_values_are_checked_with_clear_messages(self):
        cases = [
            ("Month", "Jan", "'Jan' was not seen in training"),
            ("VisitorType", "returning", "Use one of: New_Visitor, Other, Returning_Visitor"),
            ("Browser", "99", "code 99 was not seen in training"),
            ("BounceRates", "1.4", "must be a fraction between 0 and 1"),
            ("ProductRelated", "7.5", "must be a whole number"),
            ("Administrative", "-2", "is negative"),
            ("ProductRelated_Duration", "three", "is not a number"),
            ("ExitRates", "inf", "is not a finite number"),
            ("PageValues", "", "value is missing"),
            ("Weekend", "maybe", "is not true/false"),
        ]
        for col, value, message in cases:
            with self.subTest(col=col):
                self.assert_error(self.with_value(col, value), f"Row 1, {col}", message)

    def test_typed_values_from_the_form_are_accepted(self):
        values = {"Administrative": 2, "Administrative_Duration": 83.0, "Informational": 0,
                  "Informational_Duration": 0.0, "ProductRelated": 15,
                  "ProductRelated_Duration": 630.0, "BounceRates": 0.0,
                  "ExitRates": 0.003333333, "PageValues": 42.23025869, "SpecialDay": 0.0,
                  "Month": "Dec", "OperatingSystems": 4, "Browser": 1, "Region": 3,
                  "TrafficType": 1, "VisitorType": "Returning_Visitor", "Weekend": True}
        result, report = self.model.predict(pd.DataFrame([values]))
        self.assertTrue(report.ok, report.errors)
        self.assertEqual(list(result.columns[-len(OUTPUT_COLUMNS):]), OUTPUT_COLUMNS)

    def test_invalid_sample_reports_every_row_in_order(self):
        report = self.model.validate(read_session_csv(INVALID))
        self.assertEqual(report.error_count, 9)
        rows = [int(message.split(",")[0].removeprefix("Row ")) for message in report.errors]
        self.assertEqual(rows, list(range(1, 10)))

    def test_missing_and_duplicate_columns(self):
        self.assert_error(self.model.validate(self.row.drop(columns=["Month", "Weekend"])),
                          "Missing required column(s): Month, Weekend")
        duplicated = pd.concat([self.row, self.row[["Month"]]], axis=1)
        self.assert_error(self.model.validate(duplicated), "Duplicate column names: Month")
        self.assert_error(self.model.validate(self.row.iloc[[]]), "at least one session")

    def test_values_above_training_range_warn_but_still_score(self):
        result, report = self.model.predict(self.row.assign(ProductRelated="900"))
        self.assertTrue(report.ok)
        self.assertEqual(len(result), 1)
        self.assertTrue(any("ProductRelated is above" in w for w in report.warnings))


class AppTests(unittest.TestCase):
    def run_app(self):
        app = AppTest.from_file(str(APP), default_timeout=60)
        app.run()
        self.assertFalse(app.exception, app.exception)
        return app

    def test_app_starts_with_the_selected_model_identity(self):
        app = self.run_app()
        sidebar = " ".join(m.value for m in app.sidebar.markdown)
        self.assertIn(SELECTED, sidebar)
        self.assertIn("all_17", sidebar)
        self.assertIn("0.3301", sidebar)

    def test_single_session_prediction(self):
        app = self.run_app()
        app.selectbox[0].set_value("val-8078").run()
        app.button[0].click().run()
        self.assertFalse(app.exception, app.exception)
        values = {m.label: m.value for m in app.metric}
        self.assertEqual(values["Predicted class"], "Purchase")
        self.assertEqual(values["Decision threshold"], "0.330")
        self.assertEqual(values["Estimated purchase probability"], "84.6%")

    def test_switching_to_no_pagevalues_hides_the_input(self):
        app = self.run_app()
        app.sidebar.radio[0].set_value("No").run()
        self.assertFalse(app.exception, app.exception)
        labels = [w.label for w in app.number_input]
        self.assertNotIn("Page value", labels)
        self.assertIn(FALLBACK, " ".join(m.value for m in app.sidebar.markdown))

    def test_influence_is_labeled_global_and_avoids_local_wording(self):
        app = self.run_app()
        text = " ".join(m.value for m in app.markdown)
        self.assertIn("Global influence:", text)
        contract = PurchaseModel.load().contract["influence"]
        source = APP.read_text().lower() + Path(ROOT / "src/inference.py").read_text().lower()
        for phrase in contract["forbidden_wording"]:
            self.assertNotIn(phrase.lower(), source)


if __name__ == "__main__":
    unittest.main()
