# check the PIP-17 error analysis: subgroups, stability flags, examples, influence, contract, isolation

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.analyze_errors import (
    MONTH_ORDER,
    VISITOR_ORDER,
    error_examples,
    group_metrics,
    parse_setting,
    run_analysis,
    stability,
    subgroup_table,
)
from src.feature_sets import FEATURE_SETS
from src.split_data import DEFAULT_SPLIT_DIR

SHORTLISTED = {"random_forest_all_17", "xgboost_all_17",
               "random_forest_without_pagevalues_16", "xgboost_without_pagevalues_16"}


class HelperTests(unittest.TestCase):
    def test_stability_rule(self):
        self.assertEqual(stability(22, 0), "single_class")
        self.assertEqual(stability(30, 30), "single_class")
        self.assertEqual(stability(40, 15), "unstable")  # too few sessions
        self.assertEqual(stability(62, 9), "unstable")  # too few purchases
        self.assertEqual(stability(500, 495), "unstable")  # too few non-purchases
        self.assertEqual(stability(288, 28), "ok")

    def test_single_class_group_has_counts_but_no_ranking_metrics(self):
        y = np.zeros(22, dtype=bool)
        row = group_metrics(y, np.linspace(0, 0.6, 22), 0.5, total_fn=10, total_fp=10)
        self.assertEqual((row["n"], row["purchases"], row["fp"]), (22, 0, 4))
        self.assertTrue(np.isnan(row["average_precision"]) and np.isnan(row["roc_auc"]))
        self.assertTrue(np.isnan(row["recall"]))
        self.assertEqual(row["stability"], "single_class")

    def test_no_predicted_purchases_reports_precision_zero(self):
        y = np.array([True, False, False])
        row = group_metrics(y, np.array([0.1, 0.2, 0.3]), 0.5, total_fn=1, total_fp=0)
        self.assertEqual((row["precision"], row["recall"], row["fn"]), (0.0, 0.0, 1))

    def test_parse_setting_reads_pip14_labels(self):
        self.assertEqual(
            parse_setting("class_weight=none, max_depth=10, max_features=0.5, "
                          "min_samples_leaf=20"),
            {"class_weight": None, "max_depth": 10, "max_features": 0.5,
             "min_samples_leaf": 20})
        self.assertEqual(parse_setting("max_features=sqrt")["max_features"], "sqrt")

    def test_subgroups_keep_fixed_order_and_sum_to_overall(self):
        frame = pd.DataFrame({
            "Revenue": [True, False, True, False, False, True],
            "Month": ["Nov", "Feb", "May", "Nov", "Feb", "Nov"],
            "VisitorType": ["New_Visitor", "Returning_Visitor", "Other",
                            "Returning_Visitor", "New_Visitor", "Returning_Visitor"],
            "PageValues": [5.0, 0.0, 0.0, 3.0, 0.0, 0.0],
            "score__m": [0.9, 0.1, 0.4, 0.7, 0.2, 0.3],
        })
        table = subgroup_table(frame, ["m"], {"m": {"reference_0.5": 0.5}})
        months = table.loc[table["grouping"].eq("Month"), "group"].tolist()
        self.assertEqual(months, [m for m in MONTH_ORDER if m in {"Nov", "Feb", "May"}])
        for grouping in ("Month", "VisitorType", "PageValues"):
            part = table.loc[table["grouping"].eq(grouping), ["n", "tp", "fp", "fn", "tn"]]
            overall = table.loc[table["grouping"].eq("overall"), ["n", "tp", "fp", "fn", "tn"]]
            self.assertTrue((part.sum() == overall.iloc[0]).all())
        self.assertTrue(table["stability"].ne("ok").all())  # every group here is tiny

    def test_examples_are_the_most_confident_errors(self):
        frame = pd.DataFrame({"row_index": range(20), "Revenue": [True, False] * 10,
                              "score__m": np.linspace(0.01, 0.99, 20)})
        for column in FEATURE_SETS["all_17"]:
            frame[column] = 0
        out = error_examples(frame, "m", {"reference_0.5": 0.5})
        fp = out.loc[out["error_type"].eq("false_positive"), "purchase_score"]
        fn = out.loc[out["error_type"].eq("false_negative"), "purchase_score"]
        self.assertTrue(fp.is_monotonic_decreasing and fn.is_monotonic_increasing)
        self.assertEqual(fp.iloc[0], frame.loc[~frame["Revenue"], "score__m"].max())
        self.assertEqual(fn.iloc[0], frame.loc[frame["Revenue"], "score__m"].min())


class AnalysisRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        read_csv = pd.read_csv

        def guarded(source, *args, **kwargs):
            if Path(str(source)).name == "test.csv":
                raise AssertionError("PIP-17 read the test manifest.")
            return read_csv(source, *args, **kwargs)

        cls.temp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.temp.name) / "error_analysis"
        with patch("pandas.read_csv", guarded):
            cls.result = run_analysis(output_dir=cls.out)
        cls.subgroups = pd.read_csv(cls.out / "subgroup_errors.csv")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_all_checks_pass_and_refit_matches_pip14(self):
        self.assertTrue(all(self.result["checks"].values()), self.result["checks"])
        self.assertTrue(self.result["checks"]["refits_match_pip14_validation_scores"])

    def test_only_shortlisted_models_on_validation_rows(self):
        self.assertEqual(set(self.subgroups["model"]), SHORTLISTED)
        examples = pd.read_csv(self.out / "error_examples.csv")
        validation = pd.read_csv(DEFAULT_SPLIT_DIR / "validation.csv")["row_index"]
        self.assertTrue(set(examples["row_index"]) <= set(validation))
        overall = self.subgroups.loc[self.subgroups["grouping"].eq("overall")]
        self.assertTrue(overall["n"].eq(1849).all() and overall["purchases"].eq(286).all())

    def test_required_groupings_with_totals_and_purchase_counts(self):
        sub = self.subgroups.loc[self.subgroups["model"].eq("random_forest_all_17")
                                 & self.subgroups["threshold_rule"].eq("reference_0.5")]
        self.assertEqual(set(sub["grouping"]), {"overall", "Month", "VisitorType", "PageValues"})
        visitors = sub.loc[sub["grouping"].eq("VisitorType"), "group"].tolist()
        self.assertEqual(visitors, VISITOR_ORDER)
        pv = sub.loc[sub["grouping"].eq("PageValues")].set_index("group")
        self.assertEqual((pv.loc["= 0", "n"], pv.loc["= 0", "purchases"]), (1453, 53))
        self.assertEqual((pv.loc["> 0", "n"], pv.loc["> 0", "purchases"]), (396, 233))

    def test_tiny_and_single_class_groups_are_flagged(self):
        sub = self.subgroups.set_index(["model", "threshold_rule", "grouping", "group"])
        feb = sub.loc[("random_forest_all_17", "reference_0.5", "Month", "Feb")]
        self.assertEqual(feb["stability"], "single_class")
        self.assertTrue(np.isnan(feb["average_precision"]))
        other = sub.loc[("random_forest_all_17", "reference_0.5", "VisitorType", "Other")]
        self.assertEqual(other["stability"], "unstable")
        self.assertNotIn("rank", self.subgroups.columns)

    def test_influence_covers_each_models_own_original_inputs(self):
        influence = pd.read_csv(self.out / "global_influence.csv")
        for model, rows in influence.groupby("model"):
            inputs = rows["inputs"].iloc[0]
            self.assertEqual(set(rows["feature"]), set(FEATURE_SETS[inputs]))
            self.assertEqual(rows.sort_values("rank")["ap_drop_mean"].tolist(),
                             sorted(rows["ap_drop_mean"], reverse=True))
        encoded = pd.read_csv(self.out / "encoded_feature_map.csv")
        self.assertEqual(encoded.groupby("feature_set").size().to_dict(),
                         {"all_17": 74, "without_pagevalues_16": 73})
        month = encoded.loc[encoded["encoded_column"].eq("categorical__Month_Nov")].iloc[0]
        self.assertEqual((month["original_input"], month["category_level"]), ("Month", "Nov"))

    def test_correlated_pairs_compare_joint_and_individual_shuffles(self):
        corr = pd.read_csv(self.out / "correlated_inputs.csv")
        self.assertEqual(len(corr), 8)  # 4 pairs x 2 feature sets
        self.assertTrue(np.allclose(corr["sum_alone_ap_drop"],
                                    corr["alone_1_ap_drop"] + corr["alone_2_ap_drop"]))

    def test_display_contract_claims_only_global_influence(self):
        contract = json.loads((self.out / "display_contract.json").read_text())
        influence = contract["influence"]
        self.assertEqual(influence["type"], "global")
        self.assertFalse(influence["local_explanations_supported"])
        self.assertIn("does not explain this particular prediction",
                      influence["required_label"])
        no_pv = [i["input"] for i in influence["by_feature_set"]["without_pagevalues_16"]["inputs"]]
        self.assertNotIn("PageValues", no_pv)
        self.assertIn("one website", contract["scope_statement"])
        self.assertIn("pagevalues_zero", contract["input_warnings"])


if __name__ == "__main__":
    unittest.main()
