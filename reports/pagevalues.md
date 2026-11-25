# PIP-09: how much logistic regression depends on PageValues

Run on **2026-12-05** with `python -m src.pagevalues_study` (Python 3.14.8,
scikit-learn 1.9.1), split `split-8b25e438ab683c89`, seed **42**. Models were
fitted on the **8,632 training rows only** and scored on the **1,849 validation
rows only**. The test partition was not scored.

## Short answer

Logistic regression leans almost entirely on PageValues.

- Removing PageValues cuts training CV AP from **0.647 to 0.332**. The paired
  per-fold drop is **0.315** (SD 0.043, range 0.262 to 0.359 over 5 folds).
- PageValues alone reaches CV AP **0.617**, 95% of the full model. The other
  16 inputs add **0.030** AP on top of it (SD 0.019, every fold positive).
- Without PageValues the model is still better than guessing: AP 0.332 vs
  the 0.155 dummy floor.

This measures **dependence**. It does not show that PageValues is computed after
the purchase. Whether it is known in time for a live prediction is a separate
question about how the value is collected (see
[feature availability](feature_availability.md)).

## What was run

Three input variants, each tuned on its own over the same five frozen training
CV folds with the PIP-07 grid (C in 0.01, 0.1, 1, 10 × unweighted / balanced).
The 17-input settings were not reused for the other variants.

| Variant | Inputs | Selected setting |
| --- | --- | --- |
| All 17 | every input (PIP-07 pipeline) | C=0.1, balanced |
| Without PageValues | 16 inputs, same preprocessing | C=0.1, unweighted |
| PageValues only | PageValues, standardized | C=0.01, unweighted |

The all-17 run reproduces PIP-07 exactly (same setting, validation AP 0.6644).
All 120 CV fits and 3 final fits converged. AP (average precision) is the area
under the precision-recall curve; for a model that guesses, it equals the
purchase rate.

## Paired training CV results

Each fold scores all three variants on the same held-out sessions, so the
differences are paired.

| Fold | All 17 | Without PV | PV only | All 17 − without PV | All 17 − PV only |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.679 | 0.320 | 0.672 | 0.359 | 0.007 |
| 1 | 0.645 | 0.297 | 0.631 | 0.348 | 0.014 |
| 2 | 0.611 | 0.334 | 0.577 | 0.277 | 0.035 |
| 3 | 0.669 | 0.342 | 0.626 | 0.328 | 0.043 |
| 4 | 0.630 | 0.368 | 0.577 | 0.262 | 0.052 |
| **Mean (SD)** | **0.647 (0.028)** | **0.332 (0.026)** | **0.617 (0.040)** | **0.315 (0.043)** | **0.030 (0.019)** |

## Validation results (threshold 0.5)

| Variant | AP | ROC-AUC | Brier | Precision | Recall | F1 | Predicted purchases |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All 17 | **0.664** | **0.901** | 0.120 | 0.522 | 0.759 | **0.618** | 416 |
| Without PageValues | 0.331 | 0.753 | 0.117 | 0.400 | 0.021 | 0.040 | 15 |
| PageValues only | 0.646 | 0.870 | **0.090** | **0.788** | 0.325 | 0.460 | 118 |
| Dummy floor (PIP-06) | 0.155 | 0.500 | 0.131 | 0 | 0 | 0 | 0 |

Validation agrees with CV. Two points about the 0.5 threshold:

- The no-PageValues model almost never reaches 0.5, so it flags 15 sessions and
  finds 6 of 286 purchases. Its ranking (AP 0.33) is much better than its
  0.5 decisions suggest. A lower threshold would help, but any threshold tuned
  here would be a development value; that choice belongs to PIP-16/PIP-23.
- Brier scores mix two effects. The all-17 model uses balanced class weights,
  which push probabilities up (see [PIP-07](logistic_regression.md)), so its
  Brier is worse than the unweighted PageValues-only model.

## Sessions with PageValues = 0

PageValues is zero for 79% of validation sessions. Those sessions rarely end in
a purchase, so the no-skill AP is very different in each group.

| Group | Sessions | Purchases | Purchase rate | All 17 AP | Without PV AP | PV only AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 1,849 | 286 | 15.5% | 0.664 | 0.331 | 0.646 |
| PageValues = 0 | 1,453 | 53 | 3.6% | **0.133** | 0.101 | 0.036 |
| PageValues > 0 | 396 | 233 | 58.8% | 0.759 | 0.675 | 0.757 |

ROC-AUC and threshold results for each group are in `validation_by_group.csv`.

- **When PageValues is zero**, the full model still ranks sessions better than
  chance: AP 0.133 vs a 0.036 floor, ROC-AUC 0.80. At 0.5 it finds 18 of the 53
  purchases, with 91 false alarms. The PageValues-only model gives every one of
  these sessions the same score, so it cannot rank them at all (AP 0.036,
  ROC-AUC 0.50).
- **When PageValues is positive**, PageValues alone does as well as all 17
  inputs (0.757 vs 0.759). The other inputs add almost nothing here.
- So the 0.03 AP that the other inputs add comes mostly from sorting the
  zero-PageValues sessions, where purchases are rare.

## Permutation importance (all-17 model, validation)

Each input's validation column was shuffled 20 times (seed 42) and the drop in
AP recorded. A bigger drop means the model relies more on that input.

| Input | AP drop (mean) | SD |
| --- | ---: | ---: |
| PageValues | **0.439** | 0.007 |
| Month | 0.032 | 0.006 |
| ExitRates | 0.012 | 0.006 |
| BounceRates | 0.004 | 0.004 |
| every other input | < 0.002 | |

Shuffling PageValues costs 0.44 of the model's 0.66 AP. No other input costs
more than 0.03. This agrees with the paired drop above.

## Limits

- One model family. Random forest and XGBoost (PIP-12/13) may recover more of
  the signal from the other 16 inputs; PIP-15 compares them.
  The random forest results are now in `results/pagevalues/random_forest/`
  (see [PIP-12](random_forest.md#pagevalues-dependence-pip-09-design)), and the
  XGBoost results in `results/pagevalues/xgboost/`
  (see [PIP-13](xgboost.md#pagevalues-dependence-pip-09-design)).
  [PIP-15](pagevalues_analysis.md) compares all three tuned families.
- Validation results are for comparing candidates, not final performance.
- Five CV folds give a rough spread, not a confidence interval.

## Outputs and reproduction

```bash
python -m src.pagevalues_study
python -m unittest tests.test_pagevalues_study
```

Files in `results/pagevalues/logistic_regression/` start with `run_id`,
`split_id` and `seed`:

| File | Contents |
| --- | --- |
| `summary.csv` | One row per variant: selected setting, CV AP mean/SD, paired drop vs all 17, validation metrics at 0.5 |
| `paired_cv.csv` | Per-fold AP for each variant and the paired differences |
| `validation_by_group.csv` | Validation metrics and confusion counts for all / PV = 0 / PV > 0 |
| `permutation_importance.csv` | AP drop for each of the 17 inputs |
| `cv_settings.csv` | Every grid setting per variant, with the selected one marked |
| `pagevalues.png` | Paired CV AP, subgroup AP and permutation importance |
| `results.json` | Run configuration, selected settings, paired-drop summary, checks |
| `run_log.json` | Runtime (~10 s); the only file that changes between reruns |

The fitted pipelines are saved to the ignored
`models/pagevalues/logistic_regression/<variant>.joblib`, and the run checks that
each reloaded pipeline gives identical validation scores.

**For PIP-12/13:** call `run_study("random_forest", make_pipeline, settings)`
with a `make_pipeline(setting, variant)` that returns an unfitted pipeline. Use
`make_model_pipeline(..., scale_numeric=False)` for the 17- and 16-input variants
and `pagevalues_only_pipeline(estimator)` for the PageValues-only one. The
same files then land in `results/pagevalues/random_forest/`.
