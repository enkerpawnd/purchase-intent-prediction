# PIP-12: random forest

Run with `python -m src.train_random_forest` (Python 3.14.8, scikit-learn 1.9.1),
run `rf-0d8a6add728d`, split `split-8b25e438ab683c89`, seed **42**. Models were
fitted on the **8,632 training rows only** and scored on the **1,849 validation
rows only**. The test partition was not scored.

## Short answer

- With all 17 inputs, the random forest ranks purchases better than logistic
  regression: validation AP **0.746 vs 0.664**. On the training CV folds it wins
  on every fold, by **0.090** on average (SD 0.017, range 0.071 to 0.116).
- Without PageValues, the forest still wins, by less: validation AP **0.350 vs
  0.331**, paired CV gain **0.043** (SD 0.017, every fold positive).
- The forest depends on PageValues as much as logistic regression does. Removing
  it drops CV AP from **0.737 to 0.375** (paired drop 0.362, SD 0.028).
- Class weighting did not help AP. The unweighted forest was best for both
  feature sets, and weighting made the probabilities worse (higher Brier).
- These are validation results for comparing candidates, not final performance.

AP (average precision) is the area under the precision-recall curve. A model
that guesses scores the purchase rate, 0.155.

## What was trained

| Setting | Value |
| --- | --- |
| Inputs | `all_17` and `without_pagevalues_16` through the PIP-05 pipeline, no scaling (trees do not need it) |
| Estimator | `sklearn.ensemble.RandomForestClassifier` |
| Trees | 300, `criterion="gini"`, `max_features="sqrt"`, bootstrap samples |
| Depth | `max_depth=None`; tree size is controlled by `min_samples_leaf` instead |
| Grid | `min_samples_leaf` in 1, 5, 20 × `class_weight` in none, `balanced`, `balanced_subsample` (9 settings per feature set) |
| Seed | `random_state=42` |
| Threads | `n_jobs=1`. With several threads, `predict_proba` adds the tree outputs in a varying order, so scores can differ in the last digits between calls. One thread keeps reruns byte-identical. |
| Selected, all 17 | **`min_samples_leaf=5`, unweighted**. Trees average depth 22 (max 30) and 340 leaves. |
| Selected, without PageValues | **`min_samples_leaf=20`, unweighted**. Trees average depth 17 (max 23) and 128 leaves. |
| Runtime | About 80 s for the forest run and 110 s for its PageValues study, 3 min in total (Apple M1 Pro; see `run_log.json`) |

Each feature set was tuned on its own over the same five frozen training CV
folds. The 17-input setting was not reused for the 16-input set.

## Training CV comparison

Mean over five folds, training rows only. Bold marks the selected setting.

| Setting | All 17: AP (SD) | All 17: Brier | Without PV: AP (SD) | Without PV: Brier |
| --- | ---: | ---: | ---: | ---: |
| leaf=1, none | 0.732 (0.021) | 0.073 | 0.359 (0.019) | 0.116 |
| leaf=5, none | **0.737 (0.020)** | 0.075 | 0.372 (0.021) | 0.114 |
| leaf=20, none | 0.723 (0.023) | 0.080 | **0.375 (0.017)** | 0.115 |
| leaf=1, balanced | 0.725 (0.016) | 0.079 | 0.362 (0.015) | 0.130 |
| leaf=5, balanced | 0.717 (0.014) | 0.102 | 0.374 (0.015) | 0.170 |
| leaf=20, balanced | 0.690 (0.006) | 0.121 | 0.371 (0.016) | 0.192 |
| leaf=1, balanced_subsample | 0.731 (0.020) | 0.073 | 0.361 (0.016) | 0.115 |
| leaf=5, balanced_subsample | 0.724 (0.014) | 0.089 | 0.373 (0.015) | 0.146 |
| leaf=20, balanced_subsample | 0.692 (0.006) | 0.113 | 0.374 (0.017) | 0.180 |

- For all 17 inputs, the best unweighted and best weighted settings are 0.006 AP
  apart, well inside the fold SD of about 0.02. Larger leaves with weighting
  lose up to 0.047 AP.
- Without PageValues, every setting with 5 or 20 samples per leaf is within
  0.004 AP. The choice between them is a coin flip, and the rule picked the best
  mean.
- Weighting raises Brier in every row with leaves larger than 1, up to 0.192 vs
  0.115. This matches what PIP-07 found for logistic regression.

## Paired CV results against logistic regression

Each fold scores both models on the same held-out sessions. The logistic
regression numbers are the PIP-09 selected settings for each feature set.

| Fold | RF all 17 | LR all 17 | Difference | RF without PV | LR without PV | Difference |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.760 | 0.679 | 0.081 | 0.358 | 0.320 | 0.038 |
| 1 | 0.732 | 0.645 | 0.087 | 0.368 | 0.297 | 0.071 |
| 2 | 0.705 | 0.611 | 0.094 | 0.377 | 0.334 | 0.042 |
| 3 | 0.741 | 0.669 | 0.071 | 0.369 | 0.342 | 0.027 |
| 4 | 0.745 | 0.630 | 0.116 | 0.403 | 0.368 | 0.035 |
| **Mean (SD)** | **0.737** | **0.647** | **0.090 (0.017)** | **0.375** | **0.332** | **0.043 (0.017)** |

## Validation results

| Model | Inputs | Threshold | AP | ROC-AUC | Brier | Precision | Recall | F1 | TP | FP | FN |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random forest | all 17 | 0.5 | **0.746** | **0.931** | **0.072** | 0.773 | 0.500 | 0.607 | 143 | 42 | 143 |
| Random forest | all 17 | 0.293 (development) | 0.746 | 0.931 | 0.072 | 0.643 | 0.780 | 0.705 | 223 | 124 | 63 |
| Logistic regression | all 17 | 0.5 | 0.664 | 0.901 | 0.120 | 0.522 | 0.759 | 0.618 | 217 | 199 | 69 |
| Logistic regression | all 17 | 0.606 (development) | 0.664 | 0.901 | 0.120 | 0.624 | 0.668 | 0.645 | 191 | 115 | 95 |
| Random forest | without PV | 0.5 | 0.350 | 0.772 | 0.115 | 0.333 | 0.003 | 0.007 | 1 | 2 | 285 |
| Random forest | without PV | 0.214 (development) | 0.350 | 0.772 | 0.115 | 0.339 | 0.598 | 0.433 | 171 | 333 | 115 |
| Logistic regression | without PV | 0.5 | 0.331 | 0.753 | 0.117 | 0.400 | 0.021 | 0.040 | 6 | 9 | 280 |
| Dummy baselines | none | 0.5 | 0.155 | 0.500 | 0.131 | 0 | 0 | 0 | 0 | 0 | 286 |

"Development" thresholds maximise F1 on these same validation rows, so their F1
is optimistic. The final threshold is chosen in PIP-23.

- **Ranking.** Validation agrees with CV: the forest is ahead on both feature
  sets, by more when PageValues is present.
- **Decisions at 0.5.** The forest is cautious. It finds half the purchases
  (143 of 286) but 77% of its purchase predictions are right. Logistic
  regression uses balanced weights, so it flags more sessions: higher recall
  (0.76), lower precision (0.52). The F1 values at 0.5 are close (0.607 vs 0.618).
- **Without PageValues** the forest almost never reaches 0.5 (3 sessions
  flagged). Its ranking (AP 0.35) is much better than its 0.5 decisions suggest.

![Validation precision-recall and reliability](../results/random_forest/validation_curves.png)

## Probability quality (preliminary)

The unweighted forest has the best Brier score so far (0.072 vs 0.120 for
weighted logistic regression). The reliability bins show it **underestimates**
in the middle and upper range, the opposite of weighted logistic regression:

| Predicted | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sessions | 1,150 | 260 | 98 | 81 | 75 | 78 | 69 | 27 | 11 |
| Mean predicted | 0.04 | 0.14 | 0.25 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.82 |
| Observed rate | 0.02 | 0.11 | 0.21 | 0.48 | 0.51 | 0.68 | 0.77 | 0.96 | 1.00 |

Forests average many trees, which pulls scores toward the middle, so no session
scores above 0.9. Calibration on the OOF scores (PIP-16) should fix much of
this. The bins above 0.7 hold only 38 sessions, so treat them as rough.

## PageValues dependence (PIP-09 design)

The same `run_study` from PIP-09 was run with the forest and the same 9-setting
grid, tuned separately for each input variant. Results are in
`results/pagevalues/random_forest/`.

| Variant | Selected | CV AP mean (SD) | Paired drop vs all 17 | Validation AP |
| --- | --- | ---: | ---: | ---: |
| All 17 | leaf=5, none | 0.737 (0.020) | — | 0.746 |
| Without PageValues | leaf=20, none | 0.375 (0.017) | 0.362 (SD 0.028) | 0.350 |
| PageValues only | leaf=20, balanced_subsample | 0.611 (0.027) | 0.126 (SD 0.018) | 0.636 |

| Group | Sessions | Purchases | Purchase rate | All 17 AP | Without PV AP | PV only AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 1,849 | 286 | 15.5% | 0.746 | 0.350 | 0.636 |
| PageValues = 0 | 1,453 | 53 | 3.6% | 0.158 | 0.096 | 0.036 |
| PageValues > 0 | 396 | 233 | 58.8% | 0.818 | 0.670 | 0.746 |

How this compares with logistic regression:

- **The other 16 inputs add more in the forest.** On top of PageValues alone
  they add 0.126 CV AP, vs 0.030 for logistic regression. Most of the forest's
  gain over logistic regression comes from combining PageValues with the other
  inputs, not from PageValues alone (0.611 vs 0.617 for the two models).
- **When PageValues > 0**, the forest gets AP 0.818 vs 0.759 for logistic
  regression. Here it uses the other inputs to sort sessions that both have a
  page value.
- **When PageValues = 0**, the forest ranks slightly better than logistic
  regression (AP 0.158 vs 0.133, floor 0.036) but at 0.5 flags none of these
  sessions, so it misses all 53 purchases in this group.
- Permutation importance agrees: shuffling PageValues costs 0.515 of the 0.746
  validation AP. Month (0.028), BounceRates (0.019) and ExitRates (0.017) come
  next.

This measures dependence, not leakage. PIP-15 compares all three model families.

## OOF predictions for PIP-16

`oof_predictions.csv` holds out-of-fold scores for every training session: each
score comes from the model fitted on the other four folds. It has the best
setting of each weighting (none, balanced, balanced_subsample) for both feature
sets, 6 × 8,632 rows, with `selected` marking the chosen one. PIP-16 can fit
calibrators on these without touching validation. The file is 6.6 MB, so it is
git-ignored; rerun the script to rebuild it (byte-identical).

## Limits

- One small grid. Wider tuning (tree count, `max_features`, depth) is PIP-14.
- Validation results are for comparing candidates, not final performance.
- Five CV folds give a rough spread, not a confidence interval.
- The saved forests are large (16 MB for all 17 inputs, 6 MB without
  PageValues). That is fine for the Streamlit app but worth knowing.

## Outputs and reproduction

```bash
python -m src.baselines            # dummy results the comparison reads
python -m src.train_logistic       # PIP-07 results the comparison reads
python -m src.pagevalues_study     # PIP-09 logistic results the comparison reads
python -m src.train_random_forest
python -m unittest tests.test_train_random_forest
```

Files in `results/random_forest/` start with `run_id`, `split_id` and `seed`:

| File | Contents |
| --- | --- |
| `comparison.csv` | Validation table: forest and logistic regression for both feature sets, plus the dummies |
| `metrics.csv`, `predictions.csv`, `confusion_matrices.csv`, `results.json` | Standard PIP-06 outputs. `results.json` also records the fitted tree depths and leaf counts |
| `cv_summary.csv`, `cv_folds.csv` | Every grid setting per feature set, per fold and averaged |
| `paired_cv_vs_logistic.csv` | Per-fold AP for both models and the difference |
| `oof_predictions.csv` | OOF training scores for PIP-16 (git-ignored, rebuilt by the script) |
| `reliability.csv`, `validation_curves.png` | Ten reliability bins per feature set; PR and reliability curves vs logistic regression |
| `run_log.json` | Runtimes; the only file that changes between reruns |

The fitted pipelines are saved to the ignored `models/random_forest/<feature_set>.joblib`
and `models/pagevalues/random_forest/<variant>.joblib`. The run checks that each
reloaded pipeline gives identical validation scores. Only load trusted joblib files.
