# PIP-13: XGBoost

Run with `python -m src.train_xgboost` (Python 3.14.8, XGBoost 3.4.1,
scikit-learn 1.9.1), run `xgb-074a82a50b74`, split `split-8b25e438ab683c89`,
seed **42**. Models were fitted on the **8,632 training rows only** and scored on
the **1,849 validation rows only**. The test partition was not scored.

## Short answer

- With all 17 inputs, XGBoost and the random forest are tied. Validation AP is
  **0.756 vs 0.746**, but on the training CV folds the paired gain is only
  **0.005** (SD 0.010), and XGBoost wins on 3 of 5 folds. Both beat logistic
  regression clearly: paired CV gain **0.094** (SD 0.019, every fold positive).
- Without PageValues, XGBoost and the forest are again tied: CV AP **0.372 vs
  0.375** (paired difference -0.003, SD 0.013). Validation AP is 0.359 vs 0.350.
- XGBoost depends on PageValues as much as the other two models. Removing it
  drops CV AP from **0.741 to 0.372** (paired drop 0.369, SD 0.025).
- `scale_pos_weight = 1` (no weighting) was best for both feature sets.
  Weighting by the negative/positive ratio did not raise AP and made the
  probabilities worse (higher Brier).
- XGBoost has the best probabilities so far: validation Brier **0.067**, vs
  0.072 for the forest and 0.120 for logistic regression.
- These are validation results for comparing candidates, not final performance.

AP (average precision) is the area under the precision-recall curve. A model
that guesses scores the purchase rate, 0.155.

## What was trained

| Setting | Value |
| --- | --- |
| Inputs | `all_17` and `without_pagevalues_16` through the PIP-05 pipeline, no scaling (trees do not need it) |
| Estimator | `xgboost.XGBClassifier`, `objective="binary:logistic"`, `tree_method="hist"` |
| Trees | 300 trees, learning rate 0.05 |
| Sampling | 80% of rows (`subsample=0.8`) and 80% of inputs (`colsample_bytree=0.8`) per tree |
| Regularization | `reg_lambda=1`, `reg_alpha=0`, `min_child_weight=1`, `gamma=0` (XGBoost defaults, recorded explicitly) |
| Grid | `max_depth` in 2, 4, 6 × `scale_pos_weight` in 1, 5.46 (6 settings per feature set) |
| Weighting | 5.46 is the training partition's non-purchase / purchase ratio (7,296 / 1,336) |
| Early stopping | None. The tree count is fixed, so no data is used to decide when to stop and validation never affects training. |
| Seed | `random_state=42` |
| Threads | `n_jobs=1`. On this data one thread took about half the time of several, and it keeps reruns byte-identical. |
| Selected, all 17 | **`max_depth=4`, `scale_pos_weight=1`** |
| Selected, without PageValues | **`max_depth=4`, `scale_pos_weight=1`** |
| Runtime | About 15 s for the XGBoost run and 19 s for its PageValues study (Apple M1 Pro; see `run_log.json`) |

Each feature set was tuned on its own over the same five frozen training CV
folds. Both happened to pick the same setting. The run checks that all 300 trees
were built for each final model.

## Training CV comparison

Mean over five folds, training rows only. Bold marks the selected setting.

| Setting | All 17: AP (SD) | All 17: Brier | Without PV: AP (SD) | Without PV: Brier |
| --- | ---: | ---: | ---: | ---: |
| depth 2, unweighted | 0.734 (0.022) | 0.071 | 0.368 (0.024) | 0.114 |
| depth 4, unweighted | **0.741 (0.019)** | 0.071 | **0.372 (0.021)** | 0.114 |
| depth 6, unweighted | 0.735 (0.026) | 0.072 | 0.358 (0.016) | 0.116 |
| depth 2, weighted 5.46 | 0.723 (0.022) | 0.107 | 0.364 (0.019) | 0.194 |
| depth 4, weighted 5.46 | 0.740 (0.021) | 0.096 | 0.368 (0.018) | 0.175 |
| depth 6, weighted 5.46 | 0.733 (0.024) | 0.086 | 0.353 (0.017) | 0.154 |

- Every setting is within 0.018 AP of the best for all 17 inputs, and within
  0.019 without PageValues. The fold SD is about 0.02, so depth matters little.
- At depth 4, weighting changes AP by only 0.001 (all 17) and 0.004 (without
  PV), but raises Brier from 0.071 to 0.096 and from 0.114 to 0.175. This
  matches PIP-07 and PIP-12: weighting pushes probabilities too high.

## Paired CV results against the other models

Each fold scores all three models on the same held-out sessions. The random
forest and logistic regression numbers are their PIP-09 selected settings for
each feature set.

| Fold | XGB all 17 | RF all 17 | LR all 17 | XGB − RF | XGB − LR |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.767 | 0.760 | 0.679 | 0.007 | 0.088 |
| 1 | 0.748 | 0.732 | 0.645 | 0.016 | 0.103 |
| 2 | 0.716 | 0.705 | 0.611 | 0.011 | 0.105 |
| 3 | 0.734 | 0.741 | 0.669 | -0.007 | 0.064 |
| 4 | 0.742 | 0.745 | 0.630 | -0.004 | 0.112 |
| **Mean (SD)** | **0.741** | **0.737** | **0.647** | **0.005 (0.010)** | **0.094 (0.019)** |

| Fold | XGB without PV | RF without PV | LR without PV | XGB − RF | XGB − LR |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.362 | 0.358 | 0.320 | 0.004 | 0.042 |
| 1 | 0.375 | 0.368 | 0.297 | 0.007 | 0.077 |
| 2 | 0.352 | 0.377 | 0.334 | -0.025 | 0.017 |
| 3 | 0.365 | 0.369 | 0.342 | -0.004 | 0.023 |
| 4 | 0.407 | 0.403 | 0.368 | 0.004 | 0.039 |
| **Mean (SD)** | **0.372** | **0.375** | **0.332** | **-0.003 (0.013)** | **0.040 (0.024)** |

The XGBoost vs forest differences change sign across folds and are smaller than
their SD. The two tree models rank purchases about equally well.

## Validation results

| Model | Inputs | Threshold | AP | ROC-AUC | Brier | Precision | Recall | F1 | TP | FP | FN |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | all 17 | 0.5 | **0.756** | **0.938** | **0.067** | 0.728 | 0.619 | 0.669 | 177 | 66 | 109 |
| XGBoost | all 17 | 0.377 (development) | 0.756 | 0.938 | 0.067 | 0.706 | 0.713 | 0.710 | 204 | 85 | 82 |
| Random forest | all 17 | 0.5 | 0.746 | 0.931 | 0.072 | 0.773 | 0.500 | 0.607 | 143 | 42 | 143 |
| Random forest | all 17 | 0.293 (development) | 0.746 | 0.931 | 0.072 | 0.643 | 0.780 | 0.705 | 223 | 124 | 63 |
| Logistic regression | all 17 | 0.5 | 0.664 | 0.901 | 0.120 | 0.522 | 0.759 | 0.618 | 217 | 199 | 69 |
| XGBoost | without PV | 0.5 | 0.359 | 0.781 | 0.114 | 0.438 | 0.098 | 0.160 | 28 | 36 | 258 |
| XGBoost | without PV | 0.204 (development) | 0.359 | 0.781 | 0.114 | 0.336 | 0.643 | 0.442 | 184 | 363 | 102 |
| Random forest | without PV | 0.5 | 0.350 | 0.772 | 0.115 | 0.333 | 0.003 | 0.007 | 1 | 2 | 285 |
| Logistic regression | without PV | 0.5 | 0.331 | 0.753 | 0.117 | 0.400 | 0.021 | 0.040 | 6 | 9 | 280 |
| Dummy baselines | none | 0.5 | 0.155 | 0.500 | 0.131 | 0 | 0 | 0 | 0 | 0 | 286 |

"Development" thresholds maximise F1 on these same validation rows, so their F1
is optimistic. The final threshold is chosen in PIP-23. `comparison.csv` holds
every row, including the development thresholds for the forest and logistic
regression.

- **Ranking.** Validation agrees with CV: XGBoost is slightly ahead of the
  forest on both feature sets (0.010 and 0.008 AP), well inside the CV spread.
- **Decisions at 0.5.** XGBoost finds more purchases than the forest (177 vs 143
  of 286) at a small cost in precision (0.73 vs 0.77). Its F1 at 0.5 (0.669) is
  the best so far, because its scores are less squeezed toward the middle.
- **Without PageValues** XGBoost still flags few sessions at 0.5 (64), but
  more than the forest (3). At the development thresholds the two tree models
  have nearly the same F1 (0.442 vs 0.433).

![Validation precision-recall and reliability](../results/xgboost/validation_curves.png)

## Probability quality (preliminary)

Unweighted XGBoost has the lowest Brier score so far (0.067). Unlike the
forest, it uses the full 0 to 1 range: 47 sessions score above 0.9, and 46 of
them were purchases.

| Predicted | 0–0.1 | 0.1–0.2 | 0.2–0.3 | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sessions | 1,291 | 136 | 96 | 47 | 36 | 47 | 58 | 50 | 41 | 47 |
| Mean predicted | 0.02 | 0.14 | 0.24 | 0.35 | 0.44 | 0.55 | 0.65 | 0.75 | 0.85 | 0.94 |
| Observed rate | 0.02 | 0.18 | 0.23 | 0.38 | 0.61 | 0.62 | 0.59 | 0.66 | 0.85 | 0.98 |

The bins below 0.4 and above 0.8 sit close to the diagonal. The middle bins
wander by up to 0.17, but each holds only 36 to 58 sessions, so that is partly
noise. PIP-16 can check whether calibration on the OOF scores helps.

## PageValues dependence (PIP-09 design)

The same `run_study` from PIP-09 was run with XGBoost and the same 6-setting
grid, tuned separately for each input variant. Results are in
`results/pagevalues/xgboost/`.

| Variant | Selected | CV AP mean (SD) | Paired drop vs all 17 | Validation AP |
| --- | --- | ---: | ---: | ---: |
| All 17 | depth 4, unweighted | 0.741 (0.019) | — | 0.756 |
| Without PageValues | depth 4, unweighted | 0.372 (0.021) | 0.369 (SD 0.025) | 0.359 |
| PageValues only | depth 2, weighted 5.46 | 0.614 (0.035) | 0.128 (SD 0.023) | 0.632 |

| Group | Sessions | Purchases | Purchase rate | All 17 AP | Without PV AP | PV only AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 1,849 | 286 | 15.5% | 0.756 | 0.359 | 0.632 |
| PageValues = 0 | 1,453 | 53 | 3.6% | 0.180 | 0.091 | 0.036 |
| PageValues > 0 | 396 | 233 | 58.8% | 0.825 | 0.694 | 0.741 |

How this compares with the other two models:

| Model | CV AP, all 17 | CV AP, without PV | Paired drop | CV AP, PV only | Others add on top of PV |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.647 | 0.332 | 0.315 | 0.617 | 0.030 |
| Random forest | 0.737 | 0.375 | 0.362 | 0.611 | 0.126 |
| XGBoost | 0.741 | 0.372 | 0.369 | 0.614 | 0.128 |

- **The two tree models behave alike.** Both get about 0.13 AP from combining
  PageValues with the other 16 inputs, vs 0.03 for logistic regression. That
  is where their gain over logistic regression comes from.
- **When PageValues = 0**, XGBoost ranks a little better than the others (AP
  0.180 vs 0.158 forest and 0.133 logistic regression, floor 0.036), but at 0.5
  it flags none of these sessions and misses all 53 purchases.
- **When PageValues > 0**, XGBoost gets AP 0.825 vs 0.818 for the forest and
  0.759 for logistic regression.
- Permutation importance agrees: shuffling PageValues costs 0.548 of the 0.756
  validation AP. Month (0.046), ExitRates (0.026) and BounceRates (0.021) come
  next, the same order as the forest.

This measures dependence, not leakage. PIP-15 compares all three model families.

## OOF predictions for PIP-16

`oof_predictions.csv` holds out-of-fold scores for every training session: each
score comes from the model fitted on the other four folds. It has the best
setting of each weighting (unweighted and weighted 5.46) for both feature sets,
4 × 8,632 rows, with `selected` marking the chosen one. PIP-16 can fit
calibrators on these without touching validation. The file is 4.8 MB, so it is
git-ignored; rerun the script to rebuild it (byte-identical).

## Limits

- One small grid with a fixed learning rate and tree count. Wider tuning
  (learning rate, tree count with early stopping on a slice of each training
  fold, sampling rates) is PIP-14.
- The weighted setting uses the ratio from the whole training partition, not
  from each CV fold's training part. The fold ratios differ from 5.46 only in
  the second decimal, so this does not change the comparison.
- Validation results are for comparing candidates, not final performance.
- Five CV folds give a rough spread, not a confidence interval.
- The saved XGBoost pipelines are small (0.5 MB each), vs 16 MB for the forest.

## Outputs and reproduction

On macOS, XGBoost needs the OpenMP runtime first: `brew install libomp`.

```bash
python -m src.baselines            # dummy results the comparison reads
python -m src.train_logistic       # PIP-07 results the comparison reads
python -m src.pagevalues_study     # PIP-09 logistic results the comparison reads
python -m src.train_random_forest  # PIP-12 results the comparison reads
python -m src.train_xgboost
python -m unittest tests.test_train_xgboost
```

Files in `results/xgboost/` start with `run_id`, `split_id` and `seed`:

| File | Contents |
| --- | --- |
| `comparison.csv` | Validation table: XGBoost, random forest and logistic regression for both feature sets, plus the dummies |
| `metrics.csv`, `predictions.csv`, `confusion_matrices.csv`, `results.json` | Standard PIP-06 outputs. `results.json` also records every parameter, the weighting ratio, library versions and the number of trees built |
| `cv_summary.csv`, `cv_folds.csv` | Every grid setting per feature set, per fold and averaged |
| `paired_cv.csv` | Per-fold AP for all three models and the XGBoost differences |
| `oof_predictions.csv` | OOF training scores for PIP-16 (git-ignored, rebuilt by the script) |
| `reliability.csv`, `validation_curves.png` | Ten reliability bins per feature set; PR and reliability curves vs the forest and logistic regression |
| `run_log.json` | Runtimes; the only file that changes between reruns |

The fitted pipelines are saved to the ignored `models/xgboost/<feature_set>.joblib`
and `models/pagevalues/xgboost/<variant>.joblib`. The run checks that each
reloaded pipeline gives identical validation scores. Only load trusted joblib files.
