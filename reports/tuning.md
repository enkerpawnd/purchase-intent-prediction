# PIP-14: Tuning each model for each feature set

Run with `python -m src.tune_models` (Python 3.14.8, scikit-learn 1.9.1,
XGBoost 3.4.1), run `tune-d12e5dcd4834`, split `split-8b25e438ab683c89`, seed
**42**. All settings were chosen on the **five frozen training CV folds** (8,632
training rows). Validation (1,849 rows) was scored once per chosen model, for
reference only. The test partition was not scored.

## Short answer

- **With all 17 inputs, the random forest and XGBoost are tied.** CV AP is
  **0.747 vs 0.745**, a paired gap of 0.002 (SD 0.008). Logistic regression is
  clearly behind at **0.678**, 0.069 lower (SD 0.015).
- **Without PageValues, the same picture.** Forest 0.376, XGBoost 0.372 (gap
  0.004, SD 0.011), logistic regression 0.342 (gap 0.034, SD 0.018).
- **The shortlist for each feature set is the random forest and XGBoost.** The
  rule recommends the forest because it is first in our simplicity order. This
  is a tie, not a win. PIP-23 makes the final choice.
- **The log transform helps logistic regression a lot.** With all 17 inputs it
  raises CV AP from 0.643 to **0.678** (paired gain 0.035, SD 0.007, better on
  all 5 folds) and lowers Brier from 0.087 to 0.077. Without PageValues the gain
  is 0.010 (SD 0.008). Validation AP rises from 0.664 (PIP-07) to 0.701.
- **Class weighting never earns its place.** It changes AP by -0.019 to
  +0.004; no gain is larger than its fold SD. Brier gets worse by 0.027 to
  0.091 in every case. Every chosen model is unweighted.
- **Wider grids add little for the trees.** With all 17 inputs, the best
  forest and XGBoost settings beat the PIP-12/13 picks by 0.010 and 0.004 CV AP.
- **The random baseline scores AP 0.155 (SD 0.002 over 10 seeds)**, the
  purchase rate, as expected. Every tuned model is far above it.
- These are development results. Validation numbers are for comparing
  candidates, not final performance.

AP (average precision) summarizes the precision-recall curve. A model with no
information scores about the purchase rate, 0.155. Brier score is the mean
squared error of the predicted probabilities; lower is better.

## How the search worked

Each model family has one small grid. Both feature sets use the same grid and are
tuned separately, on the same five CV folds. Every fitted transform (scaling,
one-hot encoding) sits inside the pipeline, so it learns only from the fit part
of each fold.

| Family | Grid | Settings | Fixed |
| --- | --- | ---: | --- |
| Logistic regression | `C` 0.01, 0.1, 1, 10 × log transform off/on × `class_weight` none/balanced | 16 | L2, lbfgs, `max_iter=2000` (PIP-07) |
| Random forest | `max_depth` none/10 × `max_features` sqrt/0.5 × `min_samples_leaf` 1/5/20 × `class_weight` none/balanced | 24 | 300 trees (PIP-12) |
| XGBoost | `max_depth` 2/4/6 × `learning_rate` 0.05/0.1 × `reg_lambda` 1/10 × `scale_pos_weight` 1/5.46 | 24 | 300 trees, 80% row and column sampling, no early stopping (PIP-13) |

- **Log transform.** `log1p` (log of 1 + x) is applied to the page counts, the
  three durations and PageValues, before scaling. It keeps zeros at zero and
  pulls in the long right tails. It has no fitted parameters; the scaler after
  it is fitted per fold. Rates and SpecialDay are left alone because they
  already lie in [0, 1]. Tree models do not get it, since a monotone transform
  does not change their splits.
- **Forest size** is fixed at 300 trees. More trees only reduce noise in the
  scores; they do not change what the forest learns. Depth, leaf size and
  features per split are the controls that matter.
- **Each grid contains the earlier settings.** The PIP-07, PIP-12 and PIP-13
  settings reproduce their published fold AP exactly (difference 0.0).
- **Budget.** 64 settings × 5 folds × 2 feature sets = 640 fits, about 60 s on
  an Apple M1 Pro. Fits run in parallel, each on one thread, so reruns give
  byte-identical results (`run_log.json` holds the timings, which vary).

### Selection rules

1. **Within a family:** take the best unweighted setting by mean CV AP. Switch
   to the best weighted setting only if its paired per-fold AP gain is larger
   than the SD of that gain. Unweighted is the default because weighting pushes
   probabilities too high (PIP-07, PIP-12, PIP-13).
2. **Across families:** find the family with the best mean CV AP. A family is
   shortlisted if its paired per-fold gap to the best is no larger than the SD
   of that gap. The recommendation is the first shortlisted family in the order
   logistic regression → random forest → XGBoost. We count the forest as simpler
   than XGBoost because it has fewer settings that interact and no sequential
   fitting; this is a judgment call.

## Shortlist

Training CV (mean over 5 folds); validation at the 0.5 threshold is shown for
reference and was not used to choose anything.

| Inputs | Family | Chosen setting | CV AP (SD) | Gap to best (SD) | CV Brier | Shortlisted | Val AP | Val Brier | Val F1 |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| All 17 | Logistic regression | C=0.1, log on | 0.678 (0.025) | -0.069 (0.015) | 0.077 | no | 0.701 | 0.075 | 0.614 |
| All 17 | **Random forest** | depth none, features 0.5, leaf 20 | **0.747 (0.026)** | — | 0.070 | **yes, recommended** | 0.766 | 0.066 | 0.656 |
| All 17 | XGBoost | depth 4, rate 0.05, lambda 10 | 0.745 (0.023) | -0.002 (0.008) | 0.070 | yes | 0.758 | 0.068 | 0.657 |
| Without PV | Logistic regression | C=0.1, log on | 0.342 (0.028) | -0.034 (0.018) | 0.117 | no | 0.344 | 0.116 | 0.053 |
| Without PV | **Random forest** | depth 10, features 0.5, leaf 20 | **0.376 (0.014)** | — | 0.113 | **yes, recommended** | 0.352 | 0.115 | 0.178 |
| Without PV | XGBoost | depth 4, rate 0.05, lambda 1 | 0.372 (0.021) | -0.004 (0.011) | 0.114 | yes | 0.359 | 0.114 | 0.160 |

- The forest and XGBoost are within noise of each other on both feature sets.
  On validation XGBoost is ahead without PageValues and behind with all 17,
  which fits a tie.
- The tuned forest uses half the inputs per split (`max_features=0.5`) and
  leaves of at least 20 sessions. This made its probabilities less extreme and
  improved its validation Brier from 0.072 (PIP-12) to 0.066.
- Without PageValues, F1 at 0.5 is low for every model because few sessions
  score above 0.5. Threshold choice is PIP-23's job.

### PageValues dependence with tuned models

With each feature set tuned on its own, removing PageValues drops CV AP by
**0.336** (SD 0.045) for logistic regression, **0.371** (SD 0.033) for the
forest and **0.373** (SD 0.027) for XGBoost. These are close to the PIP-09/12/13
numbers (0.315, 0.362, 0.369). Tuning did not change the picture: every model
depends heavily on PageValues. This measures dependence, not leakage. PIP-15
writes up the full study ([PageValues analysis](pagevalues_analysis.md)).

## Class weighting

Best unweighted setting vs best weighted setting in each family (training CV).

| Inputs | Family | AP unweighted | AP weighted | AP gain (SD) | Brier unweighted | Brier weighted |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All 17 | Logistic regression | 0.678 | 0.659 | -0.019 (0.002) | 0.077 | 0.111 |
| All 17 | Random forest | 0.747 | 0.749 | +0.002 (0.006) | 0.070 | 0.102 |
| All 17 | XGBoost | 0.745 | 0.742 | -0.003 (0.005) | 0.070 | 0.098 |
| Without PV | Logistic regression | 0.342 | 0.338 | -0.004 (0.004) | 0.117 | 0.207 |
| Without PV | Random forest | 0.376 | 0.380 | +0.004 (0.011) | 0.113 | 0.182 |
| Without PV | XGBoost | 0.372 | 0.373 | +0.001 (0.005) | 0.114 | 0.178 |

The weighted forest has the highest raw mean AP in both feature sets, by 0.002
and 0.004. Both gains are smaller than their fold SD, and they cost 0.03 to 0.07
in Brier, so rule 1 keeps the unweighted forest. No data was resampled; weighting
only changes how much each training session counts in the loss. PIP-16 checks
whether calibration changes this; it does not ([calibration](calibration.md)).

## Log transform for logistic regression

Best unweighted setting with and without the transform (training CV).

| Inputs | Log off: AP (Brier) | Log on: AP (Brier) | Paired gain (SD) | Folds improved |
| --- | ---: | ---: | ---: | ---: |
| All 17 | 0.643 (0.087) | 0.678 (0.077) | +0.035 (0.007) | 5 of 5 |
| Without PV | 0.332 (0.118) | 0.342 (0.117) | +0.010 (0.008) | 5 of 5 |

The gain is larger with PageValues (0.035) than without it (0.010). That
suggests most of it comes from PageValues, whose raw scale is dominated by a few
very large values; the log spreads out the many small positive ones. The transform does not close the
gap to the tree models, which split on raw values and need no transform.

## Random baseline

The TA suggested a random baseline. It predicts "purchase" for each session with
probability equal to the purchase rate of the fit rows (15.5%), so its scores are
0 or 1. We ran it with 10 seeds (42 to 51) on each CV fold and on validation.

| Where | AP | ROC-AUC | Brier | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CV folds, mean (SD over seeds) | 0.155 (0.002) | 0.501 (0.006) | 0.267 (0.005) | 0.156 (0.010) | 0.165 (0.015) | 0.160 (0.012) |
| Validation, mean (SD over seeds) | 0.154 (0.002) | 0.496 (0.010) | 0.269 (0.007) | 0.149 (0.017) | 0.156 (0.019) | 0.152 (0.017) |

It ranks no better than chance (ROC-AUC 0.50), and its Brier score is twice the
class-prior baseline's (0.131) because its guesses are hard 0s and 1s. The
weakest tuned model, logistic regression without PageValues, has more than
twice its AP.

## Files

`results/tuning/`:

- `cv_summary.csv`, `cv_folds.csv`: every setting's mean, SD and per-fold AP,
  ROC-AUC and Brier; `selected` marks the pick.
- `shortlist.csv`: the table above, with paired gaps and validation metrics.
- `weighting_effect.csv`: the class weighting table.
- `random_baseline.csv`, `random_baseline_summary.csv`: per seed and fold, and
  the mean and SD over seeds.
- `metrics.csv`, `predictions.csv`, `confusion_matrices.csv`: validation
  results for the six chosen models at 0.5.
- `results.json`: grids, fixed parameters, rules, chosen settings, seeds, code
  checksums, library versions and checks. `run_log.json`: runtimes.
- `oof_predictions.csv` (git-ignored, 19 MB; rerun to rebuild): out-of-fold
  training scores for the best unweighted and best weighted setting of each
  family and feature set, for PIP-16. `selected` marks the chosen one.

Saved pipelines are in `models/tuning/` (git-ignored). The run checks that each
reloads with identical validation scores and that the no-PageValues models
ignore PageValues.

## Limits

- Each family's best setting is picked from its own grid, so its CV AP is a
  little optimistic, more so for the 24-setting grids than the 16-setting one.
  The forest vs XGBoost gap (0.002) is smaller than this effect could be.
- Small fixed grids, not a full search. XGBoost keeps a fixed 300 trees with no
  early stopping, so learning rate and tree count are not tuned together.
- The simplicity order between the forest and XGBoost is a judgment call. With
  a tie this close, either is a fair pick for PIP-23.
- Validation results are for comparing candidates, not final performance.
