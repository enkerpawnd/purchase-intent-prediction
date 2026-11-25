# PIP-15: How much each model family depends on PageValues

Run with `python -m src.analyze_pagevalues` (Python 3.14.8, scikit-learn 1.9.1,
XGBoost 3.4.1), run `pv-analysis-3a365199bbe9`, split `split-8b25e438ab683c89`,
seed **42**. Every setting was chosen on the **five frozen training CV folds**
(8,632 training rows). Validation (1,849 rows) is shown for comparison only. The
test partition was not scored.

## Short answer

- **Removing PageValues costs about half of the AP for every model family.**
  The paired per-fold drop is **0.336** for logistic regression, **0.371** for
  the random forest and **0.373** for XGBoost. Each model keeps only **36-37%**
  of its AP above the no-skill level of 0.155.
- **The trees lose more in absolute terms, but only because they have more to
  lose.** Their drop is 0.035-0.037 bigger than logistic regression's (every
  fold). As a share of the gain over no-skill, the three families keep the same
  amount (differences of 0.008-0.014, smaller than their SD).
- **Without PageValues, the nonlinear models recover only a little more.** The
  forest beats logistic regression by **0.034** CV AP (SD 0.018, 5 of 5 folds) and
  XGBoost by **0.030** (SD 0.025, 4 of 5 folds). Without PageValues, all three
  models land between 0.34 and 0.38.
- **Most of the trees' advantage comes from combining PageValues with the other
  inputs.** On top of PageValues alone, the other 16 inputs add **0.13-0.14** AP
  for the trees but only **0.06** for logistic regression.
- **On sessions with PageValues = 0** (79% of validation, 3.6% purchase), every
  full model still ranks better than chance (AP 0.13-0.17 vs 0.036), but at the
  0.5 threshold none of them flags a single one of these sessions.
- **PageValues is the top input for every family** by permutation importance.
  Shuffling it costs 0.48 (logistic regression), 0.56 (forest) and 0.55
  (XGBoost) of validation AP. No other input costs more than 0.05.

This measures how much the models **depend** on PageValues. It does not show
that PageValues is computed after the purchase, and it says nothing about cause.
Whether PageValues would be known at prediction time is an open question about
how it is collected (see [feature availability](feature_availability.md)).

AP (average precision) summarizes the precision-recall curve for purchases. A
model that guesses scores about the purchase rate, 0.155. Brier score is the mean
squared error of the predicted probabilities; lower is better.

## What was run

- **Tuned models.** The six PIP-14 models (three families × all 17 inputs / 16
  without PageValues), each tuned on its own feature set with the same grid
  ([tuning report](tuning.md)). Their per-fold CV results are read from
  `results/tuning/`. Each chosen setting is refit on all training rows, and the
  run checks that the refits give exactly the PIP-14 validation scores.
- **PageValues-only reference.** The PageValues-only model of each family from
  PIP-09/12/13 (`results/pagevalues/<family>/`), on the same folds. These used the
  smaller PIP-09/12/13 grids. For logistic regression this does not matter: with
  one input its ranking is the order of PageValues for any setting, so its AP is
  fixed.
- **Baselines.** The class-prior dummy (PIP-06) and the random baseline over 10
  seeds (PIP-14), recomputed on the same folds and validation rows.
- **Exploratory 14-input set.** Each family tuned on the 14 inputs without
  PageValues, BounceRates and ExitRates, with the PIP-14 grids and selection
  rule. This set was not part of PIP-14, so treat it as a first look.
- **Permutation importance.** Every model, on validation, with the same method:
  each input column shuffled 20 times (seed 42), recording the drop in AP.

## Matched table

CV is the mean (SD) over the 5 training folds. "AP lost" is the paired per-fold
drop compared to the same family with all 17 inputs. Validation uses the 0.5
threshold.

| Family | Inputs | CV AP (SD) | AP lost vs all 17 (SD) | CV ROC-AUC | CV Brier | Val AP | Val ROC-AUC | Val Brier | Val F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | All 17 | 0.678 (0.025) | — | 0.914 | 0.077 | 0.701 | 0.917 | 0.075 | 0.614 |
| Random forest | All 17 | **0.747 (0.026)** | — | 0.931 | 0.070 | **0.766** | 0.939 | **0.066** | 0.656 |
| XGBoost | All 17 | 0.745 (0.023) | — | 0.931 | 0.070 | 0.758 | 0.938 | 0.068 | 0.657 |
| Logistic regression | Without PV (16) | 0.342 (0.028) | 0.336 (0.045) | 0.755 | 0.117 | 0.344 | 0.758 | 0.116 | 0.053 |
| Random forest | Without PV (16) | **0.376 (0.014)** | 0.371 (0.033) | 0.775 | 0.114 | 0.352 | 0.770 | 0.115 | 0.178 |
| XGBoost | Without PV (16) | 0.372 (0.021) | 0.373 (0.027) | 0.778 | 0.114 | 0.359 | 0.781 | 0.114 | 0.160 |
| Logistic regression | PV only | 0.617 (0.040) | 0.062 (0.024) | 0.861 | 0.093 | 0.646 | 0.870 | 0.090 | 0.460 |
| Random forest | PV only | 0.611 (0.026) | 0.136 (0.015) | 0.858 | 0.114 | 0.637 | 0.869 | 0.107 | 0.683 |
| XGBoost | PV only | 0.614 (0.035) | 0.131 (0.023) | 0.860 | 0.116 | 0.632 | 0.871 | 0.108 | 0.685 |
| Class-prior dummy | none | 0.155 (0.000) | | 0.500 | 0.131 | 0.155 | 0.500 | 0.131 | 0 |
| Random baseline | none | 0.155 (0.002) | | 0.501 | 0.267 | 0.154 | 0.496 | 0.269 | 0.152 |
| *Logistic regression* | *Without analytics (14)* | *0.326 (0.024)* | *0.352 (0.036)* | *0.737* | *0.119* | *0.337* | *0.742* | *0.118* | *0.084* |
| *Random forest* | *Without analytics (14)* | *0.353 (0.029)* | *0.394 (0.046)* | *0.757* | *0.116* | *0.341* | *0.756* | *0.116* | *0.021* |
| *XGBoost* | *Without analytics (14)* | *0.352 (0.023)* | *0.393 (0.036)* | *0.762* | *0.116* | *0.328* | *0.755* | *0.118* | *0.115* |

Italic rows are exploratory. Precision and recall for every row are in
`matched_table.csv`.

![PageValues dependence across the tuned model families](../results/pagevalues_analysis/pagevalues_analysis.png)

*Left: CV AP for each family and input set. Middle: the AP each family loses
without PageValues, one dot per fold; lines join the same fold. Right:
validation AP on the sessions where PageValues is zero.*

## Answers

### How much AP is lost without PageValues?

About half. The paired per-fold drop is 0.336 to 0.373, depending on the family,
and every fold of every family loses at least 0.286. Without PageValues the models
reach CV AP 0.34 to 0.38. That is still more than twice the 0.155 floor, so the
other 16 inputs carry real signal. But it is a weak model: at 0.5 it finds 3% to
11% of validation purchases, because few sessions get a score above 0.5.

### Does the loss differ by model family?

In absolute AP, yes, a little. Paired over the same five folds:

| Comparison | Forest − logistic | XGBoost − logistic | XGBoost − forest |
| --- | ---: | ---: | ---: |
| CV AP, all 17 | +0.069 (0.015), 5/5 | +0.067 (0.018), 5/5 | -0.002 (0.008), 2/5 |
| CV AP, without PV | +0.034 (0.018), 5/5 | +0.030 (0.025), 4/5 | -0.004 (0.011), 2/5 |
| AP lost without PV | +0.035 (0.021), 5/5 | +0.037 (0.028), 5/5 | +0.002 (0.010), 2/5 |
| AP added on top of PV alone | +0.075 (0.029), 5/5 | +0.070 (0.023), 5/5 | -0.005 (0.015), 2/5 |
| Share of lift kept without PV | +0.014 (0.037), 3/5 | +0.008 (0.049), 3/5 | -0.006 (0.018), 2/5 |

Each cell is the mean paired difference (SD), then the number of folds where it
is positive. "Share of lift kept" is (AP without PV − purchase rate) / (AP with
all 17 − purchase rate): 0.360 for logistic regression, 0.374 for the forest and
0.368 for XGBoost.

The trees lose about 0.036 more AP than logistic regression. That is because they
start higher: as a share of what each model gains over no-skill, all three keep
about the same 36-37%. The forest and XGBoost behave the same way throughout.

### Do nonlinear models recover more from the other inputs?

Only a little when PageValues is missing. Without it, the trees beat logistic
regression by 0.030-0.034 AP, about half their 0.067-0.069 lead with all 17
inputs.

The trees get more out of the other inputs **when PageValues is present**. With
all 17 inputs they add 0.13-0.14 AP on top of PageValues alone; logistic
regression adds 0.06. The subgroup results below show where: among sessions with
PageValues > 0, the trees reach AP 0.83-0.84 against 0.77 for logistic regression
and 0.74-0.76 for PageValues alone. So the trees mostly use the other inputs to
sort sessions *given* their PageValues, not as a replacement for it.

## Sessions with PageValues = 0 and > 0

Validation, threshold 0.5. "Found" is purchases flagged (true positives) out of
all purchases in the group; "flagged" is all sessions predicted as purchases.

| Family | Inputs | PV = 0 AP | PV = 0 ROC-AUC | PV = 0 found / flagged | PV > 0 AP | PV > 0 ROC-AUC | PV > 0 found / flagged |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | All 17 | 0.126 | 0.779 | 0 of 53 / 0 | 0.769 | 0.694 | 155 of 233 / 219 |
| Random forest | All 17 | **0.170** | 0.862 | 0 of 53 / 0 | **0.838** | 0.774 | 167 of 233 / 223 |
| XGBoost | All 17 | 0.163 | 0.867 | 0 of 53 / 0 | 0.828 | 0.761 | 172 of 233 / 238 |
| Logistic regression | Without PV (16) | 0.098 | 0.723 | 1 of 53 / 9 | 0.664 | 0.572 | 7 of 233 / 10 |
| Random forest | Without PV (16) | 0.092 | 0.752 | 4 of 53 / 27 | 0.689 | 0.613 | 27 of 233 / 35 |
| XGBoost | Without PV (16) | 0.091 | 0.754 | 4 of 53 / 32 | 0.694 | 0.627 | 24 of 233 / 32 |
| Logistic regression | PV only | 0.036 | 0.500 | 0 of 53 / 0 | 0.757 | 0.676 | 93 of 233 / 118 |
| Random forest | PV only | 0.036 | 0.500 | 0 of 53 / 0 | 0.746 | 0.667 | 233 of 233 / 396 |
| XGBoost | PV only | 0.036 | 0.500 | 0 of 53 / 0 | 0.741 | 0.681 | 232 of 233 / 391 |
| *Logistic regression* | *Without analytics (14)* | *0.125* | *0.743* | *2 of 53 / 9* | *0.626* | *0.502* | *11 of 233 / 14* |
| *Random forest* | *Without analytics (14)* | *0.108* | *0.775* | *0 of 53 / 1* | *0.641* | *0.518* | *3 of 233 / 5* |
| *XGBoost* | *Without analytics (14)* | *0.107* | *0.758* | *4 of 53 / 21* | *0.630* | *0.536* | *15 of 233 / 24* |

Groups: PV = 0 has 1,453 sessions and 53 purchases (no-skill AP 0.036); PV > 0
has 396 sessions and 233 purchases (no-skill AP 0.588).

How each model does when PageValues is zero:

- **Full models (all 17).** They rank these sessions well above chance (AP
  0.13-0.17, ROC-AUC 0.78-0.87), and the trees do best. But no score reaches
  0.5, so at the reference threshold they never predict a purchase here and miss
  all 53. A zero PageValues pulls every score down.
- **Models without PageValues.** They rank these sessions *worse* than the full
  models (AP 0.09-0.10), even though PageValues carries no information inside
  this group. A likely reason: the no-PV models learn to imitate PageValues from
  the other inputs across all sessions, while the full models can learn what
  separates buyers among sessions whose PageValues is zero. They do flag a few
  sessions here and find 1-4 purchases.
- **PageValues-only models.** Every session in this group gets the same score,
  so they cannot rank them at all (AP 0.036, ROC-AUC 0.50).
- The exploratory 14-input models do slightly better than the 16-input ones in
  this group (0.11-0.13). With only 53 purchases, differences of a few hundredths
  are within noise.

When PageValues is positive, logistic regression with all 17 inputs adds little
over PageValues alone (0.769 vs 0.757), while the trees add about 0.09 over their
own PageValues-only models (0.838 vs 0.746, 0.828 vs 0.741).

## PageValues importance across families

Permutation importance on validation, 20 shuffles per input, seed 42. The value is
the mean drop in validation AP.

| Family | PageValues drop (SD) | As share of validation AP | Next inputs (drop) |
| --- | ---: | ---: | --- |
| Logistic regression | 0.479 (0.010) | 68% | Month 0.029, VisitorType 0.019, Administrative 0.012 |
| Random forest | **0.564** (0.011) | 74% | Month 0.045, BounceRates 0.029, ExitRates 0.025 |
| XGBoost | 0.548 (0.012) | 72% | Month 0.046, ExitRates 0.021, BounceRates 0.019 |

PageValues ranks first for every family, and the trees rely on it slightly more
than logistic regression in both absolute and relative terms. This agrees with
the paired CV drops.

Without PageValues, the same three inputs lead in all three families:
ProductRelated_Duration (drop 0.055-0.065), Month (0.059-0.067) and ExitRates
(0.040-0.061). No single input takes over PageValues' role; the signal is spread
thin. For the models without PageValues, shuffling PageValues changes nothing
(drop exactly 0), which confirms they never see it.

Permutation importance spreads credit oddly between related inputs (for example
the page counts and their durations), so read small differences with care.

## What this means for the feature set in PIP-23

The choice is between performance and input availability. It is not a question
of whether PageValues is "valid"; we have no evidence either way about its
timing.

- **If PageValues can be supplied at prediction time** in the same form as the
  dataset, the 17-input models are far better: CV AP about 0.75 vs 0.37, and
  at 0.5 they find 54-60% of validation purchases against 3-11%.
- **If it cannot**, the 16-input models are the honest option. Their AP of 0.34-0.38
  is well above chance, but they would need a lower, tuned threshold to flag a
  useful number of sessions. The exploratory 14-input set costs another
  0.016-0.023 AP (paired CV), a small price for also dropping BounceRates and
  ExitRates, whose definitions are also unclear.
- **Family choice does not change this.** The forest and XGBoost are tied on both
  feature sets, and both stay ahead of logistic regression, so the family can be
  chosen separately from the feature set.
- **Suggestion for PIP-23:** report the 17-input model as the main result, and
  the 16-input model next to it as the result that does not rely on PageValues.
  If the demo app must work from inputs a user can enter for a new site, the
  16-input model is the safer one to deploy. A model fitted on 17 inputs cannot
  be used with PageValues set to zero; that would push every score down, as the
  PV = 0 results show.

## Limits

- Five CV folds give a rough spread, not a confidence interval. Paired SDs are
  over 5 folds.
- The PV = 0 group has only 53 validation purchases, so its AP values move a
  lot with a few sessions.
- The PageValues-only rows use the smaller PIP-09/12/13 grids. A wider tree grid
  could move them slightly; it would not change the conclusions, since all three
  sit at 0.61-0.62.
- The 14-input results come from a single pass of the PIP-14 grids. They are
  exploratory and were not reviewed like the 17- and 16-input picks.
- Validation results are for comparing candidates, not final performance.

## Outputs and reproduction

```bash
python -m src.analyze_pagevalues     # about 90 s
python -m unittest tests.test_analyze_pagevalues
```

The script reads the published PIP-14 and PIP-09/12/13 results, so run
`python -m src.tune_models` first if those change. It refuses inputs made on a
different split, and records each input file's checksum in `results.json`.

Files in `results/pagevalues_analysis/` start with `run_id`, `split_id` and `seed`:

| File | Contents |
| --- | --- |
| `matched_table.csv` | The matched table, with precision and recall |
| `paired_cv.csv` | Per family and fold: AP for each input set, the drops and the share of lift kept |
| `family_comparison.csv` | Paired per-fold differences between families (mean, SD, min, max, folds positive) |
| `validation_by_group.csv` | Validation metrics and confusion counts for all / PV = 0 / PV > 0, every model |
| `permutation_importance.csv` | AP drop for each of the 17 inputs, every model |
| `cv_settings_without_analytics_14.csv` | The exploratory 14-input grid results |
| `pagevalues_analysis.png` | The figure above |
| `results.json` | Settings, input checksums, drop summary, checks, versions |
| `run_log.json` | Runtime; the only file that changes between reruns |

The refit pipelines are saved to the ignored `models/pagevalues_analysis/`, and
the run checks that each reloads with identical validation scores.
