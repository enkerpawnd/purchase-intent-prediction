# PIP-16: Probability calibration across models

Run with `python -m src.calibrate_models` (Python 3.14.8, scikit-learn 1.9.1,
XGBoost 3.4.1), run `calibrate-39f75da6ff3d`, split `split-8b25e438ab683c89`,
seed **42**. Choices were made on the **five frozen training CV folds** (8,632
training rows, 1,336 purchases). Validation (1,849 rows) was scored once per
variant, for comparison only. The test partition was not scored.

## Short answer

- **The unweighted models already give usable probabilities.** For every family
  and both feature sets, the selection rule keeps the plain unweighted model with
  no calibrator. Calibration lowers its CV Brier by at most 0.0005, which is
  within the fold noise.
- **Class weighting is still not worth keeping.** Weighting pushes probabilities
  up: with all 17 inputs, the weighted models predict a mean purchase
  probability of 0.27 to 0.32 on validation against a true rate of 0.155, and
  overestimate in every reliability bin. Sigmoid calibration fixes this (CV
  Brier 0.111 → 0.078 for logistic regression, 0.102 → 0.071 for the forest), but
  the weighted and calibrated model is never better than the plain unweighted
  one. Weighting gives no AP gain to pay for the extra step (−0.019 to +0.004 AP).
- **The "unweighted by default" decision holds.**
- **Isotonic calibration overfits here.** It lowers AP on every CV fold, by 0.011
  to 0.022 on average, because it merges scores into 32 to 104 steps. It also
  gives exact 0 or 1 probabilities to 86 to 676 validation sessions; when one of
  those is wrong, log loss jumps. With about 1,300 training purchases (about
  1,070 per nested fold), there are too few purchases to fit a free-form curve.
- **Sigmoid keeps the ranking exactly** (identical AP and ROC-AUC) but makes the
  already good tree probabilities slightly worse (CV Brier +0.002). It is the
  right tool only for a model whose probabilities are clearly off, like the
  weighted ones.
- These are development results. Validation numbers are for comparing
  candidates, not final performance. PIP-23 makes the final choice.

Terms, once:

- **Calibration** means the predicted probabilities match how often purchases
  happen. Of sessions given 0.3, about 30% should buy.
- **Brier score** is the mean squared error of the probabilities. **Log loss**
  is the mean of −log(probability given to what happened); it punishes confident
  mistakes hardest. **ECE** (expected calibration error) is the average gap
  between predicted and observed purchase rate over 10 equal-width probability
  bins, weighted by how many sessions fall in each bin. Lower is better for all
  three.
- **Sigmoid (Platt) calibration** fits a 2-parameter S-curve from the model's
  score to a probability. **Isotonic calibration** fits any non-decreasing step
  function.

## How it works

For each family and feature set we take the two PIP-14 settings: the best
unweighted and the best weighted one (from `results/tuning/weighting_effect.csv`).
Each gets three versions: uncalibrated, sigmoid and isotonic. That is 6 variants
× 3 families × 2 feature sets = 36.

**Calibrators only see out-of-fold scores.** We use sklearn's
`CalibratedClassifierCV` with the frozen CV folds and `ensemble=False`. It scores
each fold with a model fitted on the other folds, fits the calibrator on those
out-of-fold (OOF) scores, then refits the model on all of its rows. The
calibrator never sees in-sample scores, validation labels or test data. A test
checks that this matches an isotonic fit on `cross_val_predict` scores done by
hand. For logistic regression the calibrator's input is the model's log-odds
(`decision_function`); for the trees it is the predicted probability.

**Nested CV for the choice.** To choose on training data only, each outer CV fold
is scored by variants fitted on the other four folds. Their calibrators use those
four folds as inner folds. This gives five held-out scores per variant for the
mean, SD and paired comparisons. The uncalibrated outer folds are the same fits
as PIP-14, and the run checks that they reproduce its per-fold AP exactly.

**Selection rule**, per family and feature set: find the variant with the lowest
mean CV Brier. Then pick the first variant, in this order, whose paired per-fold
Brier excess over that best variant is no larger than its SD:

1. unweighted, no calibrator
2. unweighted, sigmoid
3. unweighted, isotonic
4. weighted, no calibrator
5. weighted, sigmoid
6. weighted, isotonic

The order puts the simplest model first and prefers sigmoid to isotonic when
they are close, as the issue asks. Brier is the protocol's probability metric;
log loss and ECE are reported alongside.

**Validation.** Every variant is fitted on all training rows (calibrators use all
five folds), saved to `models/calibration/`, reloaded, and scored on validation.

## Results with all 17 inputs

CV is the mean (SD) over the five nested folds. "Excess" is the paired per-fold
Brier gap to the family's lowest-Brier variant. Validation is for reference.

| Family | Weighting | Calibration | CV Brier (SD) | CV log loss | CV ECE | CV AP | Excess (SD) | Val Brier | Val log loss | Val ECE | Val AP | Val mean prob. |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | **unweighted** | **none (picked)** | 0.0765 (0.0045) | 0.254 | 0.022 | 0.678 | +0.0002 (0.0009) | 0.0749 | 0.249 | 0.029 | 0.701 | 0.155 |
| | unweighted | sigmoid | 0.0765 (0.0045) | 0.254 | 0.021 | 0.678 | +0.0002 (0.0009) | 0.0749 | 0.249 | 0.030 | 0.701 | 0.155 |
| | unweighted | isotonic (lowest) | 0.0762 (0.0043) | 0.259 | 0.017 | 0.658 | — | 0.0735 | 0.260 | 0.013 | 0.681 | 0.154 |
| | weighted | none | 0.1114 (0.0030) | 0.382 | 0.170 | 0.659 | +0.0352 (0.0021) | 0.1077 | 0.374 | 0.165 | 0.682 | 0.319 |
| | weighted | sigmoid | 0.0779 (0.0045) | 0.256 | 0.025 | 0.659 | +0.0017 (0.0007) | 0.0765 | 0.251 | 0.038 | 0.682 | 0.156 |
| | weighted | isotonic | 0.0769 (0.0042) | 0.257 | 0.015 | 0.643 | +0.0007 (0.0005) | 0.0750 | 0.262 | 0.016 | 0.656 | 0.154 |
| Random forest | **unweighted** | **none (picked)** | 0.0699 (0.0041) | 0.228 | 0.017 | 0.747 | +0.0002 (0.0010) | 0.0663 | 0.217 | 0.015 | 0.766 | 0.152 |
| | unweighted | sigmoid | 0.0717 (0.0055) | 0.243 | 0.022 | 0.747 | +0.0021 (0.0018) | 0.0681 | 0.232 | 0.024 | 0.766 | 0.153 |
| | unweighted | isotonic | 0.0703 (0.0043) | 0.236 | 0.019 | 0.728 | +0.0006 (0.0013) | 0.0662 | 0.215 | 0.016 | 0.751 | 0.152 |
| | weighted | none | 0.1021 (0.0015) | 0.319 | 0.131 | 0.749 | +0.0324 (0.0041) | 0.0959 | 0.304 | 0.126 | 0.765 | 0.280 |
| | weighted | sigmoid | 0.0713 (0.0039) | 0.234 | 0.026 | 0.749 | +0.0017 (0.0008) | 0.0670 | 0.221 | 0.013 | 0.765 | 0.152 |
| | weighted | isotonic (lowest) | 0.0697 (0.0038) | 0.225 | 0.017 | 0.727 | — | 0.0661 | 0.247 | 0.011 | 0.744 | 0.152 |
| XGBoost | **unweighted** | **none (picked, lowest)** | 0.0703 (0.0041) | 0.229 | 0.017 | 0.745 | — | 0.0675 | 0.218 | 0.018 | 0.758 | 0.153 |
| | unweighted | sigmoid | 0.0727 (0.0050) | 0.248 | 0.025 | 0.745 | +0.0024 (0.0012) | 0.0708 | 0.240 | 0.035 | 0.758 | 0.155 |
| | unweighted | isotonic | 0.0704 (0.0039) | 0.231 | 0.017 | 0.732 | +0.0001 (0.0006) | 0.0678 | 0.251 | 0.016 | 0.745 | 0.154 |
| | weighted | none | 0.0977 (0.0017) | 0.308 | 0.114 | 0.742 | +0.0274 (0.0035) | 0.0931 | 0.297 | 0.114 | 0.756 | 0.268 |
| | weighted | sigmoid | 0.0723 (0.0038) | 0.239 | 0.022 | 0.742 | +0.0020 (0.0009) | 0.0685 | 0.226 | 0.015 | 0.756 | 0.154 |
| | weighted | isotonic | 0.0705 (0.0037) | 0.238 | 0.015 | 0.726 | +0.0002 (0.0007) | 0.0673 | 0.233 | 0.016 | 0.743 | 0.154 |

The validation purchase rate is 0.155. ROC-AUC is identical for sigmoid and
moves by at most 0.004 for isotonic on validation (both feature sets).

![Validation reliability with all 17 inputs](../results/calibration/reliability_all_17.png)

Each panel shows one family and weighting. Points above the dotted diagonal
mean the model underestimates; points below mean it overestimates. The bars below
each panel are the session counts per bin (log scale). Most sessions sit in the
lowest bin, so the upper bins hold from a few to about 200 sessions each and
their points are noisy.

## Results without PageValues (16 inputs)

The same pattern, with smaller differences because no model separates the
classes well (CV AP 0.34 to 0.38).

| Family | Picked | CV Brier (SD) | Lowest-Brier variant | Its CV Brier | Excess of pick (SD) | Weighted, no calibrator: CV Brier, val mean prob. |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| Logistic regression | unweighted, none | 0.1167 (0.0019) | same | 0.1167 | — | 0.2073, 0.436 |
| Random forest | unweighted, none | 0.1135 (0.0012) | weighted, sigmoid | 0.1134 | +0.0001 (0.0004) | 0.1816, 0.392 |
| XGBoost | unweighted, none | 0.1138 (0.0014) | weighted, isotonic | 0.1133 | +0.0005 (0.0006) | 0.1782, 0.381 |

Without PageValues, isotonic caps its highest probability at 0.54 to 0.63, the
purchase rate of its top training step. The full table is in
`results/calibration/comparison.csv`, and the reliability figure is
`results/calibration/reliability_without_pagevalues_16.png`.

## Is weighting worth keeping once calibrated?

Weighted minus unweighted, paired per CV fold, with all 17 inputs. Negative
Brier is better for weighting.

| Family | Calibration | AP change (SD) | Brier change (SD) | Log loss change (SD) |
| --- | --- | ---: | ---: | ---: |
| Logistic regression | none | −0.019 (0.002) | +0.035 (0.003) | +0.128 (0.009) |
| | sigmoid | −0.019 (0.002) | +0.0014 (0.0005) | +0.002 (0.001) |
| | isotonic | −0.015 (0.008) | +0.0007 (0.0005) | −0.001 (0.002) |
| Random forest | none | +0.002 (0.006) | +0.032 (0.004) | +0.092 (0.009) |
| | sigmoid | +0.002 (0.006) | −0.0004 (0.0021) | −0.009 (0.007) |
| | isotonic | −0.001 (0.010) | −0.0006 (0.0013) | −0.010 (0.018) |
| XGBoost | none | −0.003 (0.005) | +0.027 (0.004) | +0.079 (0.009) |
| | sigmoid | −0.003 (0.005) | −0.0003 (0.0018) | −0.009 (0.006) |
| | isotonic | −0.005 (0.005) | +0.0001 (0.0006) | +0.007 (0.015) |

- **Calibration removes almost all of the damage weighting does.** For the
  trees, weighted + sigmoid is level with unweighted + sigmoid. For logistic
  regression it stays a little worse (+0.0014 Brier, larger than its SD).
- **But calibration only repairs; it gives weighting nothing to gain.** AP is
  unchanged by sigmoid, so weighting's AP effect is the same as in PIP-14: never
  larger than its fold SD. A weighted, calibrated model is two fitted pieces for
  the same ranking and the same (or slightly worse) probabilities as the plain
  unweighted model.
- The results without PageValues agree (`weighting_after_calibration.csv`).
  There, weighted + sigmoid beats unweighted + sigmoid for the trees by 0.0015
  to 0.0018 Brier, more than the SD, but it still only ties the unweighted
  model with no calibrator.

## Why sigmoid hurts the unweighted trees

sklearn's sigmoid calibrator takes the tree's probability p (between 0 and 1) as
input and returns 1 / (1 + exp(a·p + b)). That curve cannot be a straight
line, so it bends probabilities that were already about right. For the
unweighted forest it maps 0 to 0.03 and 1 to 0.97. For the weighted forest it
tops out at 0.81: no session can get a higher probability than that. This
explains the +0.002 CV Brier for unweighted trees. For logistic regression the
input is the log-odds, so the fitted curve is close to "do nothing" (a = −1.00,
b = −0.006 with all 17 inputs). That fit is a sign the model is already
calibrated. Fitting the sigmoid on the trees' log-odds instead would avoid
this; we did not try it, because the plain unweighted trees already have no
problem to fix.

## Isotonic overfitting

Isotonic regression can fit any non-decreasing step function, so it needs many
examples per step. Training has 1,336 purchases, about 1,070 in each nested fit.
The signs of overfitting:

- **Ties lower AP.** The validation scores collapse from about 1,800 distinct
  values to 32 to 104. Sessions in one step can no longer be ranked, so AP drops
  on every CV fold: by 0.011 to 0.022 on average, and by 0.010 to 0.025 on
  validation.
- **Exact 0s and 1s.** The lowest and highest steps often contain only one
  class, so isotonic outputs exactly 0 or 1. With all 17 inputs that is 107 to
  676 validation sessions per model. Up to 2 of those per model are wrong.
  Each wrong one adds about 0.02 to mean validation log loss (−log of a
  machine-epsilon probability, about 36, divided by 1,849 sessions). For
  example, the weighted forest's isotonic log loss is 0.247, against 0.221 with
  sigmoid.
- **Gains are within noise.** Where isotonic has the lowest CV Brier (logistic
  regression, the weighted forest, weighted XGBoost without PageValues), the
  margin is 0.0002 to 0.0005 and the paired SD is as large.

So isotonic is never worth its AP cost here, and sigmoid is the safer choice when
calibration is needed.

## Conclusion

| Feature set | Logistic regression | Random forest | XGBoost |
| --- | --- | --- | --- |
| All 17 | unweighted, no calibrator | unweighted, no calibrator | unweighted, no calibrator |
| Without PageValues | unweighted, no calibrator | unweighted, no calibrator | unweighted, no calibrator |

The best probabilities in every family come from the unweighted model as
trained. Weighted models need calibration to be usable, and with sigmoid they
come close to the unweighted model, but they never beat it on Brier by more than
the fold noise and never gain AP. **"Unweighted by default" holds.** If PIP-23
ever picks a weighted model, it should use the sigmoid-calibrated version, not
isotonic. Threshold choice is PIP-23's job and is not done here.

## Saved pipelines for PIP-23

All 36 variants are saved as single sklearn objects in `models/calibration/`
(git-ignored, about 85 MB), named `<family>_<feature set>_<weighting>_<calibration>.joblib`.
Each has `predict_proba`. A calibrated file is a `CalibratedClassifierCV` holding
the model refit on all 8,632 training rows and a calibrator fit on their OOF
scores. The run checks that each reloads with identical validation scores. The
fit metadata is in `results/calibration/results.json` under
`notes.saved_pipelines`: the setting, rows used, convergence, the calibrator's
input, the sigmoid's `a` and `b`, or the isotonic step count and output range.

## Files

`results/calibration/`:

- `comparison.csv`: one row per variant, CV mean and SD next to validation
  metrics. This is the main table.
- `cv_folds.csv`, `cv_summary.csv`: nested CV per fold and summarized, with the
  paired Brier excess, `lowest_brier` and `selected`.
- `weighting_after_calibration.csv`: weighted minus unweighted per calibration
  method.
- `reliability.csv`: 10 validation bins per variant with counts, purchases, mean
  predicted and observed rate. `reliability_all_17.png`,
  `reliability_without_pagevalues_16.png`: the figures.
- `metrics.csv`, `confusion_matrices.csv`: validation results at the 0.5
  threshold, including precision, recall and F1, plus log loss, ECE, distinct
  scores and exact-0/1 counts.
- `results.json`: settings, rules, checks, code checksums, versions, the pick per
  model and the saved-pipeline metadata. `run_log.json`: runtimes.
- `predictions.csv` (git-ignored, 11 MB; rerun to rebuild): validation scores
  for all 36 variants.

The run takes about 50 s on an Apple M1 Pro. Fits run in parallel, each on one
thread, so reruns give byte-identical files.

## Limits

- Nested CV calibrators see about 1,070 purchases, fewer than the final ones
  (1,336), so the CV numbers slightly undersell isotonic. The validation results
  agree with the CV picture.
- ECE depends on the 10-bin choice, and upper bins hold few sessions. Brier and
  log loss do not use bins.
- Only sklearn's standard sigmoid and isotonic methods were tried. Sigmoid on
  the trees' log-odds, or beta calibration, might fit better, but there is
  little left to fix in the unweighted models.
- Validation results are for comparing candidates, not final performance.
