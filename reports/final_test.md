# PIP-19: Final test evaluation

Run with `python -m src.evaluate_final` (Python 3.14.10, scikit-learn 1.9.1) on
2026-12-09 at commit `a4d627d`, split `split-8b25e438ab683c89`, seed **42**.
The **test partition** (1,849 sessions, 286 purchases, 15.5%) was scored
**once**. It was unlocked only by the PIP-23 freeze manifest (`da33b23d…`,
frozen commit `295df8f`). The run log has exactly one test run, with no rerun.

## Short answer

- **The selected model holds up on test.** The random forest on all 17 inputs,
  at its frozen threshold of 0.330, gets:
  - **AP 0.766** (95% CI 0.718 to 0.810)
  - **ROC-AUC 0.935**
  - **precision 0.659, recall 0.745, F1 0.700** (CI 0.658 to 0.739)

  It finds 213 of 286 buyers with 110 false alarms.
- **Test matches validation.** AP is 0.766 on both, F1 is 0.700 vs 0.710 and
  recall is 0.745 vs 0.759. The development results were not overfit to
  validation, and the threshold carried over.
- **It beats every comparator in every bootstrap draw.** Its AP is 0.61 above
  the dummy and random baselines and 0.366 above the model without PageValues
  (CI 0.306 to 0.420).
- **Without PageValues**, the 16-input model reaches AP 0.400 and F1 0.438 at
  its threshold of 0.212. That is well above chance, but far below the selected
  model.
- **Probabilities are usable as they are.** Brier is 0.067, and the reliability
  points stay near the diagonal (see below).
- Nothing was refit, recalibrated or re-thresholded after test. The demo
  receives the same frozen file (`results/final_test/app_handoff.json`).

## How it was run

1. **Pre-checks.**
   - The PIP-23 manifest was committed and merged with a merge commit, so its
     frozen commit `295df8f` is in `main`'s history.
   - The team confirmed the PIP-23 sign-off. There is one PR approval on
     GitHub; please also add the sign-off comments to the PIP-23 issue as the
     record.
   - `python -m src.holdout check` passed.
2. **Dry run.** `python -m src.evaluate_final --dry-run` ran the same code on
   validation without unlocking test. It reproduced PIP-23's frozen validation
   results exactly. The script was then committed (`a4d627d`) before the test
   run, so the results trace to a fixed version of the code.
3. **One test run.**
   - `load_test_partition("PIP-19")` checked the manifest, data, split, core
     code and model hashes before reading any test row.
   - Each of the 5 frozen models was scored from its saved file at its frozen
     threshold.
   - The two forests are also shown at the 0.5 reference.
4. **Uncertainty.** 95% percentile intervals come from 2,000 bootstrap
   resamples.
   - Sessions with identical inputs (a "predictor group", as in the split) are
     resampled together: test has 12 such groups covering 27 sessions.
   - All models are scored on the same resamples, so differences from the
     selected model get paired intervals.
5. **Rerun guard.** A second test run is refused unless `--rerun-reason`
   explains a genuine bug, and the reason would be kept in
   `evaluation_log.json`. None was needed.

## Results

![Precision-recall and reliability on test](../results/final_test/final_test.png)

Test partition, 1,849 sessions, 286 purchases. 95% intervals are in brackets.

| Model | Threshold | AP | ROC-AUC | Brier | Precision | Recall | F1 | TP | FP | FN | TN |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **Random forest, 17 inputs (selected)** | **0.330** | **0.766** [0.718, 0.810] | 0.935 | 0.067 | 0.659 | 0.745 | **0.700** [0.658, 0.739] | 213 | 110 | 73 | 1,453 |
| ↳ same model at 0.5 (reference) | 0.5 | 0.766 | 0.935 | 0.067 | 0.769 | 0.570 | 0.655 | 163 | 49 | 123 | 1,514 |
| Random forest, 16 inputs (no PageValues) | 0.212 | 0.400 [0.342, 0.463] | 0.786 | 0.111 | 0.337 | 0.626 | 0.438 [0.396, 0.480] | 179 | 352 | 107 | 1,211 |
| ↳ same model at 0.5 (reference) | 0.5 | 0.400 | 0.786 | 0.111 | 0.600 | 0.105 | 0.179 | 30 | 20 | 256 | 1,543 |
| Majority class | 0.5 | 0.155 | 0.500 | 0.155 | 0 | 0 | 0 | 0 | 0 | 286 | 1,563 |
| Class prior | 0.5 | 0.155 | 0.500 | 0.131 | 0 | 0 | 0 | 0 | 0 | 286 | 1,563 |
| Random baseline | 0.5 | 0.156 | 0.505 | 0.262 | 0.163 | 0.168 | 0.166 [0.125, 0.208] | 48 | 246 | 238 | 1,317 |

The 0.5 rows are references only. Each model's frozen threshold is the
predeclared result.

**Paired differences (selected minus comparator, same resamples):**

| Comparator | AP difference [95% CI] | F1 difference [95% CI] | Draws where selected is better |
| --- | --- | --- | ---: |
| 16 inputs, no PageValues | +0.366 [0.306, 0.420] | +0.261 [0.215, 0.306] | 100% |
| Majority class | +0.612 [0.568, 0.654] | +0.700 [0.658, 0.739] | 100% |
| Class prior | +0.612 [0.568, 0.654] | +0.700 [0.658, 0.739] | 100% |
| Random baseline | +0.610 [0.566, 0.651] | +0.534 [0.479, 0.586] | 100% |

**Test vs validation, selected model at 0.330:**

| | AP | ROC-AUC | Brier | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation (PIP-23) | 0.766 | 0.939 | 0.066 | 0.668 | 0.759 | 0.710 |
| Test (PIP-19) | 0.766 | 0.935 | 0.067 | 0.659 | 0.745 | 0.700 |

Every test value is well inside the validation interval: validation F1 was
0.669 to 0.749 and AP 0.722 to 0.810. The small drop in F1 is what we would
expect after choosing the threshold on validation.

## What the results mean

- **Accuracy is not the right headline.** Always predicting "no purchase" is
  already 84.5% accurate on test. The selected model reaches 90.1%, but the real
  gain shows in AP and F1: it finds 75% of buyers, and two in three sessions it
  flags actually buy.
- **The threshold choice holds up.** Moving from 0.5 to 0.330 finds 50 more
  buyers (213 vs 163) for 61 more false alarms (110 vs 49). F1 rises from 0.655
  to 0.700, the same tradeoff PIP-23 reported on validation.
- **Calibration.** The selected model's reliability bins track the diagonal:
  - In the largest bin (1,267 sessions, scored 0 to 0.1), it predicts 2.3% and
    2.2% buy.
  - The worst gaps are in mid-range bins of 46 to 66 sessions. In the 0.3 to
    0.4 bin it predicts 0.35 against 0.26 observed. In the 0.7 to 0.8 bin it
    predicts 0.75 against 0.89 observed.
  - Bins this small move by about ±0.1 by chance, so this agrees with PIP-16's
    decision to keep no calibrator.
- **PageValues still carries most of the signal.** Without it, the model needs
  a 0.212 threshold and raises 352 false alarms to find 179 buyers. Use it only
  where PageValues cannot be supplied (PIP-15, PIP-17).

## Handoff to the demo (PIP-18)

`results/final_test/app_handoff.json` gives the app exactly what was tested:

| Field | Value |
| --- | --- |
| Model file | `models/final/random_forest_all_17.joblib` |
| SHA-256 | `be5915e5…fbdb5197` |
| Inputs | all 17 |
| Threshold | 0.330 (`0.33014782102948703`) |
| Fallback without PageValues | `models/final/random_forest_without_pagevalues_16.joblib`, threshold 0.212 |

The app must:
- load these files unchanged and check the hash at startup
- predict a purchase when `predict_proba ≥ threshold`
- never refit, recalibrate or move the threshold
- follow PIP-17's display contract, which says influence is global only

## Limits

- **One test set, one time.** 1,849 sessions from the same site and year as
  training. The intervals cover sampling noise in this test set, not a change
  in time or in website. The data have no timestamps, so we cannot test on a
  later period.
- **Intervals are approximate.** The bootstrap treats predictor groups as
  independent. If the same visitor made several sessions with different
  inputs, those can't be linked (there are no user IDs), so the intervals may
  be slightly too narrow.
- **The 0.5 rows and the 16-input model are context, not new choices.** The
  selected model and its threshold were fixed before test. Nothing here should
  be used to pick a different model or threshold now. That would make this
  test result no longer a fair estimate.
- **PageValues availability.** The headline result assumes PageValues is
  available, computed the same way, at prediction time. If it isn't, the
  16-input result (AP 0.400) is the honest one.

## Outputs and reproduction

```bash
python -m src.evaluate_final --dry-run    # same code on validation; test stays locked
python -m unittest tests.test_evaluate_final
```

Do not run `python -m src.evaluate_final` without `--dry-run` again. The test
partition has been evaluated, and the script refuses a second run unless
`--rerun-reason` documents a genuine bug.

Files in `results/final_test/` (CSVs start with `run_id`, `split_id` and `seed`):

| File | Contents |
| --- | --- |
| `metrics.csv` | Each model at its frozen threshold (and the forests at 0.5), with test counts |
| `confusion_matrices.csv` | Confusion matrices, rows actual, columns predicted |
| `intervals.csv` | 95% grouped-bootstrap intervals for AP, ROC-AUC, Brier, precision, recall, F1 |
| `paired_differences.csv` | Selected model minus each comparator, paired intervals |
| `reliability.csv` | 10 equal-width bins with counts, every model |
| `predictions.csv` | Test row, label, predictor group, score and prediction per model |
| `final_test.png` | The figure above |
| `app_handoff.json` | The frozen artifact, hash and threshold for PIP-18 |
| `results.json` | Run settings, manifest checksum, test counts, metrics, checks, versions |
| `evaluation_log.json` | Every test run: time, commit, manifest, rerun reason (one run) |
