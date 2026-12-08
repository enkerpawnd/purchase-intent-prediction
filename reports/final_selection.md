# PIP-23: Final model, feature set and threshold

Run with `python -m src.select_final` (Python 3.14.10, scikit-learn 1.9.1),
run `final-34f78ddb39ea`, split `split-8b25e438ab683c89`, seed **42**. Models
were fitted on the **training rows** (8,632 sessions, 1,336 purchases). The
threshold was set on **validation** (1,849 sessions, 286 purchases). The test
partition was not read. The freeze manifest is
[reports/freeze_manifest.json](freeze_manifest.json), for commit `295df8f`.

## Short answer

- **Selected model:** random forest on **all 17 inputs**, unweighted, no
  calibrator, with the PIP-14 settings (`max_depth=none, max_features=0.5,
  min_samples_leaf=20`, 300 trees).
- **Threshold: 0.330.** This is the PIP-03 rule, maximum purchase F1 on
  validation. At it, validation precision is 0.668, recall 0.759 and F1 0.710,
  against 0.749, 0.584 and 0.656 at 0.5. Applying the same rule to out-of-fold
  training scores gives 0.342, almost the same, so the threshold is not a
  validation fluke.
- **Frozen next to it for test:**
  - the 16-input model without PageValues (threshold 0.212), as the result that
    does not rely on PageValues
  - the majority-class and class-prior dummies and the random baseline (at 0.5)
- **All five models are saved in `models/final/`** and hashed in the manifest.
  From now on, `load_test_partition("PIP-19")` opens the test set only while the
  data, split, core code and these five files are unchanged.
- **This needs all three members' sign-off in the PIP-23 issue** before PIP-19
  starts. After the freeze, no choice may change because of a new result.

## The choices

| Choice | Decision | Why |
| --- | --- | --- |
| Model family | Random forest | PIP-14 recommended it for both feature sets. XGBoost was tied (within one SD; CV AP 0.745 vs 0.747) and logistic regression was 0.07 behind. PIP-14 breaks ties by simplicity (logistic regression → forest → XGBoost): the forest has fewer interacting settings and no sequential fitting. |
| Feature set | All 17 inputs (selected); 16 without PageValues (counterpart) | PIP-15: CV AP 0.747 with PageValues vs 0.376 without. Following PIP-15's suggestion, the 17-input model is the main result and the 16-input model is frozen next to it for when PageValues cannot be supplied. |
| Settings | `max_depth=none, max_features=0.5, min_samples_leaf=20` (17); `max_depth=10`, otherwise the same (16) | PIP-14 tuning on the five training CV folds |
| Weighting | Unweighted | PIP-14 and PIP-16: weighting gave no AP gain and overestimated probabilities |
| Calibration | None | PIP-16: no calibrator lowered CV Brier beyond fold noise, and isotonic lowered AP |
| Threshold | Max purchase F1 on validation, ties to the larger threshold | PIP-03 protocol rule |
| Comparators | Majority-class and class-prior dummies, random baseline, and the 16-input counterpart | Issue requirement; the same baselines as PIP-06 and PIP-14 |

The run re-checks these choices instead of copying them:

- The refit forests reproduce the PIP-14 validation scores exactly.
- Their out-of-fold scores reproduce the PIP-14 per-fold CV AP exactly (17
  inputs: 0.787, 0.748, 0.714, 0.746, 0.741).
- PIP-16's selection for both models is "unweighted, no calibrator".

All seven checks in `results.json` pass.

## Threshold and the precision/recall tradeoff

![Precision, recall and F1 against the threshold on validation](../results/final_selection/threshold_tradeoff.png)

Selected model, validation (286 purchases):

| Threshold | Predicted purchases | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.20 | 426 | 0.566 | 0.843 | 0.677 |
| 0.30 | 351 | 0.635 | 0.780 | 0.700 |
| **0.330 (frozen)** | **325** | **0.668** | **0.759** | **0.710** |
| 0.40 | 280 | 0.700 | 0.685 | 0.693 |
| 0.50 (reference) | 223 | 0.749 | 0.584 | 0.656 |
| 0.60 | 174 | 0.810 | 0.493 | 0.613 |

- **Moving from 0.5 to 0.330** finds 50 more purchases (217 vs 167) for 52 more
  false alarms (108 vs 56). Recall rises by 0.175 and precision falls by 0.081.
- **F1 is flat between about 0.30 and 0.40** (0.69 to 0.71), so the exact value
  matters little.
- **The same rule on out-of-fold training scores** picks 0.342. At that value
  validation F1 is 0.705, against 0.710 at 0.330.
- No business costs were invented. A site that cares more about false alarms,
  or about missed buyers, would pick a different point on this curve, but that
  is outside this project.

**Without PageValues** the threshold is 0.212 (validation precision 0.330,
recall 0.601, F1 0.426). At 0.5 that model finds only 31 of 286 purchases
(recall 0.108), which is why it needs its own lower threshold.

## What is frozen

| Model | Role | Inputs | Threshold | Validation AP | Precision | Recall | F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `random_forest_all_17` | **Selected** | 17 | 0.330 | 0.766 | 0.668 | 0.759 | 0.710 |
| `random_forest_without_pagevalues_16` | Counterpart without PageValues | 16 | 0.212 | 0.352 | 0.330 | 0.601 | 0.426 |
| `majority_class` | Dummy baseline | none | 0.5 | 0.155 | 0 | 0 | 0 |
| `class_prior` | Dummy baseline | none | 0.5 | 0.155 | 0 | 0 | 0 |
| `random_baseline` | Random baseline | none | 0.5 | 0.154 | 0.150 | 0.154 | 0.152 |

- These are development numbers on validation. Validation also set the two
  forest thresholds, so their precision, recall and F1 here are slightly
  optimistic. PIP-19's test results are the ones to report as final.
- **Baselines keep 0.5.** The dummies give every session the same score, so
  maximizing F1 would just turn them into "always purchase". At 0.5 they mean
  what they are meant to mean: never predict a purchase.
- **The random baseline** predicts purchase for each session with probability
  0.155 (the training purchase rate), using seed 42. Its rule is stored in
  `models/final/random_baseline.json`, and PIP-19 must apply it in source row
  order to get the same draws.
- **The forests are fitted on training rows only.** Nothing is refit on
  validation or test, as the protocol requires.

## The freeze manifest

`python -m src.holdout freeze` wrote `reports/freeze_manifest.json`. It records:

- the full hash of the commit that holds the frozen models and selection
  (`295df8f…`)
- checksums of the source CSV, the split and the four core code files
  (`evaluation.py`, `feature_sets.py`, `preprocessing.py`, `split_data.py`)
- the selected model, and for each of the five frozen models its file, file
  hash, input set and threshold
- a checksum over all of the above

`python -m src.holdout check` confirms the manifest still matches without
reading any test row. The freeze command refuses to run until every frozen file
is committed and unchanged. Any later change to these files keeps the test set
locked until someone deliberately re-freezes.

**Before PIP-19 starts:**

1. All three members sign off in the PIP-23 issue.
2. This branch is merged with a **merge commit**, not a squash, so the commit in
   the manifest stays in `main`'s history.
3. Nobody edits the four core code files or `models/final/` afterwards. If one
   must change, write down why, then re-run the selection and the freeze.

## Limits

- **Validation chose the threshold and reports the result.** The precision,
  recall and F1 in this report are optimistic for that reason. The out-of-fold
  check (0.342) suggests the effect is small.
- **One site, one year, no timestamps.** The frozen thresholds assume test
  sessions look like training sessions. They come from the same split, so they
  should, but nothing here says how the model would do on a later period or
  another site.
- **PageValues availability is assumed for the selected model.** If the app
  cannot get PageValues in the same form, it must use the 16-input model. It
  must never feed the 17-input model a zero (PIP-15, PIP-17).
- **XGBoost was not refit.** It was tied with the forest and not chosen, so
  `libomp` missing on the machine that ran this does not affect the frozen
  models.
- **The saved models are scikit-learn 1.9.1 pickles.** Load them with the same
  versions (see `requirements.txt` and `results.json`). The manifest hashes the
  files, not the library.

## Outputs and reproduction

```bash
python -m src.select_final     # about 65 s
python -m unittest tests.test_select_final tests.test_holdout
python -m src.holdout check    # verify the freeze; reads no test row
```

The script reads the published PIP-14 and PIP-16 results and refuses inputs
made on a different split. If a model file already on disk gives identical
scores, it is not rewritten, so the frozen hashes stay stable across reruns.

Files in `results/final_selection/` (CSVs start with `run_id`, `split_id` and
`seed`):

| File | Contents |
| --- | --- |
| `frozen_models.csv` | Each frozen model: role, inputs, threshold, file, file hash, validation metrics |
| `threshold_tradeoff.csv` | Both forests at 0.5, validation max-F1 and OOF max-F1, on OOF training and validation |
| `precision_recall_grid.csv` | Precision, recall and F1 on validation at thresholds 0.05 to 0.95 |
| `freeze_candidate.json` | The list that `python -m src.holdout freeze` turns into the manifest |
| `threshold_tradeoff.png` | The figure above |
| `results.json` | Decisions and reasons, thresholds, per-fold CV AP, checks, input checksums, versions |
| `run_log.json` | Runtime and which model files were rewritten |

The frozen models are in `models/final/` (committed; the rest of `models/` stays
ignored).
