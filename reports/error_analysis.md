# PIP-17: Validation errors and influential inputs

Run with `python -m src.analyze_errors` (Python 3.14.10, scikit-learn 1.9.1),
run `errors-6017c727c20f`, split `split-8b25e438ab683c89`, seed **42**. Only the
**validation** partition (1,849 sessions, 286 purchases) is scored. The test
partition was not read.

The models are the four PIP-14 shortlisted models: random forest and XGBoost,
each with all 17 inputs (`all_17`) and without PageValues
(`without_pagevalues_16`). All four are unweighted with no calibrator, as PIP-16
kept. The random forest is the recommended model for each feature set.

## Short answer

- **Most missed purchases have PageValues = 0.** At the 0.5 reference threshold
  the recommended 17-input forest flags **none** of the 1,453 PV = 0 sessions,
  so it misses all 53 purchases among them (45% of its misses). At the
  validation max-F1 threshold (0.330), PV = 0 is 51 of its 69 misses (74%).
- **Returning visitors are harder.** They make up 85% of validation sessions but
  90% of misses at 0.5. Recall is 0.495 for returning visitors vs 0.833 for new
  visitors, and AP is 0.684 vs 0.899.
- **November has the most errors.** It holds 45% of the forest's misses and 46%
  of its false alarms at 0.5 (53 FN, 26 FP), and the lowest AP among stable months
  (0.703).
- **The most confident false alarms look like buyers.** The top false positives
  all have PageValues > 0 (16 to 66), zero bounce rate, and long
  product-page time. The most confident misses all have PageValues = 0.
- **Small groups are flagged, not ranked.** February has no purchases (AP and
  ROC-AUC are not defined). June, July, August and VisitorType "Other" are
  marked unstable.
- **Global influence:** PageValues dominates the 17-input models (AP drop 0.56).
  Next are Month (0.045) and BounceRates/ExitRates (0.02 to 0.03). Without
  PageValues, Month, ProductRelated_Duration and ExitRates lead (0.04 to 0.07).
  This is **global** influence only. No local (per-prediction) method was used,
  so PIP-18 must not present it as the reason for one prediction.
- **Correlated inputs share credit.** Shuffling BounceRates and ExitRates together
  costs 0.074 AP, more than the sum of each alone (0.056). So one-at-a-time
  importance understates the pair.
- These are development results on validation, not final performance. PIP-23
  owns the final threshold and model.

## How it works

**Scores.** The XGBoost validation scores are read from
`results/tuning/predictions.csv` (PIP-14). The two random forests are refit from
their PIP-14 settings on the training rows, and the run checks that they
reproduce the PIP-14 validation scores exactly. Refitting is needed for the
correlated-input check. (XGBoost could not be imported on the machine that made
this run because `libomp` was missing, so its committed scores and importance
are reused instead of refit.)

**Thresholds.** Errors are counted at two thresholds:

- the 0.5 reference
- each model's validation max-F1 threshold (`select_f1_threshold`), which is
  0.330 for the 17-input forest and 0.212 for the 16-input forest

Neither one is the final threshold.

**Subgroups.** Each model and threshold is broken down by Month, VisitorType and
PageValues = 0 vs > 0. Each row reports:

- totals, purchases and the confusion counts
- precision, recall and false positive rate
- the group's share of all FN and FP
- AP and ROC-AUC

Groups appear in a fixed order (calendar month, then visitor type). They are
never sorted by a metric.

**Stability rule.** A group is `single_class` if it has only one class, and then
AP and ROC-AUC are left blank. A group is `unstable` if it has fewer than 50
sessions, or fewer than 10 of either class. Otherwise it is `ok`. Unstable
groups keep their counts, but their rates should not be compared.

**Error examples.** For each model: the 8 false positives with the highest score
and the 8 false negatives with the lowest score at 0.5, with all 17 raw inputs.
The columns `wrong_at_<rule>` show which thresholds get each one wrong.

**Global influence.** Reused from PIP-15 (`permutation_importance.csv`): the
mean drop in validation AP over 20 shuffles of one **original** input (seed 42).
Shuffling happens before encoding, so a one-hot block like Month is shuffled as
one input and needs no mapping back. `encoded_feature_map.csv` still maps all
74 encoded columns (73 without PageValues) to their original input and category
level, so PIP-18 can label anything it shows.

**Correlated inputs.** For the four correlated pairs (each page count with its
duration, and BounceRates with ExitRates), the recommended forests are rescored
with both members shuffled together and with each member shuffled alone (20
repeats each).

## Errors by subgroup

Recommended forest, all 17 inputs (validation, 286 purchases).

| Group | n | Purchases | FN @0.5 | FP @0.5 | Recall @0.5 | FN @max-F1 | FP @max-F1 | Recall @max-F1 | AP | Stability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **All** | 1,849 | 286 | 119 | 56 | 0.584 | 69 | 108 | 0.759 | 0.766 | ok |
| PV = 0 | 1,453 | 53 | 53 | 0 | 0.000 | 51 | 4 | 0.038 | 0.170 | ok |
| PV > 0 | 396 | 233 | 66 | 56 | 0.717 | 18 | 104 | 0.923 | 0.838 | ok |
| New_Visitor | 264 | 72 | 12 | 6 | 0.833 | 11 | 9 | 0.847 | 0.899 | ok |
| Returning_Visitor | 1,576 | 212 | 107 | 50 | 0.495 | 58 | 99 | 0.726 | 0.684 | ok |
| Other | 9 | 2 | 0 | 0 | — | 0 | 0 | — | — | unstable |
| Feb | 22 | 0 | 0 | 0 | — | 0 | 0 | — | — | single_class |
| Mar | 288 | 28 | 12 | 5 | 0.571 | 3 | 10 | 0.893 | 0.846 | ok |
| May | 512 | 59 | 20 | 7 | 0.661 | 5 | 23 | 0.915 | 0.875 | ok |
| June | 22 | 1 | 0 | 0 | — | 0 | 0 | — | — | unstable |
| Jul | 62 | 9 | 5 | 2 | — | 5 | 4 | — | — | unstable |
| Aug | 57 | 9 | 3 | 2 | — | 2 | 2 | — | — | unstable |
| Sep | 64 | 15 | 5 | 0 | 0.667 | 5 | 4 | 0.667 | 0.790 | ok |
| Oct | 91 | 20 | 9 | 6 | 0.550 | 7 | 6 | 0.650 | 0.753 | ok |
| Nov | 468 | 113 | 53 | 26 | 0.531 | 34 | 40 | 0.699 | 0.703 | ok |
| Dec | 263 | 32 | 12 | 8 | 0.625 | 8 | 19 | 0.750 | 0.718 | ok |

"—" marks a rate that is not shown because the group is unstable or single-class.
The CSV still holds those values.

What the table shows:

- **PageValues = 0 is the main blind spot.** Within PV = 0, AP is only 0.170
  (3.6% of these sessions buy). Even at max-F1 the forest finds 2 of 53. Within
  PV > 0, AP is 0.838.
- **Lowering the threshold moves errors around.** At max-F1, misses fall from
  119 to 69 and false alarms rise from 56 to 108. Almost all of the new alarms
  are PV > 0 returning visitors.
- **The XGBoost 17-input model has the same pattern.** At 0.5 it has 114 FN and
  66 FP, and it also flags no PV = 0 session. Its full rows are in
  `subgroup_errors.csv`.

**Without PageValues** (recommended 16-input forest), the model is much weaker
(AP 0.352). At 0.5 it predicts only 62 purchases, so it misses 255 of 286. At its
max-F1 threshold (0.212) it finds 172 purchases but raises 349 false alarms. 281
of those alarms are PV = 0 sessions, and November alone has 157. Without
PageValues, errors spread across all groups instead of falling on PV = 0.

## Error examples

The most confident errors of the recommended 17-input forest (from
`error_examples.csv`, abridged; BR = BounceRates, ER = ExitRates, PR =
ProductRelated pages / seconds):

| Type | Row | Score | Month | Visitor | PageValues | BR | ER | PR pages | PR seconds |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP | 7242 | 0.926 | Nov | New | 29.5 | 0.000 | 0.005 | 16 | 687 |
| FP | 8879 | 0.837 | Nov | New | 62.3 | 0.000 | 0.001 | 32 | 2,289 |
| FP | 4332 | 0.797 | May | New | 16.5 | 0.000 | 0.005 | 21 | 1,633 |
| FP | 9651 | 0.790 | Dec | Returning | 65.7 | 0.000 | 0.014 | 22 | 1,275 |
| FN | 6700 | 0.009 | Oct | Returning | 0.0 | 0.200 | 0.200 | 1 | 0 |
| FN | 12168 | 0.016 | Dec | Returning | 0.0 | 0.000 | 0.005 | 31 | 3,117 |
| FN | 9887 | 0.024 | Dec | Returning | 0.0 | 0.006 | 0.023 | 37 | 1,303 |
| FN | 7600 | 0.031 | Nov | Returning | 0.0 | 0.200 | 0.200 | 3 | 0 |

- The false alarms have every sign of a buyer: high PageValues, no bounces, and
  long product browsing. Nothing in the 17 inputs tells them apart from real
  purchases.
- Some misses are single-page bounce sessions (rows 6700 and 7600) that still
  bought. They might be a return to finish a purchase started earlier, which the
  session summary cannot show.
- Other misses (rows 12168 and 9887) browse a lot but have PageValues = 0. The
  model gives this pattern a low score because, in training, most such sessions
  do not buy.

## Global influence

![Global permutation influence for the recommended forests](../results/error_analysis/global_influence.png)

Top inputs by validation AP drop (mean over 20 shuffles; SD in brackets).

| Rank | Forest, all 17 | Forest, 16 (no PV) | XGBoost, all 17 | XGBoost, 16 (no PV) |
| ---: | --- | --- | --- | --- |
| 1 | PageValues 0.564 (0.011) | Month 0.067 (0.015) | PageValues 0.548 (0.012) | ProductRelated_Duration 0.064 (0.013) |
| 2 | Month 0.045 (0.005) | ProductRelated_Duration 0.055 (0.012) | Month 0.046 (0.006) | Month 0.062 (0.016) |
| 3 | BounceRates 0.029 (0.007) | ExitRates 0.040 (0.014) | ExitRates 0.021 (0.007) | ExitRates 0.061 (0.017) |
| 4 | ExitRates 0.025 (0.009) | ProductRelated 0.020 (0.007) | BounceRates 0.019 (0.006) | ProductRelated 0.019 (0.007) |
| 5 | ProductRelated 0.020 (0.005) | Administrative 0.013 (0.005) | ProductRelated_Duration 0.010 (0.005) | BounceRates 0.014 (0.006) |
| 6 | ProductRelated_Duration 0.009 (0.003) | VisitorType 0.013 (0.005) | Administrative 0.010 (0.005) | TrafficType 0.009 (0.007) |

- Each model lists only its own inputs: 17 for `all_17` and 16 for
  `without_pagevalues_16`. The figure cuts bars at 0.08 so the smaller inputs
  can be seen. PageValues is labelled "(bar cut)".
- The two families agree on the top inputs. SpecialDay, Browser, Region and the
  Informational pair are near zero or slightly negative (noise) for every model.
- **What this is:** how much the model's ranking of validation sessions as a
  whole depends on each input. **What this is not:** the reason for any single
  prediction. A large global drop does not mean the input moved one session's
  score. No supported local method (such as SHAP or LIME) was run, so this
  report makes no local claim.

### Correlated inputs

Recommended forests, AP drop when shuffling the pair together vs each member
alone:

| Feature set | Pair | Joint | Alone 1 | Alone 2 | Sum alone | Joint − sum |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all_17 | BounceRates + ExitRates | 0.074 | 0.028 | 0.028 | 0.056 | +0.018 |
| all_17 | ProductRelated + duration | 0.037 | 0.020 | 0.011 | 0.031 | +0.006 |
| all_17 | Administrative + duration | 0.023 | 0.010 | 0.006 | 0.016 | +0.007 |
| all_17 | Informational + duration | −0.001 | −0.000 | −0.002 | −0.002 | +0.001 |
| 16 | BounceRates + ExitRates | 0.074 | 0.012 | 0.047 | 0.059 | +0.015 |
| 16 | ProductRelated + duration | 0.061 | 0.017 | 0.046 | 0.063 | −0.002 |
| 16 | Administrative + duration | 0.018 | 0.014 | −0.000 | 0.013 | +0.005 |
| 16 | Informational + duration | −0.001 | 0.001 | −0.001 | −0.000 | −0.001 |

- When one member of a pair is shuffled, the model can partly fall back on the
  other, so each alone looks less important than the pair.
- How credit splits within a pair is not stable. With 17 inputs, BounceRates and
  ExitRates get equal shares. Without PageValues, ExitRates gets four times as
  much. PIP-18 should show pairs together, or attach the correlated-input note.

## Display contract for PIP-18

`results/error_analysis/display_contract.json` (schema version 1) is what the
PIP-18 app should read and follow:

- **Probability.** Show `predict_proba` of the saved unweighted pipeline, with
  no calibrator, labelled "Estimated purchase probability". Add the caveat that
  it comes from a session summary on one website and is not a guarantee.
- **Predicted class.** A session is predicted to buy when its probability is at
  least the threshold. The threshold comes from `reports/freeze_manifest.json`
  (PIP-23). Until that exists, use 0.5 and say it is a reference value.
- **Influence.**
  - Type is `global` and `local_explanations_supported` is `false`.
  - The app must show this label: "Global influence: how much the model relies
    on each input across all validation sessions. It does not explain this
    particular prediction."
  - Wording such as "because", "drove this prediction" or "this session's top
    reasons" is forbidden.
  - The ranked inputs (AP drop and SD) for the recommended forest of each
    feature set are included, with the correlated-input note.
- **Input warnings.**
  - Unseen category levels: the model has learned nothing for them, so warn.
  - Numeric values above the training 99th percentile: warn, but still accept
    them. The training min, p99 and max are included.
  - PageValues = 0: tell the user the model almost never predicts a purchase
    for these sessions (0 of 1,453 flagged at 0.5).
  - PageValues unavailable: switch to the 16-input model. Never enter 0 as a
    placeholder.
- **Scope statement.** One website, one year, no timestamps or user IDs. Results
  do not carry over to other periods, other sites, or an earlier point in a
  session.

## Limits

- **Global only.** Permutation importance measures reliance across the whole
  validation set. It cannot explain one prediction, and PIP-18 must not suggest
  it does.
- **Correlated features.** Permutation breaks the link between correlated
  inputs, so the model is scored on unrealistic rows, and credit within a pair
  is split arbitrarily. The joint-shuffle table bounds this for the known pairs.
  Other links (for example Month with SpecialDay) are not tested.
- **Importance is not causation.** A high AP drop means the model uses the input.
  It does not mean that changing the input would change whether someone buys.
  PageValues in particular sums the value of pages seen before past purchases,
  so it partly reflects purchase behaviour (PIP-15).
- **One site, one year.** All data come from one online store. Month effects
  (November) may reflect that year's promotions and may not repeat.
- **No timing information.** The data have no timestamps or session order, so
  errors cannot be studied over time or within a session. Repeat visits by the
  same user cannot be linked.
- **Validation only.** Subgroups use the same validation set that set the
  max-F1 threshold, so the max-F1 rows are optimistic. Groups with fewer than
  50 sessions or fewer than 10 of a class are too small to compare.
- **XGBoost not refit here.** Its scores and importance are the committed PIP-14
  and PIP-15 outputs, because the machine running this lacked `libomp`. The
  forests were refit and match PIP-14 exactly.

## Outputs and reproduction

```bash
python -m src.analyze_errors     # about 40 s
python -m unittest tests.test_analyze_errors
```

The script reads the published PIP-14, PIP-15 and PIP-16 results, so rerun
`python -m src.tune_models` and `python -m src.analyze_pagevalues` first if those
change. It refuses inputs made on a different split, and records each input
file's checksum in `results.json`.

Files in `results/error_analysis/` start with `run_id`, `split_id` and `seed`:

| File | Contents |
| --- | --- |
| `subgroup_errors.csv` | Per model, threshold and group: counts, confusion, rates, FN/FP share, AP, ROC-AUC, stability |
| `error_examples.csv` | The 8 most confident FPs and FNs per model, with all 17 raw inputs |
| `global_influence.csv` | Ranked permutation AP drop per model, on its own inputs |
| `correlated_inputs.csv` | Joint vs individual shuffles for the four correlated pairs |
| `encoded_feature_map.csv` | Every encoded column mapped to its original input and category level |
| `display_contract.json` | The PIP-18 display contract |
| `global_influence.png` | The figure above |
| `results.json` | Settings, thresholds, input checksums, checks, versions |
| `run_log.json` | Runtime; the only file that changes between reruns |
