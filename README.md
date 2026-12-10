# Purchase Intent Prediction

Predict whether an online shopping session ends in a purchase (`Revenue`) using
the UCI Online Shoppers Purchasing Intention Dataset. The source CSV has 12,330
sessions, 17 predictors and one Boolean target; this is classification, not a
prediction of the amount spent.

## Project layout

```text
data/
  raw/          Original, attributed source CSV; keep unchanged
  processed/    Versioned frozen split manifests; other generated data ignored
models/         Generated fitted pipelines and model artifacts (ignored)
notebooks/      Exploratory notebooks; put reusable logic in src/
reports/        Written reports and manual reproduction evidence
results/        Generated metrics, tables and figures (selected evidence versioned)
src/            Reusable source code and runnable entry points
```

Run the commands below from the repository root unless stated otherwise. Use
repository-relative paths in code, notebooks and configuration. The frozen split
manifests are versioned; other generated artifacts are ignored. Intentionally
select any small results to publish later.

## Environment and installation

The selected baseline is **Homebrew CPython 3.14.8**, recorded in
`.python-version`. The project `.venv` was created from that interpreter and its
Python dependencies were installed successfully on macOS arm64 using pip
26.2.1. Homebrew manages the base Python installation, so project dependencies
are installed in `.venv`.

The full model/application environment has **not been runtime-tested**. The
dataset audit, frozen split, training exploration and preprocessing checks ran
successfully. Preprocessing checks also fit/save/reload small logistic regression
and random forest pipelines on training rows; they do not verify XGBoost or the
application libraries.
XGBoost's separate OpenMP
runtime (`libomp`) was installed with Homebrew for PIP-13, which trains and
reloads XGBoost pipelines. Other runtime checks and second-teammate reproduction remain manual. See
[reports/reproduction.md](reports/reproduction.md) for the installation record
and pending checks.

Pinned project libraries in `requirements.txt`:

| Library      | Version |
| ------------ | ------- |
| pandas       | 3.1.1   |
| scikit-learn | 1.9.1   |
| XGBoost      | 3.4.1   |
| matplotlib   | 3.11.2  |
| Streamlit    | 1.67.0  |

`requirements.txt` also pins NumPy, SciPy and the resolved transitive Python
dependencies installed on this Mac. It is an environment snapshot, without
package hashes or a cross-platform resolver lock. Installation on Windows and
Linux has not been checked; platform-specific dependencies may differ.

### macOS with Homebrew

From the repository root, use Homebrew's versioned Python formula. If it is not
installed, run `brew install python@3.14`. Homebrew may supply a newer 3.14 patch
in future; the interpreter used for the recorded installation reports
`Python 3.14.8`. The `.python-version` file records this baseline but does not
make Homebrew install or select an exact patch.

```bash
"$(brew --prefix python@3.14)/bin/python3.14" --version
"$(brew --prefix python@3.14)/bin/python3.14" -m venv .venv
source .venv/bin/activate
python -m pip install pip==26.2.1
python -m pip install -r requirements.txt
```

For the environment already created in this checkout, just run
`source .venv/bin/activate`. In Zed, open a Python file, run
**toolchain: select** from the command palette and select `.venv/bin/python`.

### Other platforms

Use a separately installed CPython 3.14.8. For Linux, create the environment
with `python3.14 -m venv .venv`, then follow the activation and pip commands
above. On Windows (PowerShell):

```powershell
py -3.14 --version
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install pip==26.2.1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use `.venv\Scripts\python.exe` in place of
`python` in the remaining commands. On macOS, XGBoost requires the OpenMP
runtime. Before using XGBoost, install it with `brew install libomp`; installing
the Python wheel alone does not supply this runtime. This remains outstanding
on the setup machine. See the
[XGBoost installation documentation](https://xgboost.readthedocs.io/en/stable/install.html).

## Dataset location and attribution

The unchanged team-supplied CSV is included at
`data/raw/online_shoppers_intention.csv`, so no separate download or path outside
the checkout is needed. See [data/raw/README.md](data/raw/README.md) for the
source, license, citation, expected checksum and replacement instructions.

The [PIP-02 source audit](reports/source_dataset_audit.md) records verified
counts, the feature dictionary, category coverage, range flags and the policy
to retain all sessions while grouping identical predictors for future splits.
The [executed audit notebook](notebooks/02_source_dataset_audit.ipynb) provides
rerunnable verification; the report includes a terminal command that uses the
existing environment without Jupyter.

Source: Sakar, C. & Kastro, Y. (2018). _Online Shoppers Purchasing Intention
Dataset_ [Dataset]. UCI Machine Learning Repository.
[doi:10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q).
The dataset is distributed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/),
as stated on the [UCI dataset page](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset).
This attribution applies to the dataset; it does not assign a license to the
project's code.

## Load the CSV

After activating the environment, manually run:

```bash
python src/load_data.py
```

Expected: `Loaded 12330 rows and 18 columns.` followed by the first five rows.
The loader finds the bundled CSV relative to its own source file, so its default
data location does not depend on the working directory. It only reads the CSV;
it does not clean, split or train on the data. To use a different file:

```bash
python src/load_data.py --data-path data/raw/online_shoppers_intention.csv
```

A supplied relative path is resolved from the current working directory.

## Training, evaluation and application entry points

### Frozen split and evaluation protocol (PIP-03)

The frozen split manifests are included in the repository. After activating
the environment, verify them:

```bash
python src/split_data.py --check
```

The reusable implementation is in `src/split_data.py`. The fixed-seed,
purchase-stratified manifests are at
`data/processed/splits/{train,validation,test}.csv`, with `metadata.json` recording
configuration, class counts, checks and one source checksum linking saved row
positions to their CSV. Identical predictor groups stay together. These four
files are versioned so every teammate uses the same assignments.

To reproduce the manifests if absent, run `python src/split_data.py`.
Existing manifests are checked without being overwritten; `--check` only
validates an existing bundle. Other generated processed data remains ignored.

The frozen sizes are **8,632 train / 1,849 validation / 1,849 test**. Five
training-only CV folds are saved in `train.csv`; validation/test never enter CV.
Use `load_development_splits` and `iter_training_cv` from `src.split_data` instead
of making new splits. The loader returns train and validation sessions only; select
them with `data.loc[row_index]`. The [evaluation protocol](reports/evaluation_protocol.md)
explains the split and CV choices, records actual class/fold counts, and defines
the metrics, validation F1 threshold rule and one-time final-test boundary.
Development EDA uses training rows only. Only the PIP-06 dummies, PIP-07/PIP-09
logistic regression, the PIP-12 random forest, PIP-13 XGBoost, the PIP-14 tuned models, the PIP-15 exploratory 14-input models, the PIP-16 calibrated variants and the models in the PIP-17 error analysis have been evaluated, on validation. The test partition
has been evaluated **once**, by PIP-19, for the five models frozen in PIP-23; see
[reports/final_test.md](reports/final_test.md).

### Locked test partition (PIP-24)

Test sessions load only through `src/holdout.py`. PIP-23 committed
`reports/freeze_manifest.json`; the loader refuses unless it still matches the
data, split, core code and frozen models. Only PIP-19 may unlock it
(`python -m src.holdout check` verifies the freeze without reading test rows). See
[test access is locked](reports/evaluation_protocol.md#test-access-is-locked).

```bash
python -m unittest tests.test_holdout tests.test_holdout_isolation
```

### Training exploration and feature availability (PIP-04)

Read [what the training sessions tell us](reports/training_data_exploration.md)
for five figures and explanations of purchase rates, long-tailed activity,
recorded zeros, rare categories and relationships between measurements. All
summaries use the 8,632 frozen training sessions. To reproduce them:

```bash
python -m src.explore_training_data
python -m unittest discover -s tests
```

Reusable analysis lives in `src/explore_training_data.py`; the selected figures,
small summary tables and provenance are retained in `results/eda/`. No notebook
or additional dependency is needed. The script checks the frozen split before
selecting training rows, preserves the source CSV and fits no preprocessing or
models.

The [feature availability notes](reports/feature_availability.md) define raw
types, likely collection needs and missing/unseen-input handling for the future
app. [src/feature_sets.py](src/feature_sets.py) provides the required 17-input
and 16-input (without PageValues) lists, plus the optional 14-input list without
PageValues, BounceRates and ExitRates. PageValues is strongly associated with
purchase in training, but its computation timing is unresolved; this exploration
does not establish label leakage or live-site readiness.

### Reusable preprocessing

The preprocessing request corresponds to **PIP-05** in the local issue plan;
PIP-04 above is the completed training exploration. Implementation is in
[src/preprocessing.py](src/preprocessing.py), with the input contract, usage and
verification evidence in [reports/preprocessing.md](reports/preprocessing.md).

Use `split_features_target` to separate Revenue, then `make_model_pipeline` to
combine an estimator with raw-input validation, one-hot category encoding,
consistent Boolean handling and numeric scaling. All three feature variants
are supported. Use `scale_numeric=True` for logistic regression and `False` for
tree models. Pass the whole unfitted pipeline to training CV so learned
statistics and vocabularies stay within each fit fold. Missing/invalid required
values raise an explicit error; unseen categories produce an all-zero block
for that field.

To verify raw-session prediction after saving/reloading:

```bash
python -m unittest discover -s tests
python -m src.check_preprocessing
```

The check command fits six small training-only pipelines (logistic regression
and random forest, each feature variant), saves them to the ignored
`models/preprocessing_smoke/` directory, and verifies normal and unseen-category
inference after reloading. These are smoke artifacts; model selection and
validation/test performance evaluation belong to later modeling tasks.

### Dummy baselines and common evaluation output

```bash
python -m src.baselines
python -m unittest tests.test_baselines
```

Fits majority-class and class-prior dummies on training labels only and scores
the validation partition (never test). `src/evaluation.py` holds the shared
metrics, threshold rule, zero-division handling (undefined precision/F1 = 0) and
export format that later models should reuse. Results, with run ID, split ID and
seed on every row, are written to `results/baselines/`; see
[reports/baseline_results.md](reports/baseline_results.md). Validation floors:
AP 0.1547, ROC-AUC 0.5, F1 0.2679.

### Logistic regression (PIP-07)

```bash
python -m src.train_logistic
python -m unittest tests.test_train_logistic
```

Compares eight L2 logistic regression settings (C x unweighted/balanced) on the
frozen training CV folds, refits the best on all training rows and evaluates it
on validation against both dummies (never test). Writes the result table, PR
curve, reliability bins, confusion matrices and runtimes to
`results/logistic_regression/`, and saves the fitted pipeline to the ignored
`models/logistic_regression/all_17_logistic.joblib`. Validation AP 0.664 vs
0.155 for the dummies; class weighting leaves probabilities overestimated. See
[reports/logistic_regression.md](reports/logistic_regression.md).

### PageValues dependence (PIP-09)

```bash
python -m src.pagevalues_study
python -m unittest tests.test_pagevalues_study
```

Tunes logistic regression separately on all 17 inputs, on 16 inputs without
PageValues and on PageValues alone (same training CV folds and grid), then scores
validation overall and split by PageValues = 0 / > 0, with permutation importance
for the full model. Removing PageValues drops CV AP from 0.647 to 0.332 (paired
drop 0.315, SD 0.043); PageValues alone reaches 0.617. This measures dependence,
not leakage. Outputs go to `results/pagevalues/logistic_regression/`; see
[reports/pagevalues.md](reports/pagevalues.md). The tree models reuse `run_study`.

### Random forest (PIP-12)

```bash
python -m src.train_random_forest
python -m unittest tests.test_train_random_forest
```

Tunes a 300-tree random forest (leaf size x none/balanced/balanced_subsample
weighting) separately on all 17 inputs and on the 16 without PageValues, using the
frozen training CV folds. Refits the best setting for each, scores validation and
compares with logistic regression and the dummies, then runs the PIP-09 PageValues
study for the forest. Validation AP 0.746 vs 0.664 for logistic regression (paired
CV gain 0.090, SD 0.017); without PageValues 0.350 vs 0.331. Unweighted won on both
feature sets. Writes `results/random_forest/` (including OOF training scores for
PIP-16, git-ignored) and `results/pagevalues/random_forest/`; takes about 3 min. See
[reports/random_forest.md](reports/random_forest.md).

### XGBoost (PIP-13)

```bash
python -m src.train_xgboost
python -m unittest tests.test_train_xgboost
```

Tunes a 300-tree XGBoost model (depth 2/4/6 x `scale_pos_weight` 1 or the
negative/positive ratio 5.46) separately on all 17 inputs and on the 16 without
PageValues, using the frozen training CV folds and no early stopping. Refits the
best setting for each, scores validation and compares with the random forest,
logistic regression and the dummies, then runs the PIP-09 PageValues study.
Validation AP 0.756 vs 0.746 for the forest, but the paired CV gain is only 0.005
(SD 0.010), so the two tree models are tied; without PageValues 0.359 vs 0.350.
Unweighted won on both feature sets, with the best Brier score so far (0.067).
Writes `results/xgboost/` (including OOF training scores for PIP-16, git-ignored)
and `results/pagevalues/xgboost/`; takes about 35 s. Needs `brew install libomp`
on macOS. See [reports/xgboost.md](reports/xgboost.md).

### Tuning per feature set (PIP-14)

```bash
python -m src.tune_models
python -m unittest tests.test_tune_models
```

Tunes logistic regression (16 settings, including a log1p transform of the
skewed inputs), the random forest (24) and XGBoost (24) separately on all 17
inputs and on the 16 without PageValues, using the same grids and the frozen
training CV folds. Class weighting is searched but kept only if it beats
unweighted by more than its fold spread; it never did. Builds a shortlist per
feature set, scores a random baseline over 10 seeds, and refits the six chosen
models for a validation comparison. The forest and XGBoost are tied (CV AP 0.747
vs 0.745 with all 17 inputs; 0.376 vs 0.372 without PageValues); the log
transform lifts logistic regression from 0.643 to 0.678. Writes `results/tuning/`
(OOF training scores for PIP-16 are git-ignored); takes about 1 min. See
[reports/tuning.md](reports/tuning.md).

### PageValues dependence across families (PIP-15)

```bash
python -m src.analyze_pagevalues
python -m unittest tests.test_analyze_pagevalues
```

Builds one matched table from the PIP-14 tuned models (three families, all 17
inputs vs 16 without PageValues), the PIP-09/12/13 PageValues-only references and
the baselines. Adds paired per-fold AP drops, paired comparisons between
families, validation results for PageValues = 0 / > 0, permutation importance for
every model, and an exploratory 14-input set. Removing PageValues drops CV AP by
0.336 (logistic regression), 0.371 (forest) and 0.373 (XGBoost); each keeps
36-37% of its AP above no-skill. Without PageValues the trees beat logistic
regression by only 0.03. This measures dependence, not leakage. Writes
`results/pagevalues_analysis/`; takes about 90 s. See
[reports/pagevalues_analysis.md](reports/pagevalues_analysis.md).

### Probability calibration (PIP-16)

```bash
python -m src.calibrate_models
python -m unittest tests.test_calibrate_models
```

For each family and feature set, compares the PIP-14 best unweighted and best
weighted setting, each uncalibrated, with sigmoid and with isotonic calibration
(36 variants). Calibrators are fitted only on out-of-fold scores from the frozen
training CV folds; the pick is made on nested CV Brier, and validation is scored
for comparison. The unweighted model with no calibrator is picked in all six
cases. Weighting overestimates (mean validation probability 0.27 to 0.32 vs a
0.155 purchase rate); sigmoid repairs it but never beats the unweighted model.
Isotonic lowers AP by 0.011 to 0.022 through ties. Saves all 36 pipelines to
`models/calibration/` for PIP-23 and writes `results/calibration/` (validation
scores are git-ignored); takes about 50 s. See
[reports/calibration.md](reports/calibration.md).

### Error analysis and global influence (PIP-17)

```bash
python -m src.analyze_errors
python -m unittest tests.test_analyze_errors
```

Breaks down validation false positives and false negatives of the four PIP-14
shortlisted models by Month, VisitorType and PageValues = 0 / > 0, at 0.5 and at
the validation max-F1 threshold. Groups with fewer than 50 sessions or 10 of a
class are flagged `unstable` (single-class groups get no AP) instead of ranked.
At 0.5 the recommended 17-input forest misses all 53 PV = 0 purchases; returning
visitors and November hold most errors. Global influence reuses the PIP-15
permutation importance on original inputs, with a joint-shuffle check for
correlated pairs; no local explanations are claimed. Writes
`results/error_analysis/`, including `display_contract.json` for PIP-18; takes
about 40 s. See [reports/error_analysis.md](reports/error_analysis.md).

### Final selection and freeze (PIP-23)

```bash
python -m src.select_final
python -m unittest tests.test_select_final tests.test_holdout
python -m src.holdout check
```

Selects the PIP-14 random forest on all 17 inputs, unweighted with no calibrator
(PIP-16), with threshold 0.330 from the PIP-03 rule (max purchase F1 on
validation; 0.342 on out-of-fold training scores). Validation precision 0.668,
recall 0.759, F1 0.710 (0.749 / 0.584 / 0.656 at 0.5). Freezes it with the
16-input counterpart without PageValues (threshold 0.212), the two dummy
baselines and the random baseline. The five models are saved to the committed
`models/final/`; `python -m src.holdout freeze` wrote
`reports/freeze_manifest.json` from `results/final_selection/freeze_candidate.json`
once they were committed. Writes `results/final_selection/`; takes about 65 s. See
[reports/final_selection.md](reports/final_selection.md).

### Final test evaluation (PIP-19)

```bash
python -m src.evaluate_final --dry-run
python -m unittest tests.test_evaluate_final
```

Scores the five PIP-23 frozen models once on the test partition, unlocked by the
freeze manifest, at their frozen thresholds with nothing refit. Selected random
forest (17 inputs, threshold 0.330): test AP 0.766 [0.718, 0.810], ROC-AUC 0.935,
precision 0.659, recall 0.745, F1 0.700 [0.658, 0.739], matching validation; the
16-input model without PageValues reaches AP 0.400 and the baselines about 0.155.
Intervals come from a bootstrap that resamples duplicate predictor groups
together. `--dry-run` runs the same code on validation without unlocking test.
**Do not run it without `--dry-run` again:** a second test run is refused unless
`--rerun-reason` documents a genuine bug. Writes `results/final_test/`, including
`app_handoff.json` (model file, hash and threshold for PIP-18). See
[reports/final_test.md](reports/final_test.md).

### Demo app (PIP-18)

```bash
python -m streamlit run app.py          # opens http://localhost:8501
python -m unittest tests.test_inference
```

A local Streamlit demo of the frozen PIP-19 model. It needs only the committed
files: `models/final/`, `results/final_test/app_handoff.json`,
`reports/freeze_manifest.json` and `results/error_analysis/display_contract.json`.
It never reads the dataset, refits or re-thresholds.

- **Single session:** a form with one field per model input, prefilled from a
  sample session. It shows the estimated purchase probability, the predicted
  class, the frozen threshold, and the model and feature set in use.
- **Batch CSV:** upload a feature-only CSV and download the predictions.
  Revenue is never required and is ignored if present; extra columns such as
  an ID are kept in the download. Every problem is listed by row and column
  before anything is scored.
- **Global influence:** PIP-17 permutation importance, labeled as global.
  The app gives no per-session explanations.
- **Without PageValues:** answering "No" in the sidebar switches to the
  16-input model (threshold 0.212). The form then has no PageValues field, and
  no placeholder value is filled in.

The app talks only to `src/inference.py`, the stable interface. It
checks the model file's SHA-256 before loading it, refuses a handoff that
disagrees with the freeze manifest, and scores with `predict_proba >= threshold`.
To ship a different frozen model, update `app_handoff.json`. The app code does
not change.

Inputs are validated against the fitted pipeline: whole-number counts,
nonnegative values, rates and SpecialDay in [0, 1], true/false Weekend, and
only the category levels learned in training. January and April never occur
in the data, so they are rejected. Values above the training 99th percentile
are scored with a warning, as the PIP-17 display contract requires.

Sample files in `data/sample/`:

| File | Contents |
| --- | --- |
| `sample_sessions.csv` | 8 validation sessions (source rows 1950, 2806, 7181, 8078, 8575, 9548, 9627, 11945), copied from the raw CSV without Revenue, with a `session_id` column. Includes a missed purchase (`val-9627`) and a false alarm (`val-11945`) |
| `sample_sessions_expected.csv` | The offline PIP-19 scores for those rows, from `src.evaluate_final.load_frozen_model`, plus the actual Revenue |
| `invalid_sessions.csv` | One deliberate error per row, to show the validation messages |

`tests/test_inference.py` checks the app against the offline pipeline on all
1,849 validation sessions. For both frozen models, the scores equal those from
`load_frozen_model` exactly. The predicted classes reproduce PIP-23's frozen
validation confusion matrices, a CSV round trip gives identical scores, and
the sample CSV matches its expected file. The check uses validation, not test.
The holdout isolation rules keep app code away from test rows, and PIP-19 has
already compared the same files on test. The tests also cover the hash and
manifest refusals, every validation message, the PageValues rule, and the
running app through Streamlit's `AppTest`.

`.streamlit/config.toml` binds the server to localhost and turns off
Streamlit's usage statistics. Public hosting and local explanations are out
of scope.

### Model and application status

| Task                  | Current status                                                                |
| --------------------- | ----------------------------------------------------------------------------- |
| Load source CSV       | Available: `python src/load_data.py`                                          |
| Freeze/check split    | Available: `python src/split_data.py` / `python src/split_data.py --check`    |
| Load test data        | Frozen by PIP-23 (`reports/freeze_manifest.json`); PIP-19 only (`src/holdout.py`); verify with `python -m src.holdout check` |
| Explore training data | Available: `python -m src.explore_training_data`                            |
| Preprocess/save/reload | Available: `python -m src.check_preprocessing`; reusable factories in `src/preprocessing.py` |
| Train models          | Logistic regression: `python -m src.train_logistic`; random forest: `python -m src.train_random_forest`; XGBoost: `python -m src.train_xgboost` |
| Tune models           | All three families, both feature sets: `python -m src.tune_models`            |
| Calibration           | Weighting x sigmoid/isotonic, all families: `python -m src.calibrate_models` |
| PageValues dependence | Logistic regression: `python -m src.pagevalues_study`; random forest / XGBoost: part of `python -m src.train_random_forest` / `python -m src.train_xgboost`; all tuned families compared: `python -m src.analyze_pagevalues` |
| Error analysis        | Validation subgroups, error examples, global influence, PIP-18 display contract: `python -m src.analyze_errors` |
| Final selection       | Model, feature set, threshold and frozen comparators: `python -m src.select_final`; freeze manifest: `python -m src.holdout freeze` |
| Final test            | Done once (PIP-19); results in `results/final_test/`; validation dry run: `python -m src.evaluate_final --dry-run` |
| Evaluate models       | Common evaluation + dummy baselines: `python -m src.baselines`               |
| Launch prediction app | Available (PIP-18): `python -m streamlit run app.py`                          |

Add training/evaluation commands, their inputs and output paths when those
entry points are implemented.

## Manual reproduction handoff

Python dependency installation completed. The PIP-01 installation record did
not include automated tests, library-import checks or project executions;
PIP-02 subsequently ran the pandas-only dataset audit linked above. A second teammate should use a
fresh checkout and environment, follow the installation and CSV instructions
(including the OpenMP prerequisite when applicable), then manually run:

```bash
python --version
python -m pip check
python -c "import pandas, sklearn, xgboost, matplotlib, streamlit; print('All five project libraries imported.')"
python -m pip freeze > reports/environment-freeze.txt
```

Record the teammate, date, operating system, Python version, installed versions,
CSV shape, checksum and actual outcome in
[reports/reproduction.md](reports/reproduction.md). Keep any failure and fix in
the record. The tested-environment and successful peer-reproduction acceptance
criteria for PIP-01 remain pending until those manual results are recorded.
