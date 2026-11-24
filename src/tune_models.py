"""PIP-14: tune logistic regression, random forest and XGBoost for each feature set.

Run from the repository root:  python -m src.tune_models

For each feature set (all_17 and without_pagevalues_16) and each model family:

1. Score every setting of a small fixed grid on the five frozen training CV
   folds (primary metric AP). Both feature sets get the same grid and are tuned
   separately. Class weighting is one searched option, not a default. Logistic
   regression also tries a log1p transform of the skewed inputs.
2. Pick one setting per family: the best unweighted setting (highest mean CV
   AP), unless the best weighted one beats it by more than the SD of the
   paired per-fold gain. Keep OOF scores for both, for PIP-16.
3. Shortlist per feature set: every family whose paired per-fold AP gap to the
   best family is within one SD of that gap. The simplest one is recommended.
4. Refit each family's best setting on all training rows, save and reload it,
   and score validation for comparison only. Validation never picks a setting.

Also scores a random baseline that predicts purchase at the training rate, over
ten seeds, on the CV folds and on validation. The test partition is never scored.
"""

import itertools
import json
import platform
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/tune_models.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from src import train_logistic, train_random_forest, train_xgboost
from src.evaluation import (
    REFERENCE_THRESHOLD,
    config_id,
    evaluate_scores,
    file_sha256,
    predict_from_scores,
    write_outputs,
)
from src.feature_sets import DURATIONS, PAGE_COUNTS
from src.pagevalues_study import _fit, _scores
from src.preprocessing import make_model_pipeline, make_preprocessor, split_features_target
from src.split_data import (
    DEFAULT_SPLIT_DIR,
    ROOT,
    SEED,
    iter_training_cv,
    load_development_splits,
    split_id,
)
from src.train_random_forest import _with_keys
from src.train_xgboost import NEG_POS_RATIO

FEATURE_SETS_USED = ("all_17", "without_pagevalues_16")
# Simplest first: the shortlist recommends the first family within the spread.
FAMILIES = ("logistic_regression", "random_forest", "xgboost")
OUTPUT_DIR = ROOT / "results/tuning"
MODEL_DIR = ROOT / "models/tuning"
RANDOM_BASELINE_SEEDS = tuple(range(SEED, SEED + 10))
# Long-tailed, non-negative inputs with many exact zeros; log1p keeps 0 at 0.
SKEWED = PAGE_COUNTS + DURATIONS + ["PageValues"]
# Each fit runs on one thread, so running fits in parallel keeps reruns identical.
N_JOBS = -1
# Weighting first so every unweighted setting comes first and wins exact AP ties.
# Each grid holds the earlier PIP-07/12/13 settings, so those results can be checked.
GRIDS = {
    "logistic_regression": {
        "class_weight": [None, "balanced"],
        "log_skewed": [False, True],
        "C": [0.01, 0.1, 1.0, 10.0],
    },
    "random_forest": {
        "class_weight": [None, "balanced"],
        "max_depth": [None, 10],
        "max_features": ["sqrt", 0.5],
        "min_samples_leaf": [1, 5, 20],
    },
    "xgboost": {
        "scale_pos_weight": [1.0, NEG_POS_RATIO],
        "max_depth": [2, 4, 6],
        "learning_rate": [0.05, 0.1],
        "reg_lambda": [1.0, 10.0],
    },
}


def log_skewed(X: pd.DataFrame) -> pd.DataFrame:
    """log1p of the skewed inputs that are present; zeros stay zero."""
    return X.assign(**{col: np.log1p(X[col]) for col in SKEWED if col in X.columns})


def settings(family: str) -> list[dict]:
    grid = GRIDS[family]
    return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]


def is_weighted(setting: dict) -> bool:
    return setting.get("class_weight") is not None or setting.get("scale_pos_weight", 1) != 1


def label(setting: dict) -> str:
    def fmt(value):
        if value is None:
            return "none"
        return f"{value:.3g}" if isinstance(value, float) else str(value)
    return ", ".join(f"{key}={fmt(value)}" for key, value in setting.items())


def make_pipeline(family: str, setting: dict, feature_set: str) -> Pipeline:
    """Unfitted pipeline for one family, setting and feature set."""
    if family == "logistic_regression":
        params = {k: v for k, v in setting.items() if k != "log_skewed"}
        model = LogisticRegression(**train_logistic.FIXED_PARAMS, **params)
        preprocess = make_preprocessor(feature_set, scale_numeric=True)
        if setting["log_skewed"]:
            # The transform sits after validation and before scaling, so the
            # scaler learns the logged values from the fit rows only.
            schema, columns = preprocess.steps
            preprocess = Pipeline([
                schema,
                ("log", FunctionTransformer(log_skewed, feature_names_out="one-to-one")),
                columns,
            ])
        return Pipeline([("preprocess", preprocess), ("model", model)])
    if family == "random_forest":
        model = RandomForestClassifier(**{**train_random_forest.FIXED_PARAMS, **setting})
    else:
        model = XGBClassifier(**{**train_xgboost.FIXED_PARAMS, **setting})
    return make_model_pipeline(model, feature_set, scale_numeric=False)


def _cv_one_setting(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, folds: list) -> list:
    """Fit a fresh copy on each fold; return held-out scores, convergence and time."""
    out = []
    for fit, held in folds:
        fold_pipeline = clone(pipeline)
        start = time.perf_counter()
        converged = _fit(fold_pipeline, X.iloc[fit], y.iloc[fit])
        seconds = time.perf_counter() - start
        out.append((_scores(fold_pipeline, X.iloc[held]), converged, seconds))
    return out


def tune_family(family: str, feature_set: str, X: pd.DataFrame, y: pd.Series,
                folds: list) -> dict:
    """Score every grid setting on the training CV folds and keep OOF scores."""
    grid = settings(family)
    # Pipelines are built here, not in the workers, so the grid and parameters
    # the workers use are exactly the ones in this process.
    results = Parallel(n_jobs=N_JOBS)(
        delayed(_cv_one_setting)(make_pipeline(family, s, feature_set), X, y, folds)
        for s in grid
    )
    rows, timings, oof = [], [], {}
    for setting, per_fold in zip(grid, results):
        name = label(setting)
        oof[name] = np.full(len(X), np.nan)
        for fold, ((_, held), (scores, converged, seconds)) in enumerate(zip(folds, per_fold)):
            oof[name][held] = scores
            y_held = y.iloc[held].to_numpy().astype(bool)
            rows.append({
                "feature_set": feature_set, "model": family, "setting": name,
                "weighted": is_weighted(setting), "fold": fold,
                "average_precision": average_precision_score(y_held, scores),
                "roc_auc": roc_auc_score(y_held, scores),
                "brier": brier_score_loss(y_held, scores, pos_label=True),
                "converged": converged,
            })
            timings.append({"feature_set": feature_set, "model": family, "setting": name,
                            "fold": fold, "fit_seconds": round(seconds, 4)})
    per_fold = pd.DataFrame(rows)
    summary = (
        per_fold.groupby(["feature_set", "model", "setting", "weighted"], sort=False)
        .agg(mean_average_precision=("average_precision", "mean"),
             std_average_precision=("average_precision", "std"),
             mean_roc_auc=("roc_auc", "mean"),
             mean_brier=("brier", "mean"),
             all_converged=("converged", "all"))
        .reset_index()
    )
    # Best unweighted and best weighted setting (idxmax keeps the first of exact ties).
    ap = summary["mean_average_precision"]
    plain = int(ap.where(~summary["weighted"]).idxmax())
    weighted = int(ap.where(summary["weighted"]).idxmax())
    # Weighting is kept only if it beats unweighted by more than the fold spread,
    # since it reliably worsens Brier for a small or no AP gain.
    gain = (per_fold.loc[per_fold["setting"].eq(summary.loc[weighted, "setting"]),
                         "average_precision"].to_numpy()
            - per_fold.loc[per_fold["setting"].eq(summary.loc[plain, "setting"]),
                           "average_precision"].to_numpy())
    best = weighted if gain.mean() > gain.std(ddof=1) else plain
    summary["selected"] = summary.index == best
    return {"summary": summary, "per_fold": per_fold, "oof": oof,
            "selected": grid[best], "timings": timings}


def weighting_effect(summary: pd.DataFrame, per_fold: pd.DataFrame) -> pd.DataFrame:
    """Best unweighted vs best weighted setting per family: AP, Brier, paired AP gap."""
    rows = []
    for (fs, family), part in summary.groupby(["feature_set", "model"], sort=False):
        best = part.loc[part.groupby("weighted")["mean_average_precision"].idxmax()]
        plain, weighted = best.set_index("weighted").loc[False], best.set_index(
            "weighted").loc[True]
        folds = per_fold.loc[per_fold["feature_set"].eq(fs) & per_fold["model"].eq(family)]
        ap = {w: folds.loc[folds["setting"].eq(s), "average_precision"].to_numpy()
              for w, s in ((False, plain["setting"]), (True, weighted["setting"]))}
        gap = ap[True] - ap[False]
        rows.append({
            "feature_set": fs, "model": family,
            "unweighted_setting": plain["setting"], "weighted_setting": weighted["setting"],
            "unweighted_ap": plain["mean_average_precision"],
            "weighted_ap": weighted["mean_average_precision"],
            "ap_gain_mean": gap.mean(), "ap_gain_std": gap.std(ddof=1),
            "unweighted_brier": plain["mean_brier"], "weighted_brier": weighted["mean_brier"],
            "brier_change": weighted["mean_brier"] - plain["mean_brier"],
        })
    return pd.DataFrame(rows)


def shortlist(summary: pd.DataFrame, per_fold: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """Each family's best setting, its paired AP gap to the best family, and the pick."""
    chosen = summary.loc[summary["feature_set"].eq(feature_set) & summary["selected"]]
    chosen = chosen.set_index("model").loc[list(FAMILIES)].reset_index()
    fold_ap = {
        row["model"]: per_fold.loc[per_fold["feature_set"].eq(feature_set)
                                   & per_fold["model"].eq(row["model"])
                                   & per_fold["setting"].eq(row["setting"]),
                                   "average_precision"].to_numpy()
        for _, row in chosen.iterrows()
    }
    top = chosen.loc[chosen["mean_average_precision"].idxmax(), "model"]
    gaps = {family: ap - fold_ap[top] for family, ap in fold_ap.items()}
    chosen["best_family"] = top
    chosen["gap_to_best_mean"] = [gaps[f].mean() for f in chosen["model"]]
    chosen["gap_to_best_std"] = [gaps[f].std(ddof=1) for f in chosen["model"]]
    # Within the fold spread: the mean paired gap is no larger than its own SD.
    chosen["shortlisted"] = (chosen["model"].eq(top)
                             | (-chosen["gap_to_best_mean"] <= chosen["gap_to_best_std"]))
    chosen["recommended"] = chosen.index == chosen["shortlisted"].to_numpy().argmax()
    return chosen.drop(columns=["selected"])


def random_baseline(y_fit: np.ndarray, y_eval: np.ndarray, seed: int) -> np.ndarray:
    """Predict purchase (score 1) at random, at the purchase rate of the fit rows."""
    return (np.random.default_rng(seed).random(len(y_eval)) < y_fit.mean()).astype(float)


def random_baseline_table(y_train: np.ndarray, y_val: np.ndarray, folds: list) -> pd.DataFrame:
    rows = []
    for seed in RANDOM_BASELINE_SEEDS:
        for fold, (fit, held) in enumerate(folds):
            scores = random_baseline(y_train[fit], y_train[held], seed)
            rows.append({"partition": "cv", "fold": fold, "seed": seed,
                         "purchase_rate": y_train[fit].mean(),
                         **evaluate_scores(y_train[held], scores)})
        scores = random_baseline(y_train, y_val, seed)
        rows.append({"partition": "validation", "fold": -1, "seed": seed,
                     "purchase_rate": y_train.mean(), **evaluate_scores(y_val, scores)})
    return pd.DataFrame(rows)


def summarize_random_baseline(table: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD over seeds (CV results are first averaged over the five folds)."""
    metrics = ["average_precision", "roc_auc", "brier", "precision", "recall", "f1"]
    per_seed = table.groupby(["partition", "seed"])[metrics].mean()
    return per_seed.groupby("partition").agg(["mean", "std"]).pipe(
        lambda f: f.set_axis([f"{m}_{s}" for m, s in f.columns], axis=1)).reset_index()


def train_and_evaluate(output_dir: str | Path = OUTPUT_DIR,
                       model_dir: str | Path = MODEL_DIR) -> dict:
    total_start = time.perf_counter()
    output_dir, model_dir = Path(output_dir), Path(model_dir)
    data, assignments, metadata = load_development_splits()
    the_split = split_id(DEFAULT_SPLIT_DIR)

    train = assignments.loc[assignments["partition"].eq("train")].sort_values("row_index")
    train_rows = train["row_index"].to_numpy()
    val_rows = np.sort(assignments.loc[assignments["partition"].eq("validation"),
                                       "row_index"].to_numpy())
    # Every pipeline receives all 17 inputs and drops what its feature set excludes.
    X_train, y_train = split_features_target(data.loc[train_rows], "all_17")
    X_val, y_val_int = split_features_target(data.loc[val_rows], "all_17")
    y_val = y_val_int.to_numpy().astype(bool)
    folds = list(iter_training_cv(assignments))

    summaries, per_folds, oof_frames, timings = [], [], [], []
    selected, cv_seconds, final_fit_seconds, reloaded, ignores_pv = {}, {}, {}, {}, {}
    final_converged = {}
    metrics_rows, prediction_frames = [], []
    for fs in FEATURE_SETS_USED:
        for family in FAMILIES:
            key = f"{family}_{fs}"
            # 1. Grid on training CV folds only.
            start = time.perf_counter()
            cv = tune_family(family, fs, X_train, y_train, folds)
            cv_seconds[key] = round(time.perf_counter() - start, 3)
            summaries.append(cv["summary"])
            per_folds.append(cv["per_fold"])
            timings += cv["timings"]
            selected[key] = cv["selected"]

            # 2. OOF scores of the best unweighted and best weighted setting.
            summary = cv["summary"]
            for _, row in summary.loc[summary.groupby("weighted", sort=False)[
                    "mean_average_precision"].idxmax()].iterrows():
                oof_frames.append(pd.DataFrame({
                    "feature_set": fs, "model": family, "setting": row["setting"],
                    "weighted": row["weighted"], "selected": row["selected"],
                    "row_index": train_rows, "cv_fold": train["cv_fold"].to_numpy(),
                    "y_true": y_train.to_numpy().astype(bool),
                    "oof_score": cv["oof"][row["setting"]],
                }))

            # 4. Refit on all training rows, save, reload, score validation at 0.5.
            pipeline = make_pipeline(family, cv["selected"], fs)
            start = time.perf_counter()
            final_converged[key] = _fit(pipeline, X_train, y_train)
            final_fit_seconds[key] = round(time.perf_counter() - start, 3)
            model_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipeline, model_dir / f"{key}.joblib")
            scores = _scores(pipeline, X_val)
            reloaded[key] = bool(np.array_equal(
                _scores(joblib.load(model_dir / f"{key}.joblib"), X_val), scores))
            if fs == "without_pagevalues_16":
                ignores_pv[key] = bool(np.array_equal(
                    _scores(pipeline, X_val.assign(PageValues=0.0)), scores))
            metrics_rows.append({
                "model": key, "family": family, "feature_set": fs,
                "partition": "validation", "threshold_rule": "reference_0.5",
                "threshold": REFERENCE_THRESHOLD, "setting": label(cv["selected"]),
                **evaluate_scores(y_val, scores, REFERENCE_THRESHOLD),
            })
            prediction_frames.append(pd.DataFrame({
                "row_index": val_rows, "partition": "validation", "model": key,
                "threshold_rule": "reference_0.5", "threshold": REFERENCE_THRESHOLD,
                "y_true": y_val, "purchase_score": scores,
                "predicted_purchase": predict_from_scores(scores, REFERENCE_THRESHOLD),
            }))

    cv_summary = pd.concat(summaries, ignore_index=True)
    cv_folds = pd.concat(per_folds, ignore_index=True)
    oof = pd.concat(oof_frames, ignore_index=True)
    # 3. Shortlist per feature set, with validation results alongside for reference.
    validation_cols = ["average_precision", "roc_auc", "brier", "precision", "recall", "f1"]
    validation = pd.DataFrame(metrics_rows)[["feature_set", "family", *validation_cols]]
    validation.columns = ["feature_set", "model",
                          *(f"validation_{c}" for c in validation_cols)]
    short = pd.concat([shortlist(cv_summary, cv_folds, fs) for fs in FEATURE_SETS_USED],
                      ignore_index=True).merge(validation, on=["feature_set", "model"])
    random_table = random_baseline_table(y_train.to_numpy().astype(bool), y_val, folds)
    random_summary = summarize_random_baseline(random_table)

    checks = {
        "fit_rows_are_training_only": len(X_train)
        == metadata["evidence"]["partitions"]["train"]["rows"],
        # The development loader holds no test rows, so scored rows come from it.
        "scored_rows_are_validation_only": bool(
            set(assignments["partition"]) == {"train", "validation"}
            and np.array_equal(X_val.index.to_numpy(), val_rows)
        ),
        "same_grid_for_both_feature_sets": bool(
            cv_summary.groupby("feature_set")["setting"].apply(tuple).nunique() == 1),
        "oof_covers_every_training_row": bool(not oof["oof_score"].isna().any()),
        "reloaded_predictions_identical": all(reloaded.values()),
        "no_pv_models_ignore_pagevalues": all(ignores_pv.values()),
        "logistic_fits_converged": bool(
            cv_summary.loc[cv_summary["model"].eq("logistic_regression"),
                           "all_converged"].all()
            and all(v for k, v in final_converged.items() if k.startswith("logistic"))),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"PIP-14 checks failed: {', '.join(failed)}")

    config = {
        "task": "PIP-14 tuning per feature set",
        "feature_sets": list(FEATURE_SETS_USED),
        "fit_partition": "train",
        "evaluation_partition": "validation",
        "families": list(FAMILIES),
        "grids": GRIDS,
        "grid_sizes": {family: len(settings(family)) for family in FAMILIES},
        "fixed_params": {
            "logistic_regression": train_logistic.FIXED_PARAMS,
            "random_forest": train_random_forest.FIXED_PARAMS,
            "xgboost": train_xgboost.FIXED_PARAMS,
        },
        "log_skewed_columns": SKEWED,
        "log_transform": "log1p inside the pipeline, before StandardScaler; "
        "logistic regression only",
        "selection_rule": "per family and feature set, the highest mean AP over the "
        "five frozen training CV folds among unweighted settings, unless the best "
        "weighted setting's mean paired per-fold AP gain exceeds its SD; exact ties "
        "keep grid order",
        "shortlist_rule": "families whose mean paired per-fold AP gap to the best "
        "family is no larger than the SD of that gap; recommend the first in "
        "simplicity order",
        "simplicity_order": list(FAMILIES),
        "selected": {key: label(s) for key, s in selected.items()},
        "random_baseline": {"rule": "purchase with probability equal to the fit "
                            "rows' purchase rate", "seeds": list(RANDOM_BASELINE_SEEDS)},
        "preprocessing": "src.preprocessing (scaled for logistic regression only)",
        "seed": SEED,
        "split_id": the_split,
        "source_sha256": metadata["source"]["sha256"],
        "code_sha256": {name: file_sha256(ROOT / "src" / name) for name in (
            "tune_models.py", "train_logistic.py", "train_random_forest.py",
            "train_xgboost.py", "pagevalues_study.py", "evaluation.py",
            "preprocessing.py", "feature_sets.py", "split_data.py")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "joblib": joblib.__version__,
                     "matplotlib": matplotlib.__version__},
    }
    run = {"run_id": config_id("tune", config), **config}
    notes = {
        "saved_pipelines": {key: f"models/tuning/{key}.joblib" for key in selected},
        "random_baseline_summary": random_summary.to_dict(orient="records"),
    }
    paths = write_outputs(output_dir, run, metrics_rows,
                          pd.concat(prediction_frames, ignore_index=True), checks, notes)

    keys = {"run_id": run["run_id"], "split_id": the_split, "seed": SEED}
    tables = {
        "cv_summary": cv_summary,
        "cv_folds": cv_folds,
        "weighting_effect": weighting_effect(cv_summary, cv_folds),
        "shortlist": short,
        "random_baseline": random_table,
        "random_baseline_summary": random_summary,
        "oof_predictions": oof,
    }
    for name, frame in tables.items():
        paths[name] = output_dir / f"{name}.csv"
        _with_keys(frame.rename(columns={"seed": "baseline_seed"}), keys).to_csv(
            paths[name], index=False, lineterminator="\n")

    # Runtimes vary between runs, so they live apart from the deterministic files.
    run_log = {
        "run_id": run["run_id"],
        "n_jobs": N_JOBS,
        "cv_seconds": cv_seconds,
        "final_fit_seconds": final_fit_seconds,
        "total_seconds": round(time.perf_counter() - total_start, 3),
        "cv_fit_seconds": timings,
        "machine": {"platform": platform.platform(), "processor": platform.machine()},
    }
    paths["run_log"] = output_dir / "run_log.json"
    paths["run_log"].write_text(json.dumps(run_log, indent=2) + "\n", encoding="utf-8")
    return {"run": run, "checks": checks, "run_log": run_log, "paths": paths,
            "selected": selected, "metrics": metrics_rows, **tables}


def main() -> None:
    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    result = train_and_evaluate()
    print(f"Run {result['run']['run_id']} on {result['run']['split_id']}, seed {SEED}")
    print("Shortlist per feature set (training CV; validation shown for reference):")
    print(result["shortlist"].drop(columns=["all_converged"]).to_string(
        index=False, float_format=fmt))
    print("\nClass weighting, best unweighted vs best weighted (training CV):")
    print(result["weighting_effect"].to_string(index=False, float_format=fmt))
    print("\nRandom baseline over seeds:")
    print(result["random_baseline_summary"].to_string(index=False, float_format=fmt))
    print(f"\nChecks: {json.dumps(result['checks'])}")
    print(f"Runtime: {result['run_log']['total_seconds']} s")


if __name__ == "__main__":
    main()
