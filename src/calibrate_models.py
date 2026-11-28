"""PIP-16: compare class weighting and probability calibration for each model family.

Run from the repository root:  python -m src.calibrate_models

For each family (logistic regression, random forest, XGBoost) and feature set
(all_17, without_pagevalues_16), take the PIP-14 best unweighted and best
weighted setting and compare six variants: each weighting uncalibrated, with
sigmoid (Platt) calibration and with isotonic calibration.

A calibrator is fitted only on out-of-fold (OOF) scores from the frozen training
CV folds: sklearn's CalibratedClassifierCV with those folds and ensemble=False
scores each fold with a model fitted on the other folds, fits the calibrator on
those scores, then refits the model on all of its rows.

1. Nested CV: for each outer fold, fit every variant on the other four folds
   (calibrators use those four folds as inner folds) and score the outer fold.
   The pick per family and feature set is made here: the lowest mean Brier,
   then the first variant in simplicity order whose paired Brier excess is
   within its fold SD.
2. Validation: fit every variant on all training rows (calibrators use all five
   folds), save and reload it, and score validation for comparison only.

The test partition is never scored.
"""

import json
import platform
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/calibrate_models.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src.evaluation import (
    REFERENCE_THRESHOLD,
    config_id,
    evaluate_scores,
    file_sha256,
    predict_from_scores,
    write_outputs,
)
from src.pagevalues_study import INK, MUTED, _fit, _scores
from src.preprocessing import split_features_target
from src.split_data import (
    DEFAULT_SPLIT_DIR,
    ROOT,
    SEED,
    iter_training_cv,
    load_development_splits,
    split_id,
)
from src.train_logistic import reliability_table
from src.train_random_forest import _with_keys
from src.tune_models import FAMILIES, label, make_pipeline, settings

FEATURE_SETS_USED = ("all_17", "without_pagevalues_16")
WEIGHTINGS = ("unweighted", "weighted")
METHODS = ("none", "sigmoid", "isotonic")
# Simplest first: unweighted before weighted, no calibrator before sigmoid before
# isotonic. The pick is the first variant within the fold spread of the best.
VARIANTS = [(w, m) for w in WEIGHTINGS for m in METHODS]
TUNING_DIR = ROOT / "results/tuning"
OUTPUT_DIR = ROOT / "results/calibration"
MODEL_DIR = ROOT / "models/calibration"
FAMILY_NAMES = {"logistic_regression": "Logistic regression",
                "random_forest": "Random forest", "xgboost": "XGBoost"}
FEATURE_SET_NAMES = {"all_17": "All 17 inputs",
                     "without_pagevalues_16": "Without PageValues (16)"}
# Slots 1-3 of the palette used since PIP-09.
COLORS = {"none": "#8a8a85", "sigmoid": "#2a78d6", "isotonic": "#eb6834"}
SCORE_METRICS = ["brier", "log_loss", "ece", "average_precision", "roc_auc",
                 "mean_predicted"]
# Each fit runs on one thread, so running fits in parallel keeps reruns identical.
N_JOBS = -1


def calibrated(pipeline, method: str, folds: list):
    """The pipeline itself, or wrapped so its calibrator learns from OOF scores on folds."""
    if method == "none":
        return clone(pipeline)
    return CalibratedClassifierCV(clone(pipeline), method=method, cv=folds, ensemble=False)


def folds_from_labels(labels: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """(fit, held) positions for each fold label, in label order."""
    return [(np.flatnonzero(labels != k), np.flatnonzero(labels == k))
            for k in np.unique(labels)]


def expected_calibration_error(y: np.ndarray, scores: np.ndarray) -> float:
    """Count-weighted mean gap between predicted and observed rate over 10 equal bins."""
    bins = reliability_table(y, scores).dropna(subset=["mean_predicted"])
    gap = (bins["mean_predicted"] - bins["observed_rate"]).abs()
    return float((bins["count"] * gap).sum() / len(y))


def score_metrics(y: np.ndarray, scores: np.ndarray) -> dict:
    """Probability metrics (Brier, log loss, ECE) and ranking metrics (AP, ROC-AUC)."""
    return {
        "brier": brier_score_loss(y, scores, pos_label=True),
        # sklearn clips scores of exactly 0 or 1 at machine epsilon before the log.
        "log_loss": log_loss(y, scores, labels=[False, True]),
        "ece": expected_calibration_error(y, scores),
        "average_precision": average_precision_score(y, scores),
        "roc_auc": roc_auc_score(y, scores),
        "mean_predicted": float(scores.mean()),
        "distinct_scores": int(len(np.unique(scores))),
        # A score of exactly 0 or 1 claims certainty; a wrong one costs ~36 in log loss.
        "scores_0_or_1": int(((scores == 0) | (scores == 1)).sum()),
        "wrong_at_0_or_1": int(((scores == 0) & y).sum() + ((scores == 1) & ~y).sum()),
    }


def tuned_settings(the_split: str) -> dict:
    """PIP-14's best unweighted and best weighted setting per family and feature set."""
    effect = pd.read_csv(TUNING_DIR / "weighting_effect.csv")
    if set(effect["split_id"]) != {the_split}:
        raise ValueError(f"weighting_effect.csv was not made on {the_split}.")
    out = {}
    for _, row in effect.iterrows():
        by_label = {label(s): s for s in settings(row["model"])}
        for weighting in WEIGHTINGS:
            out[row["feature_set"], row["model"], weighting] = by_label[
                row[f"{weighting}_setting"]]
    return out


def _fit_and_score(estimator, X_fit, y_fit, X_eval) -> tuple:
    start = time.perf_counter()
    converged = _fit(estimator, X_fit, y_fit)
    return estimator, _scores(estimator, X_eval), converged, time.perf_counter() - start


def select_variant(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD per variant, paired Brier excess over the best, and the pick."""
    summary = (per_fold.groupby(["feature_set", "model", "weighting", "calibration",
                                 "setting"], sort=False)[SCORE_METRICS]
               .agg(["mean", "std"]))
    summary.columns = [f"{s}_{m}" for m, s in summary.columns]
    summary = summary.reset_index()
    rows = []
    for _, part in summary.groupby(["feature_set", "model"], sort=False):
        folds = per_fold.loc[per_fold["feature_set"].eq(part["feature_set"].iloc[0])
                             & per_fold["model"].eq(part["model"].iloc[0])]
        brier = {(w, m): folds.loc[folds["weighting"].eq(w) & folds["calibration"].eq(m)]
                 .sort_values("fold")["brier"].to_numpy() for w, m in VARIANTS}
        best = part.loc[part["mean_brier"].idxmin()]
        excess = {v: b - brier[best["weighting"], best["calibration"]]
                  for v, b in brier.items()}
        part = part.copy()
        keys = list(zip(part["weighting"], part["calibration"]))
        part["brier_excess_mean"] = [excess[k].mean() for k in keys]
        part["brier_excess_std"] = [excess[k].std(ddof=1) for k in keys]
        # Within the fold spread: the mean paired excess is no larger than its SD.
        close = part["brier_excess_mean"] <= part["brier_excess_std"]
        part["lowest_brier"] = [k == (best["weighting"], best["calibration"]) for k in keys]
        part["selected"] = part.index == close.idxmax()
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def weighting_after_calibration(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Weighted minus unweighted, paired per fold, for each calibration method."""
    rows = []
    for (fs, family, method), part in per_fold.groupby(
            ["feature_set", "model", "calibration"], sort=False):
        by = {w: part.loc[part["weighting"].eq(w)].sort_values("fold") for w in WEIGHTINGS}
        row = {"feature_set": fs, "model": family, "calibration": method}
        for metric in ("average_precision", "brier", "log_loss", "ece"):
            diff = by["weighted"][metric].to_numpy() - by["unweighted"][metric].to_numpy()
            row[f"{metric}_change_mean"] = diff.mean()
            row[f"{metric}_change_std"] = diff.std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def calibrator_info(estimator, method: str) -> dict:
    """What the saved calibrator learned, for the PIP-23 fit metadata."""
    if method == "none":
        return {}
    inner = estimator.calibrated_classifiers_[0]
    calibrator = inner.calibrators[0]
    info = {"input": "decision_function" if hasattr(inner.estimator, "decision_function")
            else "predict_proba"}
    if method == "sigmoid":
        # p = 1 / (1 + exp(a * input + b))
        return {**info, "a": float(calibrator.a_), "b": float(calibrator.b_)}
    return {**info, "steps": int(len(calibrator.X_thresholds_)),
            "min_output": float(calibrator.y_thresholds_.min()),
            "max_output": float(calibrator.y_thresholds_.max())}


def _figure(path: Path, feature_set: str, reliability: pd.DataFrame,
            metrics: pd.DataFrame) -> None:
    """Validation reliability per family and weighting, with bin counts below."""
    style = {"figure.facecolor": "white", "savefig.facecolor": "white",
             "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
             "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
             "axes.spines.right": False}
    centers = (np.arange(10) + 0.5) / 10
    with plt.rc_context(style):
        fig, axes = plt.subplots(4, 3, figsize=(12, 11), sharex=True,
                                 height_ratios=[3, 1, 3, 1])
        for col, family in enumerate(FAMILIES):
            for w_row, weighting in enumerate(WEIGHTINGS):
                top, bottom = axes[2 * w_row, col], axes[2 * w_row + 1, col]
                top.plot([0, 1], [0, 1], color=MUTED, linestyle=":", linewidth=1)
                for i, method in enumerate(METHODS):
                    key = f"{family}_{feature_set}_{weighting}_{method}"
                    bins = reliability.loc[reliability["model"].eq(key)]
                    filled = bins.dropna(subset=["mean_predicted"])
                    brier = metrics.loc[metrics["model"].eq(key), "brier"].iloc[0]
                    top.plot(filled["mean_predicted"], filled["observed_rate"],
                             color=COLORS[method], marker="o", markersize=4, linewidth=2,
                             label=f"{method} (Brier {brier:.3f})")
                    bottom.bar(centers + (i - 1) * 0.03, bins["count"], width=0.03,
                               color=COLORS[method])
                top.set(xlim=(0, 1), ylim=(0, 1),
                        title=f"{FAMILY_NAMES[family]}, {weighting}")
                top.legend(loc="upper left", fontsize=8, frameon=False,
                           title="Calibration", title_fontsize=8)
                bottom.set_yscale("log")
                if col == 0:
                    top.set_ylabel("Observed purchase rate")
                    bottom.set_ylabel("Sessions")
        for ax in axes[-1]:
            ax.set_xlabel("Predicted purchase probability")
        fig.suptitle(f"Validation reliability, {FEATURE_SET_NAMES[feature_set]} "
                     "(10 equal-width bins; bars are bin counts, log scale)")
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
        plt.close(fig)


def train_and_evaluate(output_dir: str | Path = OUTPUT_DIR,
                       model_dir: str | Path = MODEL_DIR) -> dict:
    total_start = time.perf_counter()
    output_dir, model_dir = Path(output_dir), Path(model_dir)
    data, assignments, metadata = load_development_splits()
    the_split = split_id(DEFAULT_SPLIT_DIR)
    chosen = tuned_settings(the_split)

    train = assignments.loc[assignments["partition"].eq("train")].sort_values("row_index")
    train_rows = train["row_index"].to_numpy()
    val_rows = np.sort(assignments.loc[assignments["partition"].eq("validation"),
                                       "row_index"].to_numpy())
    # Every pipeline receives all 17 inputs and drops what its feature set excludes.
    X_train, y_train_int = split_features_target(data.loc[train_rows], "all_17")
    X_val, y_val_int = split_features_target(data.loc[val_rows], "all_17")
    y_train = y_train_int.to_numpy().astype(bool)
    y_val = y_val_int.to_numpy().astype(bool)
    folds = list(iter_training_cv(assignments))
    labels = train["cv_fold"].to_numpy()

    # One job per variant and outer fold, plus one fit on all training rows (fold -1).
    jobs = []
    for fs in FEATURE_SETS_USED:
        for family in FAMILIES:
            for weighting, method in VARIANTS:
                pipeline = make_pipeline(family, chosen[fs, family, weighting], fs)
                for k, (fit, held) in enumerate(folds):
                    inner = folds_from_labels(labels[fit])
                    jobs.append(((fs, family, weighting, method, k),
                                 calibrated(pipeline, method, inner),
                                 X_train.iloc[fit], y_train_int.iloc[fit], X_train.iloc[held]))
                jobs.append(((fs, family, weighting, method, -1),
                             calibrated(pipeline, method, folds), X_train, y_train_int, X_val))
    outputs = Parallel(n_jobs=N_JOBS)(delayed(_fit_and_score)(*job[1:]) for job in jobs)

    fold_rows, timings, finals = [], [], {}
    for (key, *_), (estimator, scores, converged, seconds) in zip(jobs, outputs):
        fs, family, weighting, method, k = key
        timings.append({"feature_set": fs, "model": family, "weighting": weighting,
                        "calibration": method, "fold": k, "fit_seconds": round(seconds, 4)})
        if k == -1:
            finals[fs, family, weighting, method] = (estimator, scores, converged)
            continue
        fold_rows.append({
            "feature_set": fs, "model": family, "weighting": weighting,
            "calibration": method, "setting": label(chosen[fs, family, weighting]),
            "fold": k, **score_metrics(y_train[folds[k][1]], scores),
            "converged": converged,
        })
    cv_folds = pd.DataFrame(fold_rows)
    cv_summary = select_variant(cv_folds)
    weighting_table = weighting_after_calibration(cv_folds)

    # The uncalibrated outer folds are PIP-14's CV fits, so they must give its AP.
    pip14 = pd.read_csv(TUNING_DIR / "cv_folds.csv").set_index(
        ["feature_set", "model", "setting", "fold"])["average_precision"]
    plain = cv_folds.loc[cv_folds["calibration"].eq("none")]
    reproduced = np.allclose(
        plain["average_precision"].to_numpy(),
        pip14.loc[list(zip(plain["feature_set"], plain["model"], plain["setting"],
                           plain["fold"]))].to_numpy(), rtol=0, atol=1e-12)

    metrics_rows, prediction_frames, reliability_frames = [], [], []
    reloaded, fit_metadata = {}, {}
    model_dir.mkdir(parents=True, exist_ok=True)
    for (fs, family, weighting, method), (estimator, scores, converged) in finals.items():
        key = f"{family}_{fs}_{weighting}_{method}"
        path = model_dir / f"{key}.joblib"
        joblib.dump(estimator, path)
        reloaded[key] = bool(np.array_equal(_scores(joblib.load(path), X_val), scores))
        setting = chosen[fs, family, weighting]
        fit_metadata[key] = {
            "path": f"models/calibration/{key}.joblib",
            "family": family, "feature_set": fs, "weighting": weighting,
            "calibration": method, "setting": label(setting),
            "model_fit_rows": "all 8,632 training rows",
            "calibrator_fit_rows": "none" if method == "none" else
            "OOF scores of all training rows from the 5 frozen CV folds",
            "converged": converged, "calibrator": calibrator_info(estimator, method),
        }
        extra = score_metrics(y_val, scores)
        metrics_rows.append({
            "model": key, "family": family, "feature_set": fs, "weighting": weighting,
            "calibration": method, "partition": "validation",
            "threshold_rule": "reference_0.5", "threshold": REFERENCE_THRESHOLD,
            "setting": label(setting),
            **evaluate_scores(y_val, scores, REFERENCE_THRESHOLD),
            **{m: extra[m] for m in ("log_loss", "ece", "mean_predicted",
                                     "distinct_scores", "scores_0_or_1",
                                     "wrong_at_0_or_1")},
        })
        prediction_frames.append(pd.DataFrame({
            "row_index": val_rows, "partition": "validation", "model": key,
            "threshold_rule": "reference_0.5", "threshold": REFERENCE_THRESHOLD,
            "y_true": y_val, "purchase_score": scores,
            "predicted_purchase": predict_from_scores(scores, REFERENCE_THRESHOLD),
        }))
        reliability_frames.append(reliability_table(y_val, scores).assign(
            model=key, feature_set=fs, family=family, weighting=weighting,
            calibration=method))
    metrics = pd.DataFrame(metrics_rows)
    reliability = pd.concat(reliability_frames, ignore_index=True)
    reliability = reliability[["model", "feature_set", "family", "weighting",
                               "calibration", *reliability.columns[:7]]]

    # One row per variant: CV mean (SD) next to validation, the evidence table.
    val_cols = ["average_precision", "roc_auc", "brier", "log_loss", "ece",
                "mean_predicted", "distinct_scores", "scores_0_or_1", "wrong_at_0_or_1",
                "precision", "recall", "f1"]
    comparison = cv_summary.merge(
        metrics[["feature_set", "family", "weighting", "calibration", *val_cols]]
        .rename(columns={"family": "model", **{c: f"validation_{c}" for c in val_cols}}),
        on=["feature_set", "model", "weighting", "calibration"])

    sigmoid_cv = cv_folds.loc[cv_folds["calibration"].eq("sigmoid"), "roc_auc"].to_numpy()
    none_cv = cv_folds.loc[cv_folds["calibration"].eq("none"), "roc_auc"].to_numpy()
    checks = {
        "fit_rows_are_training_only": len(X_train)
        == metadata["evidence"]["partitions"]["train"]["rows"],
        # The development loader holds no test rows, so scored rows come from it.
        "scored_rows_are_validation_only": bool(
            set(assignments["partition"]) == {"train", "validation"}
            and np.array_equal(X_val.index.to_numpy(), val_rows)),
        "uncalibrated_cv_reproduces_pip14": bool(reproduced),
        # Sigmoid is monotone, so it must not change the ranking.
        "sigmoid_keeps_cv_ranking": bool(np.allclose(sigmoid_cv, none_cv, rtol=0,
                                                     atol=1e-12)),
        "one_variant_selected_per_model": bool(
            cv_summary.groupby(["feature_set", "model"])["selected"].sum().eq(1).all()),
        "reloaded_predictions_identical": all(reloaded.values()),
        "logistic_fits_converged": bool(
            cv_folds.loc[cv_folds["model"].eq("logistic_regression"), "converged"].all()
            and all(v[2] for k, v in finals.items() if k[1] == "logistic_regression")),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"PIP-16 checks failed: {', '.join(failed)}")

    config = {
        "task": "PIP-16 probability calibration across models",
        "feature_sets": list(FEATURE_SETS_USED),
        "families": list(FAMILIES),
        "fit_partition": "train",
        "evaluation_partition": "validation",
        "settings": {f"{fs}/{family}/{w}": label(s) for (fs, family, w), s in chosen.items()},
        "settings_source": "results/tuning/weighting_effect.csv (PIP-14)",
        "weightings": list(WEIGHTINGS),
        "calibration_methods": list(METHODS),
        "calibrator_fit": "CalibratedClassifierCV(ensemble=False) on the frozen CV "
        "folds: OOF scores train the calibrator, then the model is refit on all rows",
        "nested_cv": "each outer fold is scored by variants fit on the other four "
        "folds, whose calibrators use those four folds as inner folds",
        "ece": "10 equal-width bins, count-weighted mean |predicted - observed|",
        "selection_rule": "per family and feature set, the lowest mean nested CV "
        "Brier; then the first variant in simplicity order whose mean paired "
        "per-fold Brier excess is no larger than its SD",
        "simplicity_order": [f"{w}/{m}" for w, m in VARIANTS],
        "seed": SEED,
        "split_id": the_split,
        "source_sha256": metadata["source"]["sha256"],
        "code_sha256": {name: file_sha256(ROOT / "src" / name) for name in (
            "calibrate_models.py", "tune_models.py", "train_logistic.py",
            "train_random_forest.py", "train_xgboost.py", "pagevalues_study.py",
            "evaluation.py", "preprocessing.py", "feature_sets.py", "split_data.py")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "joblib": joblib.__version__,
                     "matplotlib": matplotlib.__version__},
    }
    run = {"run_id": config_id("calibrate", config), **config}
    selected = cv_summary.loc[cv_summary["selected"]]
    notes = {
        "selected": {f"{r['model']}_{r['feature_set']}": f"{r['weighting']}/{r['calibration']}"
                     for _, r in selected.iterrows()},
        "saved_pipelines": fit_metadata,
    }
    paths = write_outputs(output_dir, run, metrics_rows,
                          pd.concat(prediction_frames, ignore_index=True), checks, notes)

    keys = {"run_id": run["run_id"], "split_id": the_split, "seed": SEED}
    tables = {"cv_folds": cv_folds, "cv_summary": cv_summary, "comparison": comparison,
              "weighting_after_calibration": weighting_table, "reliability": reliability}
    for name, frame in tables.items():
        paths[name] = output_dir / f"{name}.csv"
        _with_keys(frame, keys).to_csv(paths[name], index=False, lineterminator="\n")
    for fs in FEATURE_SETS_USED:
        paths[f"figure_{fs}"] = output_dir / f"reliability_{fs}.png"
        _figure(paths[f"figure_{fs}"], fs, reliability, metrics)

    # Runtimes vary between runs, so they live apart from the deterministic files.
    run_log = {
        "run_id": run["run_id"],
        "n_jobs": N_JOBS,
        "total_seconds": round(time.perf_counter() - total_start, 3),
        "fit_seconds": timings,
        "machine": {"platform": platform.platform(), "processor": platform.machine()},
    }
    paths["run_log"] = output_dir / "run_log.json"
    paths["run_log"].write_text(json.dumps(run_log, indent=2) + "\n", encoding="utf-8")
    return {"run": run, "checks": checks, "run_log": run_log, "paths": paths,
            "metrics": metrics, **tables}


def main() -> None:
    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    result = train_and_evaluate()
    print(f"Run {result['run']['run_id']} on {result['run']['split_id']}, seed {SEED}")
    cols = ["feature_set", "model", "weighting", "calibration", "mean_brier", "std_brier",
            "mean_log_loss", "mean_ece", "mean_average_precision", "brier_excess_mean",
            "brier_excess_std", "selected", "validation_brier", "validation_log_loss",
            "validation_ece", "validation_average_precision"]
    print("Nested training CV (mean over 5 folds); validation for reference:")
    print(result["comparison"][cols].to_string(index=False, float_format=fmt))
    print("\nWeighted minus unweighted, per calibration method (training CV):")
    print(result["weighting_after_calibration"].to_string(index=False, float_format=fmt))
    print(f"\nChecks: {json.dumps(result['checks'])}")
    print(f"Runtime: {result['run_log']['total_seconds']} s")


if __name__ == "__main__":
    main()
