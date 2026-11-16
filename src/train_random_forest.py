"""PIP-12: train and evaluate a random forest on 17 and 16 inputs.

Run from the repository root:  python -m src.train_random_forest

For each feature set (all_17 and without_pagevalues_16):

1. Compare a fixed grid of leaf sizes x class weighting (none, balanced,
   balanced_subsample) on the five frozen training CV folds. Primary metric AP.
2. Export out-of-fold (OOF) training scores for the best setting of each
   weighting, so PIP-16 can fit calibrators without touching validation.
3. Refit the selected setting on all training rows, save the whole pipeline and
   check that the reloaded pipeline gives identical validation scores.
4. Score validation and compare with logistic regression (PIP-07/PIP-09) and the
   dummy baselines, including paired per-fold CV AP differences.

Then run the PIP-09 PageValues study for the forest
(results/pagevalues/random_forest/). The test partition is never scored.
"""

import json
import platform
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/train_random_forest.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.evaluation import (
    REFERENCE_THRESHOLD,
    config_id,
    evaluate_scores,
    file_sha256,
    predict_from_scores,
    select_f1_threshold,
    write_outputs,
)
from src.pagevalues_study import (
    COLORS,
    INK,
    MUTED,
    PV_ONLY,
    pagevalues_only_pipeline,
    run_study,
)
from src.preprocessing import make_model_pipeline, split_features_target
from src.split_data import (
    DEFAULT_SPLIT_DIR,
    ROOT,
    SEED,
    iter_training_cv,
    load_development_splits,
    split_id,
)
from src.train_logistic import reliability_table

MODEL_NAME = "random_forest"
FEATURE_SETS_USED = ("all_17", "without_pagevalues_16")
OUTPUT_DIR = ROOT / "results/random_forest"
MODEL_DIR = ROOT / "models/random_forest"
BASELINE_METRICS = ROOT / "results/baselines/metrics.csv"
LOGISTIC_METRICS = ROOT / "results/logistic_regression/metrics.csv"
LOGISTIC_PREDICTIONS = ROOT / "results/logistic_regression/predictions.csv"
LOGISTIC_PV_DIR = ROOT / "results/pagevalues/logistic_regression"
# Unweighted first, so exact AP ties go to the default (no weighting).
CLASS_WEIGHTS = (None, "balanced", "balanced_subsample")
MIN_SAMPLES_LEAF = (1, 5, 20)
FIXED_PARAMS = {
    "n_estimators": 300,
    "criterion": "gini",
    "max_depth": None,  # depth is limited through min_samples_leaf instead
    "max_features": "sqrt",
    "bootstrap": True,
    # One thread: with several, predict_proba sums tree outputs in a varying order,
    # so scores can differ in the last bits and reruns are not byte-identical.
    "n_jobs": 1,
    "random_state": SEED,
}
SETTINGS = [{"min_samples_leaf": leaf, "class_weight": weight}
            for weight in CLASS_WEIGHTS for leaf in MIN_SAMPLES_LEAF]
COMPARISON_COLUMNS = ["model", "feature_set", "threshold_rule", "threshold",
                      "average_precision", "roc_auc", "brier", "accuracy", "precision",
                      "recall", "f1", "tn", "fp", "fn", "tp"]


def forest_pipeline(setting: dict, variant: str) -> Pipeline:
    """Unfitted random forest pipeline for one input variant (no scaling needed)."""
    estimator = RandomForestClassifier(**FIXED_PARAMS, **setting)
    if variant == PV_ONLY:
        return pagevalues_only_pipeline(estimator)
    return make_model_pipeline(estimator, variant, scale_numeric=False)


def _label(setting: dict) -> str:
    return f"leaf={setting['min_samples_leaf']}, {setting['class_weight'] or 'none'}"


def _scores(pipeline, X) -> np.ndarray:
    return pipeline.predict_proba(X)[:, list(pipeline.classes_).index(1)]


def compare_on_cv(X: pd.DataFrame, y: pd.Series, folds: list, feature_set: str) -> dict:
    """Score every setting on the training CV folds and keep its OOF scores."""
    fold_rows, timings, oof = [], [], {}
    for setting in SETTINGS:
        label = _label(setting)
        oof[label] = np.full(len(X), np.nan)
        for fold, (fit, held) in enumerate(folds):
            pipeline = forest_pipeline(setting, feature_set)
            start = time.perf_counter()
            pipeline.fit(X.iloc[fit], y.iloc[fit])
            timings.append({"feature_set": feature_set, "setting": label, "fold": fold,
                            "fit_seconds": round(time.perf_counter() - start, 4)})
            scores = _scores(pipeline, X.iloc[held])
            oof[label][held] = scores
            y_held = y.iloc[held].to_numpy().astype(bool)
            fold_rows.append({
                "feature_set": feature_set,
                "setting": label,
                "min_samples_leaf": setting["min_samples_leaf"],
                "class_weight": setting["class_weight"] or "none",
                "fold": fold,
                "average_precision": average_precision_score(y_held, scores),
                "roc_auc": roc_auc_score(y_held, scores),
                "log_loss": log_loss(y_held, scores, labels=[False, True]),
                "brier": brier_score_loss(y_held, scores, pos_label=True),
            })
    per_fold = pd.DataFrame(fold_rows)
    summary = (
        per_fold.groupby(["feature_set", "setting", "min_samples_leaf", "class_weight"],
                         sort=False)
        .agg(mean_average_precision=("average_precision", "mean"),
             std_average_precision=("average_precision", "std"),
             mean_roc_auc=("roc_auc", "mean"),
             mean_log_loss=("log_loss", "mean"),
             mean_brier=("brier", "mean"))
        .reset_index()
    )
    # Exact ties keep grid order (argmax returns the first maximum).
    best = int(summary["mean_average_precision"].to_numpy().argmax())
    summary["selected"] = summary.index == best
    return {"summary": summary, "per_fold": per_fold, "oof": oof,
            "selected": SETTINGS[best], "timings": timings}


def _oof_frame(cv: dict, feature_set: str, y: pd.Series, train_rows, fold_of) -> pd.DataFrame:
    """OOF scores for the best setting of each class weighting (for PIP-16)."""
    summary = cv["summary"]
    best_per_weight = summary.loc[
        summary.groupby("class_weight", sort=False)["mean_average_precision"].idxmax()
    ]
    frames = []
    for _, row in best_per_weight.iterrows():
        frames.append(pd.DataFrame({
            "feature_set": feature_set,
            "setting": row["setting"],
            "class_weight": row["class_weight"],
            "min_samples_leaf": row["min_samples_leaf"],
            "selected": row["selected"],
            "row_index": train_rows,
            "cv_fold": fold_of,
            "y_true": y.to_numpy().astype(bool),
            "oof_score": cv["oof"][row["setting"]],
        }))
    return pd.concat(frames, ignore_index=True)


def _published(path: Path, expected_split: str) -> pd.DataFrame:
    """Read an earlier result table and make sure it used the same split."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run the issue that writes it first.")
    rows = pd.read_csv(path)
    if set(rows["split_id"]) != {expected_split}:
        raise ValueError(f"{path.name} was produced on a different split.")
    return rows


def _with_keys(frame: pd.DataFrame, keys: dict) -> pd.DataFrame:
    frame = frame.copy()
    for offset, (column, value) in enumerate(keys.items()):
        frame.insert(offset, column, value)
    return frame


def _figure(path: Path, y_val: np.ndarray, curves: dict, reliability: dict) -> None:
    """PR curves and reliability: colour = feature set, dashes = logistic regression."""
    style = {"figure.facecolor": "white", "savefig.facecolor": "white",
             "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
             "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
             "axes.spines.right": False}
    with plt.rc_context(style):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
        for name, (scores, color, dashes) in curves.items():
            precision, recall, _ = precision_recall_curve(y_val, scores, pos_label=True)
            ap = average_precision_score(y_val, scores)
            left.plot(recall, precision, drawstyle="steps-post", color=color,
                      linestyle=dashes, linewidth=2, label=f"{name} (AP {ap:.3f})")
            table = reliability[name].dropna(subset=["mean_predicted"])
            brier = brier_score_loss(y_val, scores, pos_label=True)
            right.plot(table["mean_predicted"], table["observed_rate"], color=color,
                       linestyle=dashes, linewidth=2, marker="o", markersize=5,
                       label=f"{name} (Brier {brier:.3f})")
        left.axhline(y_val.mean(), color=MUTED, linestyle=":", linewidth=1,
                     label=f"Dummy baselines (AP {y_val.mean():.3f})")
        left.set(xlabel="Purchase recall", ylabel="Purchase precision", xlim=(0, 1),
                 ylim=(0, 1.02), title="Validation precision-recall")
        left.legend(loc="upper right", fontsize=8, frameon=False)
        right.plot([0, 1], [0, 1], color=MUTED, linestyle=":", linewidth=1,
                   label="Perfect calibration")
        right.set(xlabel="Predicted purchase probability",
                  ylabel="Observed purchase rate", xlim=(0, 1), ylim=(0, 1),
                  title="Validation reliability (10 equal-width bins)")
        right.legend(loc="upper left", fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
        plt.close(fig)


def train_and_evaluate(output_dir: str | Path = OUTPUT_DIR,
                       model_dir: str | Path = MODEL_DIR) -> dict:
    total_start = time.perf_counter()
    output_dir, model_dir = Path(output_dir), Path(model_dir)
    data, assignments, metadata = load_development_splits()
    the_split = split_id(DEFAULT_SPLIT_DIR)
    baselines = _published(BASELINE_METRICS, the_split)
    logistic = _published(LOGISTIC_METRICS, the_split)
    logistic_scores = _published(LOGISTIC_PREDICTIONS, the_split)
    logistic_pv = _published(LOGISTIC_PV_DIR / "validation_by_group.csv", the_split)
    logistic_cv = _published(LOGISTIC_PV_DIR / "paired_cv.csv", the_split)

    train = assignments.loc[assignments["partition"].eq("train")].sort_values("row_index")
    train_rows = train["row_index"].to_numpy()
    val_rows = np.sort(assignments.loc[assignments["partition"].eq("validation"),
                                       "row_index"].to_numpy())
    # Every pipeline receives all 17 inputs and drops what its feature set excludes.
    X_train, y_train = split_features_target(data.loc[train_rows], "all_17")
    X_val, y_val_int = split_features_target(data.loc[val_rows], "all_17")
    y_val = y_val_int.to_numpy().astype(bool)
    folds = list(iter_training_cv(assignments))

    summaries, per_folds, oof_frames, paired = [], [], [], []
    metrics_rows, prediction_frames, reliability_frames = [], [], []
    selected, scores, reloaded, timings, forest_shape = {}, {}, {}, [], {}
    cv_seconds, final_fit_seconds = {}, {}
    for fs in FEATURE_SETS_USED:
        # 1. Fixed grid on training CV folds only.
        start = time.perf_counter()
        cv = compare_on_cv(X_train, y_train, folds, fs)
        cv_seconds[fs] = round(time.perf_counter() - start, 3)
        summaries.append(cv["summary"])
        per_folds.append(cv["per_fold"])
        timings += cv["timings"]
        selected[fs] = cv["selected"]

        # 2. OOF scores for PIP-16, plus paired per-fold AP against logistic regression.
        oof_frames.append(_oof_frame(cv, fs, y_train, train_rows,
                                     train["cv_fold"].to_numpy()))
        forest_ap = cv["per_fold"].loc[
            cv["per_fold"]["setting"].eq(_label(cv["selected"])), "average_precision"
        ].to_numpy()
        paired.append(pd.DataFrame({
            "feature_set": fs, "fold": logistic_cv["fold"],
            "random_forest_ap": forest_ap,
            "logistic_regression_ap": logistic_cv[f"ap_{fs}"],
            "delta_forest_minus_logistic": forest_ap - logistic_cv[f"ap_{fs}"],
        }))

        # 3. Refit on all training rows, save, reload and compare scores.
        pipeline = forest_pipeline(cv["selected"], fs)
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        final_fit_seconds[fs] = round(time.perf_counter() - start, 3)
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, model_dir / f"{fs}.joblib")
        scores[fs] = _scores(pipeline, X_val)
        restored = joblib.load(model_dir / f"{fs}.joblib")
        reloaded[fs] = bool(np.array_equal(_scores(restored, X_val), scores[fs]))
        trees = pipeline.named_steps["model"].estimators_
        forest_shape[fs] = {
            "n_trees": len(trees),
            "mean_depth": float(np.mean([t.get_depth() for t in trees])),
            "max_depth": int(max(t.get_depth() for t in trees)),
            "mean_leaves": float(np.mean([t.get_n_leaves() for t in trees])),
        }
        if fs == "without_pagevalues_16":
            no_pv_ignores_pv = bool(np.array_equal(
                _scores(pipeline, X_val.assign(PageValues=0.0)), scores[fs]))

        # 4. Validation metrics at 0.5 and at a development threshold.
        model = f"{MODEL_NAME}_{fs}"
        thresholds = {"reference_0.5": REFERENCE_THRESHOLD,
                      "validation_max_f1": select_f1_threshold(y_val, scores[fs])}
        for rule, threshold in thresholds.items():
            metrics_rows.append({"model": model, "feature_set": fs,
                                 "partition": "validation", "threshold_rule": rule,
                                 "threshold": threshold,
                                 "setting": _label(cv["selected"]),
                                 **evaluate_scores(y_val, scores[fs], threshold)})
            prediction_frames.append(pd.DataFrame({
                "row_index": val_rows, "partition": "validation", "model": model,
                "threshold_rule": rule, "threshold": threshold, "y_true": y_val,
                "purchase_score": scores[fs],
                "predicted_purchase": predict_from_scores(scores[fs], threshold),
            }))
        reliability_frames.append(
            reliability_table(y_val, scores[fs]).assign(model=model)
        )

    checks = {
        "fit_rows_are_training_only": len(X_train)
        == metadata["evidence"]["partitions"]["train"]["rows"],
        # The development loader holds no test rows, so scored rows come from it.
        "scored_rows_are_validation_only": bool(
            set(assignments["partition"]) == {"train", "validation"}
            and np.array_equal(X_val.index.to_numpy(), val_rows)
        ),
        "oof_covers_every_training_row": bool(
            all(not np.isnan(f["oof_score"]).any() for f in oof_frames)
        ),
        "reloaded_predictions_identical": all(reloaded.values()),
        "no_pv_model_ignores_pagevalues": no_pv_ignores_pv,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"PIP-12 checks failed: {', '.join(failed)}")

    config = {
        "task": "PIP-12 random forest",
        "feature_sets": list(FEATURE_SETS_USED),
        "fit_partition": "train",
        "evaluation_partition": "validation",
        "estimator": "sklearn.ensemble.RandomForestClassifier",
        "fixed_params": FIXED_PARAMS,
        "grid": {"min_samples_leaf": list(MIN_SAMPLES_LEAF),
                 "class_weight": [w or "none" for w in CLASS_WEIGHTS]},
        "selection_rule": "per feature set, highest mean AP over the five frozen "
        "training CV folds; exact ties keep grid order (unweighted first)",
        "selected": {fs: _label(s) for fs, s in selected.items()},
        "oof_export": "best setting of each class weighting, per feature set",
        "preprocessing": "src.preprocessing.make_model_pipeline(scale_numeric=False)",
        "seed": SEED,
        "split_id": the_split,
        "source_sha256": metadata["source"]["sha256"],
        "code_sha256": {name: file_sha256(ROOT / "src" / name) for name in (
            "train_random_forest.py", "pagevalues_study.py", "evaluation.py",
            "preprocessing.py", "feature_sets.py", "split_data.py")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "matplotlib": matplotlib.__version__},
    }
    run = {"run_id": config_id("rf", config), **config}
    notes = {
        "fitted_forests": forest_shape,
        "saved_pipelines": {fs: f"models/{MODEL_NAME}/{fs}.joblib"
                            for fs in FEATURE_SETS_USED},
        "dummy_baseline_run_id": sorted(set(baselines["run_id"]))[0],
        "logistic_regression_run_ids": sorted(set(logistic["run_id"])
                                              | set(logistic_pv["run_id"])),
    }
    paths = write_outputs(output_dir, run, metrics_rows,
                          pd.concat(prediction_frames, ignore_index=True), checks, notes)

    # Validation comparison: forest vs logistic regression (both feature sets) vs dummies.
    forest_rows = pd.DataFrame(metrics_rows).assign(model=MODEL_NAME)
    logistic_no_pv = logistic_pv.loc[
        logistic_pv["variant"].eq("without_pagevalues_16") & logistic_pv["group"].eq("all")
    ].assign(model="logistic_regression", feature_set="without_pagevalues_16",
             threshold_rule="reference_0.5")
    comparison = pd.concat([
        forest_rows[COMPARISON_COLUMNS],
        logistic.assign(feature_set="all_17")[COMPARISON_COLUMNS],
        logistic_no_pv[COMPARISON_COLUMNS],
        baselines.assign(feature_set="none")[COMPARISON_COLUMNS],
    ], ignore_index=True)

    keys = {"run_id": run["run_id"], "split_id": the_split, "seed": SEED}
    tables = {
        "comparison": comparison,
        "cv_summary": pd.concat(summaries, ignore_index=True),
        "cv_folds": pd.concat(per_folds, ignore_index=True),
        "paired_cv_vs_logistic": pd.concat(paired, ignore_index=True),
        "oof_predictions": pd.concat(oof_frames, ignore_index=True),
        "reliability": pd.concat(reliability_frames, ignore_index=True),
    }
    for name, frame in tables.items():
        paths[name] = output_dir / f"{name}.csv"
        _with_keys(frame, keys).to_csv(paths[name], index=False, lineterminator="\n")

    reference = logistic_scores.loc[logistic_scores["threshold_rule"].eq("reference_0.5")]
    logistic_val = reference.set_index("row_index").loc[val_rows, "purchase_score"]
    curves = {
        "Random forest, all 17": (scores["all_17"], COLORS["all_17"], "-"),
        "Random forest, without PageValues": (
            scores["without_pagevalues_16"], COLORS["without_pagevalues_16"], "-"),
        "Logistic regression, all 17": (logistic_val.to_numpy(), COLORS["all_17"], "--"),
    }
    reliability = {name: reliability_table(y_val, s) for name, (s, _, _) in curves.items()}
    paths["validation_curves"] = output_dir / "validation_curves.png"
    _figure(paths["validation_curves"], y_val, curves, reliability)

    # Runtimes vary between runs, so they live apart from the deterministic files.
    run_log = {
        "run_id": run["run_id"],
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
    print("Training CV comparison (5 frozen folds, training rows only):")
    print(result["cv_summary"].to_string(index=False, float_format=fmt))
    print("\nPaired CV AP, random forest minus logistic regression:")
    print(result["paired_cv_vs_logistic"].to_string(index=False, float_format=fmt))
    print("\nValidation results (test partition not scored):")
    print(result["comparison"].to_string(index=False, float_format=fmt))
    print(f"\nChecks: {json.dumps(result['checks'])}")
    print(f"Runtime: {result['run_log']['total_seconds']} s")

    study = run_study(MODEL_NAME, forest_pipeline, SETTINGS)
    print("\nPageValues study (PIP-09 design) for the random forest:")
    print(study["summary"].to_string(index=False, float_format=fmt))
    print(study["validation_by_group"][
        ["variant", "group", "n", "n_purchases", "average_precision", "roc_auc",
         "brier", "precision", "recall", "f1"]
    ].to_string(index=False, float_format=fmt))
    print(f"Checks: {json.dumps(study['checks'])}")
    print(f"Results in {study['output_dir'].relative_to(ROOT)}; "
          f"runtime {study['run_log']['total_seconds']} s")


if __name__ == "__main__":
    main()
