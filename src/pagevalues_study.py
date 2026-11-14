"""PIP-09: measure how much a model depends on PageValues.

Run from the repository root:  python -m src.pagevalues_study

Each of three input variants is tuned on its own over the frozen five training
CV folds, refit on all training rows and scored on validation:

* all_17: every input
* without_pagevalues_16: every input except PageValues
* pagevalues_only: PageValues alone, a reference for how far one input goes

Outputs: paired per-fold CV AP differences, validation metrics overall and split
by PageValues = 0 / > 0, and permutation importance on validation for the
all_17 model. `run_study` takes any pipeline factory and settings grid, so the
tree models (PIP-12/13) can write the same files to results/pagevalues/<model>/.
The test partition is never scored.
"""

import json
import platform
import sys
import time
import warnings
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/pagevalues_study.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation import config_id, evaluate_scores, file_sha256
from src.preprocessing import make_model_pipeline, split_features_target
from src.split_data import (
    DEFAULT_SPLIT_DIR,
    ROOT,
    SEED,
    iter_training_cv,
    load_development_splits,
    split_id,
)
from src.train_logistic import C_VALUES, CLASS_WEIGHTS, FIXED_PARAMS

FULL = "all_17"
NO_PV = "without_pagevalues_16"
PV_ONLY = "pagevalues_only"
VARIANTS = (FULL, NO_PV, PV_ONLY)
VARIANT_NAMES = {FULL: "All 17 inputs", NO_PV: "Without PageValues (16)",
                 PV_ONLY: "PageValues only"}
GROUP_NAMES = {"all": "All sessions", "pagevalues_zero": "PageValues = 0",
               "pagevalues_positive": "PageValues > 0"}
RESULTS_DIR = ROOT / "results/pagevalues"
MODELS_DIR = ROOT / "models/pagevalues"
PERMUTATION_REPEATS = 20
# Same grid and order as PIP-07, so exact ties resolve the same way.
LOGISTIC_SETTINGS = [{"C": c, "class_weight": w} for w in CLASS_WEIGHTS for c in C_VALUES]
# Categorical slots 1-3 of the dataviz reference palette (checked for colour blindness).
COLORS = {FULL: "#2a78d6", NO_PV: "#eb6834", PV_ONLY: "#1baf7a"}
INK, MUTED = "#2b2b2b", "#8a8a85"


def pagevalues_only_pipeline(estimator) -> Pipeline:
    """Standardize PageValues and drop every other input before the estimator."""
    # Scaling is a monotone transform, so tree models can reuse this unchanged.
    select = ColumnTransformer([("numeric", StandardScaler(), ["PageValues"])])
    return Pipeline([("preprocess", select), ("model", estimator)])


def logistic_pipeline(setting: dict, variant: str) -> Pipeline:
    """PIP-07 logistic regression (same fixed parameters) for one input variant."""
    estimator = LogisticRegression(**FIXED_PARAMS, **setting)
    if variant == PV_ONLY:
        return pagevalues_only_pipeline(estimator)
    return make_model_pipeline(estimator, variant, scale_numeric=True)


def _label(setting: dict) -> str:
    return ", ".join(f"{k}={'none' if v is None else v}" for k, v in setting.items())


def _fit(pipeline, X, y) -> bool:
    """Fit and return False if the solver reported that it did not converge."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(X, y)
    converged = True
    for w in caught:
        if issubclass(w.category, ConvergenceWarning):
            converged = False
        else:  # pass every other warning through unchanged
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return converged


def _scores(pipeline, X) -> np.ndarray:
    return pipeline.predict_proba(X)[:, list(pipeline.classes_).index(1)]


def tune_on_cv(make_pipeline, settings: list[dict], variant: str, X, y, folds) -> tuple:
    """Score every setting on the training CV folds; pick the highest mean AP."""
    rows = []
    for setting in settings:
        for fold, (fit, held) in enumerate(folds):
            pipeline = make_pipeline(setting, variant)
            converged = _fit(pipeline, X.iloc[fit], y.iloc[fit])
            y_held = y.iloc[held].to_numpy().astype(bool)
            scores = _scores(pipeline, X.iloc[held])
            rows.append({
                "variant": variant,
                "setting": _label(setting),
                "fold": fold,
                "average_precision": average_precision_score(y_held, scores),
                "roc_auc": roc_auc_score(y_held, scores),
                "brier": brier_score_loss(y_held, scores, pos_label=True),
                "converged": converged,
            })
    per_fold = pd.DataFrame(rows)
    summary = (
        per_fold.groupby(["variant", "setting"], sort=False)
        .agg(mean_average_precision=("average_precision", "mean"),
             std_average_precision=("average_precision", "std"),
             mean_roc_auc=("roc_auc", "mean"),
             mean_brier=("brier", "mean"),
             all_converged=("converged", "all"))
        .reset_index()
    )
    # Exact ties keep grid order (argmax returns the first maximum).
    best = int(summary["mean_average_precision"].to_numpy().argmax())
    summary["selected"] = summary.index == best
    selected_ap = per_fold.loc[per_fold["setting"].eq(summary.loc[best, "setting"]),
                               "average_precision"].to_numpy()
    return summary, selected_ap, settings[best], bool(per_fold["converged"].all())


def _with_keys(frame: pd.DataFrame, keys: dict) -> pd.DataFrame:
    frame = frame.copy()
    for offset, (column, value) in enumerate(keys.items()):
        frame.insert(offset, column, value)
    return frame


def _figure(path: Path, paired, validation, importance, model_name: str) -> None:
    style = {"figure.facecolor": "white", "savefig.facecolor": "white",
             "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
             "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
             "axes.spines.right": False}
    with plt.rc_context(style):
        fig, (left, middle, right) = plt.subplots(
            1, 3, figsize=(15, 4.6), width_ratios=[1, 1.4, 1.1]
        )

        # Left: one line per CV fold joins the three variants, so pairing is visible.
        positions = np.arange(len(VARIANTS))
        for _, fold in paired.iterrows():
            left.plot(positions, [fold[f"ap_{v}"] for v in VARIANTS], color=MUTED,
                      linewidth=1, zorder=1)
        for i, variant in enumerate(VARIANTS):
            values = paired[f"ap_{variant}"]
            left.scatter(np.full(len(values), i), values, s=40, color=COLORS[variant],
                         edgecolor="white", linewidth=1.5, zorder=2)
        delta = paired["delta_full_minus_no_pv"]
        left.text(0.5, 0.04, f"All 17 minus no-PageValues: {delta.mean():.3f} "
                  f"(SD {delta.std():.3f}, 5 folds)", transform=left.transAxes,
                  ha="center", fontsize=8)
        ticks = [f"{VARIANT_NAMES[v]}\nmean {paired[f'ap_{v}'].mean():.3f}"
                 for v in VARIANTS]
        left.set(xticks=positions, xticklabels=ticks,
                 ylabel="Average precision", ylim=(0, 1),
                 title="Training CV AP, each line one fold")
        left.tick_params(axis="x", labelsize=8)

        # Middle: validation AP by PageValues group; dashes mark the no-skill AP.
        groups = list(GROUP_NAMES)
        width = 0.26
        for i, variant in enumerate(VARIANTS):
            rows = validation.set_index(["variant", "group"]).loc[variant].loc[groups]
            x = np.arange(len(groups)) + (i - 1) * width
            bars = middle.bar(x, rows["average_precision"], width=width - 0.03,
                              color=COLORS[variant], label=VARIANT_NAMES[variant])
            middle.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
        prevalence = validation.loc[validation["variant"].eq(FULL)].set_index("group")
        for g, group in enumerate(groups):
            middle.hlines(prevalence.loc[group, "prevalence"], g - 1.5 * width,
                          g + 1.5 * width, color=INK, linestyle="--", linewidth=1)
        middle.plot([], [], color=INK, linestyle="--", linewidth=1,
                    label="No-skill AP (purchase rate)")
        counts = [f"{GROUP_NAMES[g]}\n{int(prevalence.loc[g, 'n']):,} sessions\n"
                  f"{int(prevalence.loc[g, 'n_purchases'])} purchases" for g in groups]
        middle.set(xticks=np.arange(len(groups)), xticklabels=counts,
                   ylabel="Average precision", ylim=(0, 1.08),
                   title="Validation AP by PageValues group")
        middle.tick_params(axis="x", labelsize=8)
        middle.legend(loc="upper left", fontsize=7, frameon=False)

        # Right: AP lost when each input is shuffled (all-17 model, validation).
        top = importance.head(8).iloc[::-1]
        right.barh(top["feature"], top["ap_drop_mean"], xerr=top["ap_drop_sd"],
                   color=COLORS[FULL], height=0.6, error_kw={"ecolor": INK, "lw": 1})
        right.set(xlabel="Drop in validation AP when shuffled",
                  title=f"Permutation importance ({PERMUTATION_REPEATS} repeats)")
        right.tick_params(axis="y", labelsize=8)

        fig.suptitle(f"PageValues dependence: {model_name.replace('_', ' ')}",
                     fontsize=12)
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
        plt.close(fig)


def run_study(
    model_name: str,
    make_pipeline,
    settings: list[dict],
    output_dir: str | Path | None = None,
    model_dir: str | Path | None = None,
) -> dict:
    """Run the three-variant PageValues study for one model family.

    make_pipeline(setting, variant) must return an unfitted pipeline that accepts
    the validated 17-input frame and keeps only that variant's inputs.
    """
    start = time.perf_counter()
    output_dir = Path(output_dir or RESULTS_DIR / model_name)
    model_dir = Path(model_dir or MODELS_DIR / model_name)
    data, assignments, metadata = load_development_splits()
    the_split = split_id(DEFAULT_SPLIT_DIR)

    def rows(name):
        return np.sort(assignments.loc[assignments["partition"].eq(name),
                                       "row_index"].to_numpy())

    train_rows, val_rows = rows("train"), rows("validation")
    # Every pipeline receives all 17 inputs and drops what its variant excludes.
    X_train, y_train = split_features_target(data.loc[train_rows], FULL)
    X_val, y_val_int = split_features_target(data.loc[val_rows], FULL)
    y_val = y_val_int.to_numpy().astype(bool)
    folds = list(iter_training_cv(assignments))
    groups = {
        "all": np.ones(len(X_val), dtype=bool),
        "pagevalues_zero": X_val["PageValues"].eq(0).to_numpy(),
        "pagevalues_positive": X_val["PageValues"].gt(0).to_numpy(),
    }

    summaries, fold_ap, selected, models, scores = [], {}, {}, {}, {}
    validation_rows, converged, reloaded = [], [], []
    for variant in VARIANTS:
        cv_summary, fold_ap[variant], setting, cv_converged = tune_on_cv(
            make_pipeline, settings, variant, X_train, y_train, folds
        )
        summaries.append(cv_summary)
        selected[variant] = _label(setting)
        pipeline = make_pipeline(setting, variant)
        converged += [cv_converged, _fit(pipeline, X_train, y_train)]
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, model_dir / f"{variant}.joblib")
        models[variant] = pipeline
        scores[variant] = _scores(pipeline, X_val)
        restored = joblib.load(model_dir / f"{variant}.joblib")
        reloaded.append(np.array_equal(_scores(restored, X_val), scores[variant]))
        for group, mask in groups.items():
            validation_rows.append({
                "variant": variant, "setting": selected[variant], "group": group,
                "threshold": 0.5, **evaluate_scores(y_val[mask], scores[variant][mask]),
            })
    validation = pd.DataFrame(validation_rows)

    paired = pd.DataFrame({"fold": range(len(folds)),
                           **{f"ap_{v}": fold_ap[v] for v in VARIANTS}})
    paired["delta_full_minus_no_pv"] = paired[f"ap_{FULL}"] - paired[f"ap_{NO_PV}"]
    paired["delta_full_minus_pv_only"] = paired[f"ap_{FULL}"] - paired[f"ap_{PV_ONLY}"]

    overall = validation.loc[validation["group"].eq("all")].set_index("variant")
    summary = pd.DataFrame([
        {
            "variant": v,
            "setting": selected[v],
            "cv_ap_mean": fold_ap[v].mean(),
            "cv_ap_sd": fold_ap[v].std(ddof=1),
            "cv_ap_full_minus_this_mean": (fold_ap[FULL] - fold_ap[v]).mean(),
            "cv_ap_full_minus_this_sd": (fold_ap[FULL] - fold_ap[v]).std(ddof=1),
            **overall.loc[v, ["average_precision", "roc_auc", "brier", "precision",
                              "recall", "f1"]].add_prefix("val_").to_dict(),
        }
        for v in VARIANTS
    ])

    # Shuffling one validation column at a time; AP is the metric that drops.
    perm = permutation_importance(models[FULL], X_val, y_val_int,
                                  scoring="average_precision",
                                  n_repeats=PERMUTATION_REPEATS, random_state=SEED)
    importance = pd.DataFrame({"feature": X_val.columns,
                               "ap_drop_mean": perm.importances_mean,
                               "ap_drop_sd": perm.importances_std})
    importance = importance.sort_values(["ap_drop_mean", "feature"],
                                        ascending=[False, True], ignore_index=True)

    checks = {
        "fit_rows_are_training_only": len(X_train)
        == metadata["evidence"]["partitions"]["train"]["rows"],
        # The development loader holds no test rows, so scored rows come from it.
        "scored_rows_are_validation_only": bool(
            set(assignments["partition"]) == {"train", "validation"}
            and np.array_equal(X_val.index.to_numpy(), val_rows)
        ),
        "reloaded_predictions_identical": all(reloaded),
        "no_pv_model_ignores_pagevalues": bool(np.array_equal(
            _scores(models[NO_PV], X_val.assign(PageValues=0.0)), scores[NO_PV]
        )),
        "all_fits_converged": all(converged),
    }
    failed = [k for k, ok in checks.items() if not ok and k != "all_fits_converged"]
    if failed:
        raise ValueError(f"PIP-09 checks failed: {', '.join(failed)}")

    config = {
        "task": "PIP-09 PageValues dependence",
        "model": model_name,
        "variants": {FULL: "all_17", NO_PV: "without_pagevalues_16",
                     PV_ONLY: ["PageValues"]},
        "settings": [_label(s) for s in settings],
        "selection_rule": "per variant, highest mean AP over the five frozen "
        "training CV folds; exact ties keep grid order",
        "evaluation_partition": "validation",
        "threshold": 0.5,
        "permutation_importance": {"model": FULL, "scoring": "average_precision",
                                   "n_repeats": PERMUTATION_REPEATS},
        "seed": SEED,
        "split_id": the_split,
        "source_sha256": metadata["source"]["sha256"],
        "code_sha256": {name: file_sha256(ROOT / "src" / name) for name in (
            "pagevalues_study.py", "train_logistic.py", "evaluation.py",
            "preprocessing.py", "feature_sets.py", "split_data.py")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "matplotlib": matplotlib.__version__},
    }
    run = {"run_id": config_id(f"pv-{model_name}", config), **config}
    keys = {"run_id": run["run_id"], "split_id": the_split, "seed": SEED}

    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {"summary": summary, "paired_cv": paired, "validation_by_group": validation,
              "permutation_importance": importance,
              "cv_settings": pd.concat(summaries, ignore_index=True)}
    for name, frame in tables.items():
        _with_keys(frame, keys).to_csv(output_dir / f"{name}.csv", index=False,
                                       lineterminator="\n")
    delta = paired["delta_full_minus_no_pv"]
    results = {
        "run": run,
        "selected": selected,
        "paired_cv_ap_full_minus_no_pv": {"mean": delta.mean(), "sd": delta.std(),
                                          "min": delta.min(), "max": delta.max()},
        "checks": checks,
    }
    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _figure(output_dir / "pagevalues.png", paired, validation, importance, model_name)
    # Runtime varies between runs, so it is kept apart from the deterministic files.
    run_log = {"run_id": run["run_id"],
               "total_seconds": round(time.perf_counter() - start, 3),
               "machine": {"platform": platform.platform(),
                           "processor": platform.machine()}}
    (output_dir / "run_log.json").write_text(json.dumps(run_log, indent=2) + "\n",
                                             encoding="utf-8")
    return {"run": run, "checks": checks, "run_log": run_log, "models": models,
            "output_dir": output_dir, **tables}


def main() -> None:
    result = run_study("logistic_regression", logistic_pipeline, LOGISTIC_SETTINGS)
    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    print(f"Run {result['run']['run_id']} on {result['run']['split_id']}, seed {SEED}")
    print("\nSelected settings, training CV AP and validation metrics at 0.5:")
    print(result["summary"].to_string(index=False, float_format=fmt))
    print("\nPaired training CV AP per fold:")
    print(result["paired_cv"].to_string(index=False, float_format=fmt))
    print("\nValidation by PageValues group (threshold 0.5):")
    print(result["validation_by_group"][
        ["variant", "group", "n", "n_purchases", "average_precision", "roc_auc",
         "brier", "precision", "recall", "f1"]
    ].to_string(index=False, float_format=fmt))
    print("\nPermutation importance on validation (all_17 model):")
    print(result["permutation_importance"].head(8).to_string(index=False,
                                                             float_format=fmt))
    print(f"\nChecks: {json.dumps(result['checks'])}")
    print(f"Results in {result['output_dir'].relative_to(ROOT)}; "
          f"runtime {result['run_log']['total_seconds']} s")


if __name__ == "__main__":
    main()
