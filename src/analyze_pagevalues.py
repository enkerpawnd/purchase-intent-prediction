"""PIP-15: compare how much each tuned model family depends on PageValues.

Run from the repository root:  python -m src.analyze_pagevalues

Builds one matched study from the PIP-14 tuned models (logistic regression,
random forest and XGBoost, each tuned on all 17 inputs and on the 16 without
PageValues):

1. Paired training CV AP per fold, read from results/tuning/: the AP each family
   loses without PageValues, and paired per-fold comparisons between families.
2. Refit the six chosen settings on all training rows, check that they reproduce
   the PIP-14 validation scores, and score validation overall and for sessions
   with PageValues = 0 and > 0.
3. Permutation importance on validation (drop in AP, same repeats and seed) for
   every model, so PageValues importance is compared with one method.
4. Exploratory: tune each family on the 14 inputs without PageValues,
   BounceRates and ExitRates, with the PIP-14 grids and selection rule.

Reference rows: the PageValues-only models are read from PIP-09/12/13
(results/pagevalues/<family>/); the class-prior dummy and the random baseline
are recomputed. Validation compares finished candidates; nothing is selected on
it. The test partition is never scored.
"""

import json
import platform
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/analyze_pagevalues.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.inspection import permutation_importance

from src import pagevalues_study
from src.evaluation import REFERENCE_THRESHOLD, config_id, evaluate_scores, file_sha256
from src.pagevalues_study import INK, MUTED, PV_ONLY, _fit, _scores
from src.preprocessing import split_features_target
from src.split_data import (
    DEFAULT_SPLIT_DIR,
    ROOT,
    SEED,
    iter_training_cv,
    load_development_splits,
    split_id,
)
from src.train_random_forest import _with_keys
from src.tune_models import (
    FAMILIES,
    label,
    make_pipeline,
    random_baseline_table,
    settings,
    summarize_random_baseline,
    tune_family,
)

FULL, NO_PV, NO_ANALYTICS = "all_17", "without_pagevalues_16", "without_analytics_14"
FEATURE_SETS_USED = (FULL, NO_PV, NO_ANALYTICS)
INPUTS = (FULL, NO_PV, NO_ANALYTICS, PV_ONLY)
INPUT_NAMES = {FULL: "All 17", NO_PV: "Without PageValues (16)",
               NO_ANALYTICS: "Without analytics (14, exploratory)",
               PV_ONLY: "PageValues only"}
FAMILY_NAMES = {"logistic_regression": "Logistic regression",
                "random_forest": "Random forest", "xgboost": "XGBoost"}
GROUPS = ("all", "pagevalues_zero", "pagevalues_positive")
# Each nonlinear family against logistic regression, then the two tree models.
COMPARISONS = (("random_forest", "logistic_regression"),
               ("xgboost", "logistic_regression"),
               ("xgboost", "random_forest"))
QUANTITIES = (f"ap_{FULL}", f"ap_{NO_PV}", "loss_without_pagevalues",
              "gain_over_pagevalues_only", "lift_kept_without_pagevalues")
TUNING_DIR = ROOT / "results/tuning"
PV_STUDY_DIR = ROOT / "results/pagevalues"
OUTPUT_DIR = ROOT / "results/pagevalues_analysis"
MODEL_DIR = ROOT / "models/pagevalues_analysis"
PERMUTATION_REPEATS = 20  # same as PIP-09
# Slots 1-4 of the dataviz reference palette; slot 4 passes the CVD check next to 3.
COLORS = {**pagevalues_study.COLORS, NO_ANALYTICS: "#eda100"}
METRICS = ["average_precision", "roc_auc", "brier", "precision", "recall", "f1"]


def _published(path: Path, the_split: str) -> pd.DataFrame:
    """Read an earlier run's CSV; refuse it if it was made on another split."""
    frame = pd.read_csv(path)
    if set(frame["split_id"]) != {the_split}:
        raise ValueError(f"{path.relative_to(ROOT)} was not made on {the_split}.")
    return frame


def paired_folds(fold_ap: pd.DataFrame, fold_rates: list[float]) -> pd.DataFrame:
    """One row per family and fold: AP of each input set and the paired differences."""
    paired = fold_ap.pivot(index=["model", "fold"], columns="inputs",
                           values="average_precision")[list(INPUTS)]
    paired = paired.add_prefix("ap_").reset_index()
    paired.columns.name = None
    paired.insert(2, "purchase_rate", np.asarray(fold_rates)[paired["fold"]])
    full = paired[f"ap_{FULL}"]
    paired["loss_without_pagevalues"] = full - paired[f"ap_{NO_PV}"]
    paired["loss_without_analytics"] = full - paired[f"ap_{NO_ANALYTICS}"]
    paired["gain_over_pagevalues_only"] = full - paired[f"ap_{PV_ONLY}"]
    # Share of the full model's AP above the no-skill level (the purchase rate)
    # that the model keeps without PageValues.
    paired["lift_kept_without_pagevalues"] = (
        (paired[f"ap_{NO_PV}"] - paired["purchase_rate"]) / (full - paired["purchase_rate"]))
    order = paired["model"].map(FAMILIES.index)
    return paired.assign(_order=order).sort_values(["_order", "fold"]).drop(
        columns="_order").reset_index(drop=True)


def compare_families(paired: pd.DataFrame) -> pd.DataFrame:
    """Paired per-fold differences between families for each quantity."""
    by_family = paired.set_index(["model", "fold"])
    rows = []
    for quantity in QUANTITIES:
        for family, other in COMPARISONS:
            diff = (by_family.loc[family, quantity] - by_family.loc[other, quantity]).to_numpy()
            rows.append({"quantity": quantity, "family": family, "minus_family": other,
                         "mean": diff.mean(), "sd": diff.std(ddof=1), "min": diff.min(),
                         "max": diff.max(), "folds_positive": int((diff > 0).sum())})
    return pd.DataFrame(rows)


def matched_table(fold_scores: pd.DataFrame, cv_means: pd.DataFrame,
                  validation: pd.DataFrame, baselines: list[dict]) -> pd.DataFrame:
    """Every model's CV and validation results with its paired AP loss vs all 17."""
    full = fold_scores.loc[fold_scores["inputs"].eq(FULL)].set_index(
        ["model", "fold"])["average_precision"]
    overall = validation.loc[validation["group"].eq("all")].set_index(["model", "inputs"])
    rows = []
    for _, row in cv_means.iterrows():
        key = (row["model"], row["inputs"])
        ap = fold_scores.loc[fold_scores["model"].eq(key[0])
                             & fold_scores["inputs"].eq(key[1])].set_index("fold")[
            "average_precision"]
        loss = full.loc[key[0]] - ap
        rows.append({**row.to_dict(), "cv_ap_mean": ap.mean(), "cv_ap_sd": ap.std(ddof=1),
                     "cv_ap_loss_vs_all_17_mean": loss.mean(),
                     "cv_ap_loss_vs_all_17_sd": loss.std(ddof=1),
                     **overall.loc[key, METRICS].add_prefix("val_").to_dict()})
    columns = ["model", "inputs", "setting", "source", "cv_ap_mean", "cv_ap_sd",
               "cv_roc_auc_mean", "cv_brier_mean", "cv_ap_loss_vs_all_17_mean",
               "cv_ap_loss_vs_all_17_sd", *(f"val_{m}" for m in METRICS)]
    return pd.DataFrame(rows + baselines)[columns]


def baseline_rows(y_train: np.ndarray, y_val: np.ndarray, folds: list) -> list[dict]:
    """Class-prior dummy (PIP-06) and random baseline (PIP-14), on CV and validation."""
    prior_cv = pd.DataFrame([
        evaluate_scores(y_train[held], np.full(len(held), y_train[fit].mean()))
        for fit, held in folds])
    prior_val = evaluate_scores(y_val, np.full(len(y_val), y_train.mean()))
    rand = summarize_random_baseline(random_baseline_table(y_train, y_val, folds)).set_index(
        "partition")
    return [
        {"model": "class_prior_dummy", "inputs": "none", "setting": "training purchase rate",
         "source": "recomputed (PIP-06)", "cv_ap_mean": prior_cv["average_precision"].mean(),
         "cv_ap_sd": prior_cv["average_precision"].std(ddof=1),
         "cv_roc_auc_mean": prior_cv["roc_auc"].mean(), "cv_brier_mean": prior_cv["brier"].mean(),
         **{f"val_{m}": prior_val[m] for m in METRICS}},
        {"model": "random_baseline", "inputs": "none", "setting": "mean of 10 seeds",
         "source": "recomputed (PIP-14)", "cv_ap_mean": rand.loc["cv", "average_precision_mean"],
         "cv_ap_sd": rand.loc["cv", "average_precision_std"],
         "cv_roc_auc_mean": rand.loc["cv", "roc_auc_mean"],
         "cv_brier_mean": rand.loc["cv", "brier_mean"],
         **{f"val_{m}": rand.loc["validation", f"{m}_mean"] for m in METRICS}},
    ]


def _figure(path: Path, paired: pd.DataFrame, validation: pd.DataFrame) -> None:
    style = {"figure.facecolor": "white", "savefig.facecolor": "white",
             "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
             "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
             "axes.spines.right": False}
    families = list(FAMILIES)
    x = np.arange(len(families))
    ticks = [FAMILY_NAMES[f].replace(" ", "\n", 1) for f in families]
    width = 0.2
    with plt.rc_context(style):
        fig, (left, middle, right) = plt.subplots(1, 3, figsize=(16, 4.8),
                                                  width_ratios=[1.4, 1, 1.4])

        # Left: mean CV AP per input set; dots are the five folds.
        for i, name in enumerate(INPUTS):
            offset = x + (i - 1.5) * width
            means = [paired.loc[paired["model"].eq(f), f"ap_{name}"].mean() for f in families]
            left.bar(offset, means, width=width - 0.03, color=COLORS[name],
                     label=INPUT_NAMES[name])
            for f, family in enumerate(families):
                ap = paired.loc[paired["model"].eq(family), f"ap_{name}"]
                left.scatter(np.full(len(ap), offset[f]), ap, s=9, color=INK, zorder=3,
                             linewidth=0)
                # Label above the highest fold so the text never sits on a dot.
                left.text(offset[f], ap.max() + 0.015, f"{means[f]:.2f}", ha="center",
                          fontsize=7)
        left.axhline(paired["purchase_rate"].mean(), color=INK, linestyle="--",
                     linewidth=1, label="No-skill AP (purchase rate)")
        left.set(xticks=x, xticklabels=ticks, ylabel="Average precision", ylim=(0, 0.9),
                 title="Training CV AP by input set\n(bar: mean, dots: 5 folds)")

        # Middle: paired AP loss without PageValues; grey lines join the same fold.
        for _, fold in paired.groupby("fold"):
            middle.plot(x, fold["loss_without_pagevalues"], color=MUTED, linewidth=1,
                        zorder=1)
        for f, family in enumerate(families):
            loss = paired.loc[paired["model"].eq(family), "loss_without_pagevalues"]
            middle.scatter(np.full(len(loss), f), loss, s=40, color=COLORS[NO_PV],
                           edgecolor="white", linewidth=1.5, zorder=2)
            middle.text(f, loss.max() + 0.012, f"{loss.mean():.3f}\n(SD {loss.std():.3f})",
                        ha="center", fontsize=8)
        middle.set(xticks=x, xticklabels=ticks, ylim=(0, 0.5), xlim=(-0.5, 2.5),
                   ylabel="All 17 minus without-PageValues AP",
                   title="AP lost without PageValues\n(lines join the same CV fold)")

        # Right: validation AP on sessions with PageValues = 0.
        zero = validation.loc[validation["group"].eq("pagevalues_zero")].set_index(
            ["model", "inputs"])
        for i, name in enumerate(INPUTS):
            values = [zero.loc[(f, name), "average_precision"] for f in families]
            bars = right.bar(x + (i - 1.5) * width, values, width=width - 0.03,
                             color=COLORS[name], label=INPUT_NAMES[name])
            right.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
        first = zero.iloc[0]
        right.axhline(first["prevalence"], color=INK, linestyle="--", linewidth=1,
                      label="No-skill AP (purchase rate)")
        right.set(xticks=x, xticklabels=ticks, ylabel="Average precision", ylim=(0, 0.3),
                  title=f"Validation AP when PageValues = 0\n({int(first['n']):,} sessions, "
                        f"{int(first['n_purchases'])} purchases)")

        fig.suptitle("PageValues dependence across the tuned model families", fontsize=12)
        handles, names = left.get_legend_handles_labels()
        fig.legend(handles, names, loc="lower center", ncol=len(names), fontsize=8,
                   frameon=False, bbox_to_anchor=(0.5, -0.04))
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
        plt.close(fig)


def run_analysis(output_dir: str | Path = OUTPUT_DIR,
                 model_dir: str | Path = MODEL_DIR) -> dict:
    start = time.perf_counter()
    output_dir, model_dir = Path(output_dir), Path(model_dir)
    data, assignments, metadata = load_development_splits()
    the_split = split_id(DEFAULT_SPLIT_DIR)

    train_rows = np.sort(assignments.loc[assignments["partition"].eq("train"),
                                         "row_index"].to_numpy())
    val_rows = np.sort(assignments.loc[assignments["partition"].eq("validation"),
                                       "row_index"].to_numpy())
    # Every pipeline receives all 17 inputs and drops what its feature set excludes.
    X_train, y_train = split_features_target(data.loc[train_rows], FULL)
    X_val, y_val_int = split_features_target(data.loc[val_rows], FULL)
    y_train_bool = y_train.to_numpy().astype(bool)
    y_val = y_val_int.to_numpy().astype(bool)
    folds = list(iter_training_cv(assignments))
    fold_rates = [y_train_bool[held].mean() for _, held in folds]
    masks = {"all": np.ones(len(X_val), dtype=bool),
             "pagevalues_zero": X_val["PageValues"].eq(0).to_numpy(),
             "pagevalues_positive": X_val["PageValues"].gt(0).to_numpy()}

    # 1. Per-fold CV results of the settings PIP-14 chose, plus the 14-input run.
    inputs_used = [TUNING_DIR / "cv_summary.csv", TUNING_DIR / "cv_folds.csv",
                   TUNING_DIR / "predictions.csv"]
    cv_summary = _published(inputs_used[0], the_split)
    chosen = cv_summary.loc[cv_summary["selected"], ["feature_set", "model", "setting"]]
    fold_cols = ["feature_set", "model", "setting", "fold", "average_precision",
                 "roc_auc", "brier", "converged"]
    fold_frames = [_published(inputs_used[1], the_split).merge(chosen)[fold_cols]]
    chosen_settings = {(fs, family): next(s for s in settings(family) if label(s) == name)
                       for fs, family, name in chosen.itertuples(index=False)}
    exploratory = []
    for family in FAMILIES:
        cv = tune_family(family, NO_ANALYTICS, X_train, y_train, folds)
        exploratory.append(cv["summary"])
        chosen_settings[(NO_ANALYTICS, family)] = cv["selected"]
        name = label(cv["selected"])
        fold_frames.append(cv["per_fold"].loc[cv["per_fold"]["setting"].eq(name), fold_cols])
    fold_scores = pd.concat(fold_frames, ignore_index=True).rename(
        columns={"feature_set": "inputs"})

    # PageValues-only references from PIP-09/12/13 (same folds, validation rows).
    pv_folds, pv_means, pv_validation = [], [], []
    for family in FAMILIES:
        study = PV_STUDY_DIR / family
        inputs_used += [study / "paired_cv.csv", study / "cv_settings.csv",
                        study / "validation_by_group.csv"]
        paired_cv = _published(study / "paired_cv.csv", the_split)
        pv_folds.append(pd.DataFrame({"inputs": PV_ONLY, "model": family,
                                      "fold": paired_cv["fold"],
                                      "average_precision": paired_cv[f"ap_{PV_ONLY}"]}))
        cv = _published(study / "cv_settings.csv", the_split)
        cv = cv.loc[cv["variant"].eq(PV_ONLY) & cv["selected"]].iloc[0]
        pv_means.append({"model": family, "inputs": PV_ONLY, "setting": cv["setting"],
                         "source": f"results/pagevalues/{family} (PIP-09 design)",
                         "cv_roc_auc_mean": cv["mean_roc_auc"],
                         "cv_brier_mean": cv["mean_brier"]})
        by_group = _published(study / "validation_by_group.csv", the_split)
        by_group = by_group.loc[by_group["variant"].eq(PV_ONLY)].drop(
            columns=["run_id", "split_id", "seed", "variant"])
        pv_validation.append(by_group.assign(model=family, inputs=PV_ONLY))

    # 2. Refit each chosen setting, save, reload and score validation by group.
    pip14 = _published(inputs_used[2], the_split)
    validation_rows, importance_frames, cv_means = [], [], []
    matches, reloaded, ignores_pv, converged = {}, {}, {}, {}
    model_dir.mkdir(parents=True, exist_ok=True)
    for fs in FEATURE_SETS_USED:
        for family in FAMILIES:
            key = f"{family}_{fs}"
            setting = chosen_settings[(fs, family)]
            pipeline = make_pipeline(family, setting, fs)
            converged[key] = _fit(pipeline, X_train, y_train)
            joblib.dump(pipeline, model_dir / f"{key}.joblib")
            scores = _scores(pipeline, X_val)
            reloaded[key] = bool(np.array_equal(
                _scores(joblib.load(model_dir / f"{key}.joblib"), X_val), scores))
            if fs != FULL:
                ignores_pv[key] = bool(np.array_equal(
                    _scores(pipeline, X_val.assign(PageValues=0.0)), scores))
            if fs != NO_ANALYTICS:
                published = pip14.loc[pip14["model"].eq(key)].sort_values("row_index")
                matches[key] = bool(
                    np.array_equal(published["row_index"].to_numpy(), val_rows)
                    and np.array_equal(published["purchase_score"].to_numpy(), scores))
            source = ("results/tuning (PIP-14)" if fs != NO_ANALYTICS
                      else "tuned here, exploratory")
            folds_here = fold_scores.loc[fold_scores["model"].eq(family)
                                         & fold_scores["inputs"].eq(fs)]
            cv_means.append({"model": family, "inputs": fs, "setting": label(setting),
                             "source": source,
                             "cv_roc_auc_mean": folds_here["roc_auc"].mean(),
                             "cv_brier_mean": folds_here["brier"].mean()})
            for group in GROUPS:
                validation_rows.append({
                    "model": family, "inputs": fs, "setting": label(setting), "group": group,
                    "threshold": REFERENCE_THRESHOLD,
                    **evaluate_scores(y_val[masks[group]], scores[masks[group]]),
                })
            # 3. Shuffle one validation column at a time; AP is the metric that drops.
            perm = permutation_importance(pipeline, X_val, y_val_int,
                                          scoring="average_precision",
                                          n_repeats=PERMUTATION_REPEATS, random_state=SEED)
            importance = pd.DataFrame({"model": family, "inputs": fs,
                                       "feature": X_val.columns,
                                       "ap_drop_mean": perm.importances_mean,
                                       "ap_drop_sd": perm.importances_std})
            importance = importance.sort_values(["ap_drop_mean", "feature"],
                                                ascending=[False, True], ignore_index=True)
            importance.insert(3, "rank", np.arange(1, len(importance) + 1))
            importance_frames.append(importance)

    validation = pd.DataFrame(validation_rows)
    validation = pd.concat([validation, *(f[validation.columns] for f in pv_validation)],
                           ignore_index=True)
    fold_ap = pd.concat([fold_scores[["inputs", "model", "fold", "average_precision"]],
                         *pv_folds], ignore_index=True)
    paired = paired_folds(fold_ap, fold_rates)
    comparison = compare_families(paired)
    table = matched_table(fold_ap, pd.DataFrame(cv_means + pv_means), validation,
                          baseline_rows(y_train_bool, y_val, folds))
    importance = pd.concat(importance_frames, ignore_index=True)
    exploratory = pd.concat(exploratory, ignore_index=True)

    checks = {
        "fit_rows_are_training_only": len(X_train)
        == metadata["evidence"]["partitions"]["train"]["rows"],
        # The development loader holds no test rows, so scored rows come from it.
        "scored_rows_are_validation_only": bool(
            set(assignments["partition"]) == {"train", "validation"}
            and np.array_equal(X_val.index.to_numpy(), val_rows)),
        "refits_match_pip14_validation_scores": all(matches.values()),
        "reloaded_predictions_identical": all(reloaded.values()),
        "models_without_pagevalues_ignore_it": all(ignores_pv.values()),
        "logistic_fits_converged": bool(
            fold_scores.loc[fold_scores["model"].eq("logistic_regression"),
                            "converged"].all()
            and all(v for k, v in converged.items() if k.startswith("logistic"))),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"PIP-15 checks failed: {', '.join(failed)}")

    config = {
        "task": "PIP-15 PageValues dependence across tuned families",
        "families": list(FAMILIES),
        "feature_sets": list(FEATURE_SETS_USED),
        "exploratory_feature_set": NO_ANALYTICS,
        "selected": {f"{family}_{fs}": label(s)
                     for (fs, family), s in sorted(chosen_settings.items())},
        "evaluation_partition": "validation",
        "threshold": REFERENCE_THRESHOLD,
        "permutation_importance": {"scoring": "average_precision",
                                   "n_repeats": PERMUTATION_REPEATS, "partition": "validation"},
        "published_inputs_sha256": {str(p.relative_to(ROOT)): file_sha256(p)
                                    for p in inputs_used},
        "seed": SEED,
        "split_id": the_split,
        "source_sha256": metadata["source"]["sha256"],
        "code_sha256": {name: file_sha256(ROOT / "src" / name) for name in (
            "analyze_pagevalues.py", "tune_models.py", "pagevalues_study.py",
            "evaluation.py", "preprocessing.py", "feature_sets.py", "split_data.py")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "matplotlib": matplotlib.__version__},
    }
    run = {"run_id": config_id("pv-analysis", config), **config}
    keys = {"run_id": run["run_id"], "split_id": the_split, "seed": SEED}

    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {"matched_table": table, "paired_cv": paired, "family_comparison": comparison,
              "validation_by_group": validation, "permutation_importance": importance,
              "cv_settings_without_analytics_14": exploratory}
    for name, frame in tables.items():
        _with_keys(frame, keys).to_csv(output_dir / f"{name}.csv", index=False,
                                       lineterminator="\n")
    loss = paired.groupby("model", sort=False)["loss_without_pagevalues"]
    results = {
        "run": run,
        "cv_ap_loss_without_pagevalues": {
            family: {"mean": loss.get_group(family).mean(),
                     "sd": loss.get_group(family).std(ddof=1),
                     "min": loss.get_group(family).min(),
                     "max": loss.get_group(family).max()} for family in FAMILIES},
        "checks": checks,
    }
    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _figure(output_dir / "pagevalues_analysis.png", paired, validation)
    # Runtime varies between runs, so it is kept apart from the deterministic files.
    run_log = {"run_id": run["run_id"],
               "total_seconds": round(time.perf_counter() - start, 3),
               "machine": {"platform": platform.platform(),
                           "processor": platform.machine()}}
    (output_dir / "run_log.json").write_text(json.dumps(run_log, indent=2) + "\n",
                                             encoding="utf-8")
    return {"run": run, "checks": checks, "run_log": run_log, "output_dir": output_dir,
            **tables}


def main() -> None:
    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    result = run_analysis()
    print(f"Run {result['run']['run_id']} on {result['run']['split_id']}, seed {SEED}")
    print("\nMatched table (training CV; validation at 0.5 for comparison only):")
    print(result["matched_table"].drop(columns=["setting", "source"]).to_string(
        index=False, float_format=fmt))
    print("\nPaired per-fold differences between families:")
    print(result["family_comparison"].to_string(index=False, float_format=fmt))
    by_group = result["validation_by_group"]
    print("\nValidation on sessions with PageValues = 0:")
    print(by_group.loc[by_group["group"].eq("pagevalues_zero"),
                       ["model", "inputs", "n", "n_purchases", "average_precision",
                        "roc_auc", "brier", "precision", "recall", "predicted_purchases"]
                       ].to_string(index=False, float_format=fmt))
    importance = result["permutation_importance"]
    print("\nPageValues permutation importance (validation AP drop):")
    print(importance.loc[importance["feature"].eq("PageValues")].to_string(
        index=False, float_format=fmt))
    print(f"\nChecks: {json.dumps(result['checks'])}")
    print(f"Results in {result['output_dir'].relative_to(ROOT)}; "
          f"runtime {result['run_log']['total_seconds']} s")


if __name__ == "__main__":
    main()
