"""PIP-23: select the final model, feature set and threshold, and save what gets frozen.

Run from the repository root:  python -m src.select_final

The choices follow the earlier issues, and this run checks them:

1. Family and settings: the PIP-14 recommended model for each feature set
   (random forest for both), refit on the training rows exactly as PIP-14 did.
2. Feature set: the 17-input model is the selected model. Its 16-input
   counterpart without PageValues is frozen next to it (PIP-15).
3. Weighting and calibration: unweighted with no calibrator, as PIP-16 kept.
4. Threshold: the PIP-03 protocol rule, maximum purchase F1 on validation (ties
   go to the larger threshold). The same rule on out-of-fold training scores and
   the 0.5 reference are reported next to it for the precision/recall tradeoff.
5. Comparators frozen for test: the two dummy baselines and the random baseline.

The fitted pipelines are saved to models/final/ (committed, so PIP-19 loads the
exact frozen bytes) and the list of frozen models to
results/final_selection/freeze_candidate.json. `python -m src.holdout freeze`
turns that list into reports/freeze_manifest.json. Only train and validation
rows are used; the test partition is never read.
"""

import json
import platform
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/select_final.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from src import train_random_forest
from src.analyze_errors import parse_setting
from src.baselines import MODELS as DUMMY_STRATEGIES
from src.evaluation import (
    REFERENCE_THRESHOLD,
    config_id,
    evaluate_scores,
    file_sha256,
    select_f1_threshold,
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

FULL = "all_17"
NO_PV = "without_pagevalues_16"
SELECTED_FEATURE_SET = FULL  # PIP-15: report 17 inputs as the main result
OUTPUT_DIR = ROOT / "results/final_selection"
MODEL_DIR = ROOT / "models/final"
TUNING_DIR = ROOT / "results/tuning"
CALIBRATION_DIR = ROOT / "results/calibration"
RANDOM_BASELINE = "random_baseline"
GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)
TRADEOFF_COLUMNS = ["average_precision", "roc_auc", "brier", "precision", "recall",
                    "f1", "tn", "fp", "fn", "tp"]


def _published(path: Path, the_split: str) -> pd.DataFrame:
    """Read an earlier run's CSV; refuse it if it was made on another split."""
    frame = pd.read_csv(path)
    if set(frame["split_id"]) != {the_split}:
        raise ValueError(f"{path.relative_to(ROOT)} was not made on {the_split}.")
    return frame


def _with_keys(frame: pd.DataFrame, keys: dict) -> pd.DataFrame:
    out = frame.copy()
    for position, (name, value) in enumerate(keys.items()):
        out.insert(position, name, value)
    return out


def _scores(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def random_baseline_scores(purchase_rate: float, n: int, seed: int = SEED) -> np.ndarray:
    """PIP-14 random baseline: score 1 at random, at the training purchase rate."""
    return (np.random.default_rng(seed).random(n) < purchase_rate).astype(float)


def forest(setting_label: str, feature_set: str):
    """Unfitted PIP-14 random forest pipeline for one setting label."""
    setting = parse_setting(setting_label)
    estimator = RandomForestClassifier(**{**train_random_forest.FIXED_PARAMS, **setting})
    return make_model_pipeline(estimator, feature_set, scale_numeric=False)


def oof_scores(pipeline, X: pd.DataFrame, y: pd.Series, folds: list) -> tuple:
    """Out-of-fold training scores and per-fold AP on the frozen CV folds."""
    scores, fold_ap = np.empty(len(y)), []
    for fit, held in folds:
        fold_model = clone(pipeline).fit(X.iloc[fit], y.iloc[fit])
        scores[held] = _scores(fold_model, X.iloc[held])
        fold_ap.append(average_precision_score(y.iloc[held], scores[held]))
    return scores, fold_ap


def threshold_tradeoff(scores: dict, labels: dict, thresholds: dict) -> pd.DataFrame:
    """Metrics for every model, threshold rule and partition (OOF and validation)."""
    rows = []
    for model, rules in thresholds.items():
        for rule, threshold in rules.items():
            for partition in ("oof_train", "validation"):
                metrics = evaluate_scores(labels[partition], scores[model][partition],
                                          threshold)
                rows.append({"model": model, "threshold_rule": rule,
                             "threshold": threshold, "partition": partition,
                             **{k: metrics[k] for k in TRADEOFF_COLUMNS}})
    return pd.DataFrame(rows)


def precision_recall_grid(scores: dict, y_val: np.ndarray) -> pd.DataFrame:
    rows = []
    for model, by_partition in scores.items():
        for threshold in GRID:
            m = evaluate_scores(y_val, by_partition["validation"], float(threshold))
            rows.append({"model": model, "threshold": float(threshold),
                         "precision": m["precision"], "recall": m["recall"],
                         "f1": m["f1"], "predicted_purchases": m["tp"] + m["fp"]})
    return pd.DataFrame(rows)


def _artifact_path(path: Path) -> str:
    """Repository-relative path, as the freeze manifest stores it (absolute if outside)."""
    path = path.resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def save_if_changed(model, path: Path, X_check, reference_scores: np.ndarray) -> bool:
    """Save a fitted model unless an identical one is already on disk.

    Keeps the committed bytes (and so the frozen hash) stable across reruns.
    Returns True when the file was (re)written.
    """
    if path.is_file() and np.array_equal(_scores(joblib.load(path), X_check),
                                         reference_scores):
        return False
    joblib.dump(model, path)
    return True


def _figure(path: Path, grid: pd.DataFrame, chosen: dict, names: dict) -> None:
    fig, axes = plt.subplots(1, len(names), figsize=(11, 4), sharey=True)
    for ax, (model, title) in zip(axes, names.items()):
        part = grid.loc[grid["model"].eq(model)]
        ax.plot(part["threshold"], part["precision"], color="#2a78d6", label="Precision")
        ax.plot(part["threshold"], part["recall"], color="#eb6834", label="Recall")
        ax.plot(part["threshold"], part["f1"], color="#3b3b3b", label="F1")
        ax.axvline(REFERENCE_THRESHOLD, color="#9a9a9a", linestyle=":", label="0.5 reference")
        ax.axvline(chosen[model], color="#3b3b3b", linestyle="--",
                   label=f"Frozen ({chosen[model]:.3f})")
        ax.set_title(title)
        ax.set_xlabel("Threshold (purchase if score ≥ threshold)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Validation value")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Precision/recall tradeoff on validation (PIP-23)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_selection(output_dir: str | Path = OUTPUT_DIR,
                  model_dir: str | Path = MODEL_DIR) -> dict:
    start = time.perf_counter()
    output_dir, model_dir = Path(output_dir), Path(model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    data, assignments, metadata = load_development_splits()
    the_split = split_id(DEFAULT_SPLIT_DIR)
    train_rows = np.sort(assignments.loc[assignments["partition"].eq("train"),
                                         "row_index"].to_numpy())
    val_rows = np.sort(assignments.loc[assignments["partition"].eq("validation"),
                                       "row_index"].to_numpy())
    folds = list(iter_training_cv(assignments))
    X_train, y_train = split_features_target(data.loc[train_rows], FULL)
    X_val, y_val_int = split_features_target(data.loc[val_rows], FULL)
    y_val = y_val_int.to_numpy().astype(bool)
    labels = {"oof_train": y_train.to_numpy().astype(bool), "validation": y_val}

    inputs_used = [TUNING_DIR / "shortlist.csv", TUNING_DIR / "predictions.csv",
                   TUNING_DIR / "cv_folds.csv", CALIBRATION_DIR / "comparison.csv"]
    shortlist = _published(inputs_used[0], the_split)
    pip14_predictions = _published(inputs_used[1], the_split)
    pip14_folds = _published(inputs_used[2], the_split)
    calibration = _published(inputs_used[3], the_split)

    recommended = shortlist.loc[shortlist["recommended"]].set_index("feature_set")
    candidates = {}
    for fs in (FULL, NO_PV):
        family, setting = recommended.loc[fs, "model"], recommended.loc[fs, "setting"]
        if family != "random_forest":
            raise ValueError(f"PIP-14 now recommends {family} for {fs}; review PIP-23.")
        candidates[f"{family}_{fs}"] = {"family": family, "feature_set": fs,
                                        "setting": setting}
    selected = f"random_forest_{SELECTED_FEATURE_SET}"
    counterpart = next(name for name in candidates if name != selected)

    chosen_cal = calibration.loc[calibration["selected"]]
    pip16_keeps_plain = {
        name: bool(((chosen_cal["model"] + "_" + chosen_cal["feature_set"]).eq(name)
                    & chosen_cal["weighting"].eq("unweighted")
                    & chosen_cal["calibration"].eq("none")
                    & chosen_cal["setting"].eq(c["setting"])).any())
        for name, c in candidates.items()}

    # Refit each forest on the training rows; its OOF scores use the frozen folds.
    scores, fitted, refit_match, oof_match, fold_ap = {}, {}, {}, {}, {}
    for name, c in candidates.items():
        pipeline = forest(c["setting"], c["feature_set"])
        # The pipeline selects its own inputs, so the 16-input model never sees PageValues.
        oof, ap_by_fold = oof_scores(pipeline, X_train, y_train, folds)
        model = clone(pipeline).fit(X_train, y_train)
        scores[name] = {"oof_train": oof, "validation": _scores(model, X_val)}
        fitted[name] = model
        published = pip14_predictions.loc[pip14_predictions["model"].eq(name)
                                          & pip14_predictions["threshold_rule"].eq(
                                              "reference_0.5")].sort_values("row_index")
        refit_match[name] = bool(
            np.array_equal(published["row_index"].to_numpy(), val_rows)
            and np.allclose(published["purchase_score"].to_numpy(),
                            scores[name]["validation"], rtol=0, atol=1e-12))
        pip14 = pip14_folds.loc[pip14_folds["model"].eq(c["family"])
                                & pip14_folds["feature_set"].eq(c["feature_set"])
                                & pip14_folds["setting"].eq(c["setting"])].sort_values("fold")
        oof_match[name] = bool(np.allclose(pip14["average_precision"].to_numpy(),
                                           ap_by_fold, rtol=0, atol=1e-12))
        fold_ap[name] = ap_by_fold

    thresholds = {name: {"reference_0.5": REFERENCE_THRESHOLD,
                         "validation_max_f1": select_f1_threshold(
                             y_val, scores[name]["validation"]),
                         "oof_max_f1": select_f1_threshold(
                             labels["oof_train"], scores[name]["oof_train"])}
                  for name in candidates}
    frozen_rule = "validation_max_f1"  # PIP-03 protocol rule
    tradeoff = threshold_tradeoff(scores, labels, thresholds)
    grid = precision_recall_grid(scores, y_val)

    # Comparators: the dummy baselines and the random baseline, fit on training labels.
    train_rate = float(labels["oof_train"].mean())
    baselines, baseline_scores = {}, {}
    for name, strategy in DUMMY_STRATEGIES.items():
        dummy = DummyClassifier(strategy=strategy, random_state=SEED).fit(X_train, y_train)
        baselines[name] = dummy
        baseline_scores[name] = _scores(dummy, X_val)
    baseline_scores[RANDOM_BASELINE] = random_baseline_scores(train_rate, len(y_val))
    random_spec = {
        "rule": "Score 1 (purchase) for each session independently with probability "
                "purchase_rate, else 0, drawn in source row order with "
                "numpy.random.default_rng(seed).random(n) < purchase_rate.",
        "purchase_rate": train_rate, "seed": SEED, "fit_partition": "train",
        "source": "same rule as src.tune_models.random_baseline (PIP-14)",
    }

    # Save every frozen model as a file (rewrite only if its scores changed).
    frozen = {
        selected: {"role": "selected", "feature_set": candidates[selected]["feature_set"],
                   "threshold": thresholds[selected][frozen_rule],
                   "threshold_rule": frozen_rule},
        counterpart: {"role": "feature-set counterpart without PageValues",
                      "feature_set": candidates[counterpart]["feature_set"],
                      "threshold": thresholds[counterpart][frozen_rule],
                      "threshold_rule": frozen_rule},
        **{name: {"role": "dummy baseline", "feature_set": "none",
                  "threshold": REFERENCE_THRESHOLD, "threshold_rule": "reference_0.5"}
           for name in DUMMY_STRATEGIES},
        RANDOM_BASELINE: {"role": "random baseline", "feature_set": "none",
                          "threshold": REFERENCE_THRESHOLD,
                          "threshold_rule": "reference_0.5"},
    }
    written, reloads = {}, {}
    for name, model in {**fitted, **baselines}.items():
        path = model_dir / f"{name}.joblib"
        reference = scores[name]["validation"] if name in fitted else baseline_scores[name]
        written[name] = save_if_changed(model, path, X_val, reference)
        reloads[name] = bool(np.array_equal(_scores(joblib.load(path), X_val), reference))
        frozen[name]["artifact"] = _artifact_path(path)
    spec_path = model_dir / f"{RANDOM_BASELINE}.json"
    spec_text = json.dumps(random_spec, indent=2) + "\n"
    written[RANDOM_BASELINE] = not spec_path.is_file() or spec_path.read_text() != spec_text
    if written[RANDOM_BASELINE]:
        spec_path.write_text(spec_text, encoding="utf-8")
    reloads[RANDOM_BASELINE] = bool(np.array_equal(random_baseline_scores(
        json.loads(spec_path.read_text())["purchase_rate"], len(y_val)),
        baseline_scores[RANDOM_BASELINE]))
    frozen[RANDOM_BASELINE]["artifact"] = _artifact_path(spec_path)
    for entry in frozen.values():
        entry["artifact_sha256"] = file_sha256(ROOT / entry["artifact"])

    # Validation results of every frozen model at its frozen threshold.
    all_val_scores = {**{n: scores[n]["validation"] for n in fitted}, **baseline_scores}
    frozen_rows = []
    for name, entry in frozen.items():
        m = evaluate_scores(y_val, all_val_scores[name], entry["threshold"])
        frozen_rows.append({"model": name, "role": entry["role"],
                            "feature_set": entry["feature_set"],
                            "threshold_rule": entry["threshold_rule"],
                            "threshold": entry["threshold"], "artifact": entry["artifact"],
                            "artifact_sha256": entry["artifact_sha256"],
                            **{k: m[k] for k in TRADEOFF_COLUMNS}})
    frozen_table = pd.DataFrame(frozen_rows)

    checks = {
        "selected_models_are_pip14_recommendations": set(candidates) == {
            f"random_forest_{FULL}", f"random_forest_{NO_PV}"},
        "pip16_kept_unweighted_without_calibrator": all(pip16_keeps_plain.values()),
        "refits_match_pip14_validation_scores": all(refit_match.values()),
        "oof_folds_match_pip14_cv_average_precision": all(oof_match.values()),
        "saved_models_reload_with_identical_scores": all(reloads.values()),
        "scored_rows_are_train_and_validation_only": bool(
            set(train_rows).isdisjoint(val_rows)
            and set(assignments["partition"]) == {"train", "validation"}),
        "frozen_thresholds_are_probabilities": all(
            0 <= e["threshold"] <= 1 for e in frozen.values()),
    }
    if not all(checks.values()):
        raise RuntimeError(f"PIP-23 checks failed: {checks}")

    run_config = {
        "task": "PIP-23 final model, feature set and threshold selection",
        "split_id": the_split, "seed": SEED,
        "source_sha256": metadata["source"]["sha256"],
        "fit_partition": "train", "threshold_partition": "validation",
        "selected_model": selected,
        "published_inputs_sha256": {p.relative_to(ROOT).as_posix(): file_sha256(p)
                                    for p in inputs_used},
        "code_sha256": {name: file_sha256(ROOT / "src" / name) for name in (
            "select_final.py", "evaluation.py", "feature_sets.py", "preprocessing.py",
            "split_data.py", "train_random_forest.py", "analyze_errors.py", "baselines.py")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "joblib": joblib.__version__},
    }
    run_id = config_id("final", run_config)
    keys = {"run_id": run_id, "split_id": the_split, "seed": SEED}

    decisions = {
        "family": {"choice": "random_forest", "settings": {
            n: c["setting"] for n, c in candidates.items()},
            "reason": "PIP-14 recommended the random forest for both feature sets; "
                      "XGBoost was within one SD of it (tied) and logistic regression "
                      "was clearly behind."},
        "feature_set": {"choice": SELECTED_FEATURE_SET, "counterpart": NO_PV,
                        "reason": "PIP-15: with PageValues the CV AP is about 0.75 vs 0.37 "
                                  "without it. Report the 17-input model as the main "
                                  "result and freeze the 16-input model next to it for "
                                  "use when PageValues cannot be supplied."},
        "weighting": {"choice": "unweighted",
                      "reason": "PIP-14/PIP-16: weighting gave no AP gain and "
                                "overestimated probabilities."},
        "calibration": {"choice": "none",
                        "reason": "PIP-16: calibration did not lower CV Brier beyond "
                                  "fold noise; isotonic lowered AP."},
        "threshold": {"rule": frozen_rule,
                      "values": {n: thresholds[n][frozen_rule] for n in candidates},
                      "reason": "PIP-03 protocol: maximize purchase F1 on validation, "
                                "ties to the larger threshold. 0.5 and the same rule on "
                                "OOF training scores are reported for comparison."},
        "comparators": [name for name in frozen if name != selected],
    }
    freeze_candidate = {
        "issue": "PIP-23", **keys, "selected_model": selected,
        "models": {n: {"artifact": e["artifact"], "feature_set": e["feature_set"],
                       "threshold": e["threshold"]} for n, e in frozen.items()},
    }
    results = {
        "run": {**keys, **run_config},
        "decisions": decisions,
        "thresholds": thresholds,
        "cv_fold_average_precision": fold_ap,
        "frozen_models": frozen,
        "checks": checks,
    }
    names = {selected: "Random forest, all 17 inputs",
             counterpart: "Random forest, without PageValues (16)"}

    _with_keys(tradeoff, keys).to_csv(output_dir / "threshold_tradeoff.csv", index=False)
    _with_keys(grid, keys).to_csv(output_dir / "precision_recall_grid.csv", index=False)
    _with_keys(frozen_table, keys).to_csv(output_dir / "frozen_models.csv", index=False)
    (output_dir / "freeze_candidate.json").write_text(
        json.dumps(freeze_candidate, indent=2) + "\n", encoding="utf-8")
    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _figure(output_dir / "threshold_tradeoff.png", grid,
            {n: thresholds[n][frozen_rule] for n in names}, names)
    run_log = {"run_id": run_id, "seconds": round(time.perf_counter() - start, 1),
               "artifacts_rewritten": written}
    (output_dir / "run_log.json").write_text(json.dumps(run_log, indent=2) + "\n",
                                             encoding="utf-8")
    return {"output_dir": output_dir, "run_id": run_id, "checks": checks,
            "frozen": frozen_table, "tradeoff": tradeoff, "decisions": decisions,
            "written": written}


def main() -> None:
    result = run_selection()
    pd.set_option("display.width", 200)
    print(f"Run {result['run_id']} -> {result['output_dir'].relative_to(ROOT)}")
    cols = ["model", "threshold", "average_precision", "precision", "recall", "f1",
            "tp", "fp", "fn"]
    print(result["frozen"][cols].to_string(index=False, float_format="{:.3f}".format))
    print(f"\nChecks: {json.dumps(result['checks'])}")
    print("Next: commit this, then `python -m src.holdout freeze` writes the manifest.")


if __name__ == "__main__":
    main()
