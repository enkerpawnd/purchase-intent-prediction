"""PIP-19: the one final evaluation of the frozen models on the test partition.

Run from the repository root:

    python -m src.evaluate_final --dry-run   # same code on validation; test stays locked
    python -m src.evaluate_final             # the one test run

The test partition opens only through ``load_test_partition("PIP-19")``, which
checks the PIP-23 freeze manifest first. Every model listed there is scored
exactly as frozen: the saved file, its input set and its threshold. Nothing is
refit, and no threshold or model choice is changed.

Outputs (results/final_test/): metrics with test counts, confusion matrices,
reliability bins, 95% intervals from a bootstrap that resamples duplicate
predictor groups, paired differences against the selected model, PR and
reliability figures, the app handoff (artifact, hash, threshold) and an
evaluation log. A second test run is refused unless ``--rerun-reason`` explains
it; the reason is kept in the log so any rerun is disclosed.
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/evaluate_final.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.evaluation import REFERENCE_THRESHOLD, confusion_long, evaluate_scores, file_sha256
from src.holdout import (
    FREEZE_MANIFEST_PATH,
    load_test_partition,
    verify_freeze_manifest,
)
from src.preprocessing import split_features_target
from src.split_data import ROOT, SEED, load_development_splits, predictor_groups
from src.train_logistic import reliability_table

ISSUE = "PIP-19"
OUTPUT_DIR = ROOT / "results/final_test"
DRY_RUN_DIR = ROOT / "results/final_test_dry_run"  # ignored; never committed
PIP23_FROZEN = ROOT / "results/final_selection/frozen_models.csv"
BOOTSTRAP_REPS = 2000
INTERVAL = (2.5, 97.5)
INTERVAL_METRICS = ("average_precision", "roc_auc", "brier", "precision", "recall", "f1")
METRIC_COLUMNS = ["n", "n_purchases", "prevalence", "average_precision", "roc_auc",
                  "brier", "accuracy", "precision", "recall", "f1",
                  "predicted_purchases", "tn", "fp", "fn", "tp"]
COLORS = {"random_forest_all_17": "#2a78d6",
          "random_forest_without_pagevalues_16": "#eb6834",
          "class_prior": "#9a9a9a", "majority_class": "#c9c9c9",
          "random_baseline": "#3b3b3b"}


def load_frozen_model(entry: dict, root: Path = ROOT):
    """Return a function that scores sessions with one frozen model file."""
    path = Path(root) / entry["artifact"]
    if path.suffix == ".json":  # random baseline rule (PIP-14), seeded draws in row order
        spec = json.loads(path.read_text(encoding="utf-8"))
        return lambda X: (np.random.default_rng(spec["seed"]).random(len(X))
                          < spec["purchase_rate"]).astype(float)
    model = joblib.load(path)
    purchase = list(model.classes_).index(1)
    return lambda X: model.predict_proba(X)[:, purchase]


def _point_metrics(y: np.ndarray, s: np.ndarray, threshold: float) -> dict:
    """The interval metrics only (faster than evaluate_scores inside the bootstrap)."""
    predicted = s >= threshold
    return {
        "average_precision": average_precision_score(y, s),
        "roc_auc": roc_auc_score(y, s),
        "brier": brier_score_loss(y, s),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
    }


def grouped_bootstrap(y: np.ndarray, scores: dict, thresholds: dict, groups: np.ndarray,
                      reference: str, reps: int = BOOTSTRAP_REPS,
                      seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """95% percentile intervals that resample whole duplicate groups.

    Sessions with identical inputs share a predictor group (as in the split), so
    a group is drawn as one unit. Every model is scored on the same draws, which
    gives paired intervals for the difference from ``reference``.
    """
    codes, group_index = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(group_index == g) for g in range(len(codes))]
    rng = np.random.default_rng(seed)
    draws = {name: {m: [] for m in INTERVAL_METRICS} for name in scores}
    for _ in range(reps):
        rows = np.concatenate([members[g] for g in rng.integers(0, len(codes), len(codes))])
        y_b = y[rows]
        if y_b.all() or not y_b.any():
            continue
        for name, s in scores.items():
            for metric, value in _point_metrics(y_b, s[rows], thresholds[name]).items():
                draws[name][metric].append(value)
    estimates = {name: _point_metrics(y, s, thresholds[name]) for name, s in scores.items()}
    interval_rows, paired_rows = [], []
    for name in scores:
        for metric in INTERVAL_METRICS:
            values = np.asarray(draws[name][metric])
            low, high = np.percentile(values, INTERVAL)
            interval_rows.append({"model": name, "metric": metric,
                                  "estimate": estimates[name][metric],
                                  "ci_low": low, "ci_high": high, "draws": len(values)})
            if name == reference:
                continue
            diff = np.asarray(draws[reference][metric]) - values
            low, high = np.percentile(diff, INTERVAL)
            paired_rows.append({"model": reference, "minus": name, "metric": metric,
                                "difference": estimates[reference][metric]
                                - estimates[name][metric],
                                "ci_low": low, "ci_high": high,
                                "share_of_draws_above_0": float((diff > 0).mean())})
    return pd.DataFrame(interval_rows), pd.DataFrame(paired_rows)


def _figure(path: Path, y: np.ndarray, scores: dict, reliability: pd.DataFrame,
            thresholds: dict, label: str) -> None:
    fig, (pr, rel) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, s in scores.items():
        if name == "majority_class":  # constant score; same curve as class_prior
            continue
        precision, recall, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s)
        pr.step(recall, precision, where="post", color=COLORS.get(name, "#000000"),
                label=f"{name} (AP {ap:.3f})")
        if name.startswith("random_forest"):
            predicted = s >= thresholds[name]
            pr.scatter(recall_score(y, predicted), precision_score(y, predicted, zero_division=0),
                       color=COLORS[name], edgecolor="black", zorder=3, s=40)
    pr.axhline(y.mean(), color="#9a9a9a", linestyle=":", linewidth=1)
    pr.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
           title=f"Precision-recall, {label} (dots: frozen thresholds)")
    pr.legend(fontsize=7, loc="lower left")
    rel.plot([0, 1], [0, 1], color="#9a9a9a", linestyle=":", linewidth=1)
    for name in ("random_forest_all_17", "random_forest_without_pagevalues_16"):
        bins = reliability.loc[reliability["model"].eq(name)].dropna(subset=["mean_predicted"])
        rel.plot(bins["mean_predicted"], bins["observed_rate"], marker="o",
                 color=COLORS[name], label=name)
        for _, b in bins.iterrows():
            rel.annotate(str(int(b["count"])), (b["mean_predicted"], b["observed_rate"]),
                         fontsize=6, xytext=(3, -8), textcoords="offset points",
                         color=COLORS[name])
    rel.set(xlabel="Mean predicted probability", ylabel="Observed purchase rate",
            xlim=(0, 1), ylim=(0, 1),
            title=f"Reliability, {label} (labels: bin counts)")
    rel.legend(fontsize=7, loc="upper left")
    for ax in (pr, rel):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _with_keys(frame: pd.DataFrame, keys: dict) -> pd.DataFrame:
    out = frame.copy()
    for position, (name, value) in enumerate(keys.items()):
        out.insert(position, name, value)
    return out


def run_final_evaluation(dry_run: bool = False, output_dir: str | Path | None = None,
                         rerun_reason: str | None = None,
                         reps: int = BOOTSTRAP_REPS) -> dict:
    start = time.perf_counter()
    partition = "validation" if dry_run else "test"
    output_dir = Path(output_dir or (DRY_RUN_DIR if dry_run else OUTPUT_DIR))
    log_path = output_dir / "evaluation_log.json"
    log = json.loads(log_path.read_text()) if log_path.is_file() else {"runs": []}
    if not dry_run and log["runs"] and not rerun_reason:
        raise SystemExit("The test partition was already evaluated (see "
                         f"{log_path}). Rerun only to fix a genuine bug, with "
                         "--rerun-reason explaining it; the reason is logged.")

    # Unlock (or, for a dry run, verify the same manifest without unlocking).
    if dry_run:
        configuration = verify_freeze_manifest()
        development, assignments, _ = load_development_splits()
        rows = assignments.loc[assignments["partition"].eq("validation"), "row_index"]
        data = development.loc[np.sort(rows.to_numpy())]
    else:
        data, configuration = load_test_partition(ISSUE)
        data = data.sort_index()  # source row order (the random baseline draws in it)
        development, _, _ = load_development_splits()
    manifest_sha = json.loads(FREEZE_MANIFEST_PATH.read_text())["configuration_sha256"]

    X, y_int = split_features_target(data, "all_17")
    y = y_int.to_numpy().astype(bool)
    groups = predictor_groups(data).to_numpy()
    models = configuration["models"]
    selected = configuration["selected_model"]
    thresholds = {name: float(entry["threshold"]) for name, entry in models.items()}
    scores = {name: load_frozen_model(entry)(X) for name, entry in models.items()}

    # Metrics at each frozen threshold; the forests also at the 0.5 reference.
    metric_rows, confusion_rows, reliability_frames = [], [], []
    for name, s in scores.items():
        rules = [("frozen", thresholds[name])]
        if name.startswith("random_forest") and thresholds[name] != REFERENCE_THRESHOLD:
            rules.append(("reference_0.5", REFERENCE_THRESHOLD))
        for rule, threshold in rules:
            m = evaluate_scores(y, s, threshold)
            role = "selected" if name == selected else "comparator"
            metric_rows.append({"model": name, "role": role, "partition": partition,
                                "threshold_rule": rule, "threshold": threshold,
                                **{k: m[k] for k in METRIC_COLUMNS}})
            confusion_rows += [{"model": name, "partition": partition,
                                "threshold_rule": rule, "threshold": threshold, **cell}
                               for cell in confusion_long(m)]
        reliability_frames.append(reliability_table(y, s).assign(model=name))
    metrics = pd.DataFrame(metric_rows)
    reliability = pd.concat(reliability_frames, ignore_index=True)
    reliability = reliability[["model"] + [c for c in reliability.columns if c != "model"]]
    intervals, paired = grouped_bootstrap(y, scores, thresholds, groups, selected, reps)

    duplicated = pd.Series(groups).value_counts()
    checks = {
        "manifest_verified_before_reading_rows": True,  # load/verify raise otherwise
        "artifacts_match_manifest_hashes": all(
            file_sha256(ROOT / e["artifact"]) == e["artifact_sha256"] for e in models.values()),
        "evaluated_rows_disjoint_from_development": dry_run or set(data.index).isdisjoint(
            development.index),
        "every_frozen_model_scored_at_its_frozen_threshold": set(
            metrics.loc[metrics["threshold_rule"].eq("frozen"), "model"]) == set(models),
        "scores_are_probabilities": all(((s >= 0) & (s <= 1)).all() for s in scores.values()),
        "intervals_used_most_draws": bool((intervals["draws"] >= 0.99 * reps).all()),
    }
    if dry_run:  # the same code must reproduce PIP-23's frozen validation results
        pip23 = pd.read_csv(PIP23_FROZEN).set_index("model")
        frozen = metrics.loc[metrics["threshold_rule"].eq("frozen")].set_index("model")
        checks["dry_run_reproduces_pip23_validation"] = all(
            np.isclose(frozen.loc[n, k], pip23.loc[n, k], rtol=0, atol=1e-12)
            for n in models for k in ("average_precision", "precision", "recall", "f1",
                                      "tp", "fp", "fn", "tn"))
    if not all(checks.values()):
        raise RuntimeError(f"PIP-19 checks failed: {checks}")

    keys = {"run_id": f"final-test-{manifest_sha[:12]}" if not dry_run
            else f"final-dryrun-{manifest_sha[:12]}",
            "split_id": configuration["split_id"], "seed": SEED}
    predictions = pd.DataFrame({"row_index": data.index.to_numpy(), "y_true": y,
                                "predictor_group": groups})
    for name, s in scores.items():
        predictions[f"score__{name}"] = s
        predictions[f"predicted__{name}"] = s >= thresholds[name]

    selected_entry = models[selected]
    handoff = {
        "issue": ISSUE, "for": "PIP-18 Streamlit app",
        "selected_model": selected,
        "artifact": selected_entry["artifact"],
        "artifact_sha256": selected_entry["artifact_sha256"],
        "feature_set": selected_entry["feature_set"],
        "threshold": selected_entry["threshold"],
        "fallback_without_pagevalues": {k: models[n][k] for n in models
                                        if n != selected and n.startswith("random_forest")
                                        for k in ("artifact", "artifact_sha256",
                                                  "feature_set", "threshold")},
        "freeze_manifest_sha256": manifest_sha,
        "frozen_commit": configuration["commit"],
        "rule": "Load these exact files with joblib and predict purchase when "
                "predict_proba >= threshold. Do not refit, recalibrate or change the "
                "threshold; check the artifact hash at startup.",
    }
    test_summary = {
        "partition": partition, "sessions": int(len(y)), "purchases": int(y.sum()),
        "purchase_rate": float(y.mean()),
        "predictor_groups": int(len(duplicated)),
        "groups_with_duplicates": int((duplicated > 1).sum()),
        "sessions_in_duplicate_groups": int(duplicated[duplicated > 1].sum()),
    }
    results = {
        "run": {**keys, "issue": ISSUE, "partition": partition,
                "freeze_manifest_sha256": manifest_sha,
                "frozen_commit": configuration["commit"],
                "selected_model": selected, "thresholds": thresholds,
                "bootstrap": {"reps": reps, "seed": SEED, "unit": "predictor group",
                              "interval": "95% percentile"},
                "code_sha256": {"evaluate_final.py": file_sha256(Path(__file__))},
                "versions": {"python": platform.python_version(),
                             "numpy": np.__version__, "pandas": pd.__version__,
                             "scikit-learn": sklearn.__version__,
                             "joblib": joblib.__version__}},
        "counts": test_summary,
        "metrics": metrics.to_dict(orient="records"),
        "checks": checks,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _with_keys(metrics, keys).to_csv(output_dir / "metrics.csv", index=False)
    _with_keys(pd.DataFrame(confusion_rows), keys).to_csv(
        output_dir / "confusion_matrices.csv", index=False)
    _with_keys(reliability, keys).to_csv(output_dir / "reliability.csv", index=False)
    _with_keys(intervals, keys).to_csv(output_dir / "intervals.csv", index=False)
    _with_keys(paired, keys).to_csv(output_dir / "paired_differences.csv", index=False)
    _with_keys(predictions, keys).to_csv(output_dir / "predictions.csv", index=False)
    (output_dir / "app_handoff.json").write_text(json.dumps(handoff, indent=2) + "\n",
                                                 encoding="utf-8")
    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _figure(output_dir / "final_test.png", y, scores, reliability, thresholds,
            "validation (dry run)" if dry_run else "test")
    log["runs"].append({
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "partition": partition, "git_head": _git_head(),
        "freeze_manifest_sha256": manifest_sha,
        "rerun_reason": rerun_reason, "seconds": round(time.perf_counter() - start, 1),
    })
    log_path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    return {"output_dir": output_dir, "metrics": metrics, "intervals": intervals,
            "paired": paired, "checks": checks, "counts": test_summary,
            "handoff": handoff}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="run the same evaluation on validation; test stays locked")
    parser.add_argument("--rerun-reason",
                        help="required to evaluate test again (genuine bug fix only)")
    args = parser.parse_args()
    result = run_final_evaluation(dry_run=args.dry_run, rerun_reason=args.rerun_reason)
    pd.set_option("display.width", 200)
    cols = ["model", "threshold_rule", "threshold", "average_precision", "roc_auc",
            "brier", "precision", "recall", "f1", "tp", "fp", "fn", "tn"]
    print(f"{result['counts']} -> {result['output_dir'].relative_to(ROOT)}")
    print(result["metrics"][cols].to_string(index=False, float_format="{:.3f}".format))
    print(f"\nChecks: {json.dumps(result['checks'])}")


if __name__ == "__main__":
    main()
