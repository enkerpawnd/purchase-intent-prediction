"""PIP-17: analyze validation errors and explain influential inputs.

Run from the repository root:  python -m src.analyze_errors

For the PIP-14 shortlisted models (random forest and XGBoost, each on all 17
inputs and on the 16 without PageValues):

1. Read their published validation scores (results/tuning/predictions.csv).
   PIP-16 kept every model unweighted with no calibrator, so these scores are
   the probabilities the app would show.
2. Count false positives and false negatives on validation by Month,
   VisitorType and PageValues = 0 vs > 0, at the 0.5 reference threshold and at
   the validation max-F1 threshold. Small or single-class groups are flagged,
   not ranked.
3. List the most confident errors (highest-scoring non-purchases, lowest-scoring
   purchases) with their raw inputs.
4. Global influence: reuse the PIP-15 permutation importance, which shuffles
   original inputs (so a one-hot field is shuffled as one input). Map every
   encoded column back to its original input.
5. Correlated inputs: refit the recommended random forest, check that it
   reproduces the PIP-14 validation scores exactly, and compare shuffling
   correlated pairs together with shuffling each member alone.
6. Write the display contract for the PIP-18 app.

Validation data only; the test partition is never loaded. XGBoost is not
imported: its validation scores and importance are read from earlier runs.
"""

import json
import platform
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/analyze_errors.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src import train_random_forest
from src.evaluation import (
    REFERENCE_THRESHOLD,
    ZERO_DIVISION,
    config_id,
    file_sha256,
    select_f1_threshold,
)
from src.feature_sets import BOOLEAN, FEATURE_SETS, NOMINAL_CATEGORICAL, NUMERIC
from src.preprocessing import make_model_pipeline, split_features_target
from src.split_data import (
    DEFAULT_SPLIT_DIR,
    ROOT,
    SEED,
    load_development_splits,
    split_id,
)

FULL, NO_PV = "all_17", "without_pagevalues_16"
FEATURE_SETS_USED = (FULL, NO_PV)
TUNING_DIR = ROOT / "results/tuning"
PV_ANALYSIS_DIR = ROOT / "results/pagevalues_analysis"
CALIBRATION_DIR = ROOT / "results/calibration"
OUTPUT_DIR = ROOT / "results/error_analysis"

# A group's metrics are "unstable" below these counts; they are reported with a
# flag and never ranked. Single-class groups have no AP or ROC-AUC at all.
MIN_SESSIONS = 50
MIN_PER_CLASS = 10
MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_ORDER = ["New_Visitor", "Returning_Visitor", "Other"]
EXAMPLES_PER_TYPE = 8
PERMUTATION_REPEATS = 20  # same as PIP-09/PIP-15
# Pairs with high training rank correlation (PIP-04): each page count with its
# duration (0.88-0.95) and the two analytics rates (0.60).
CORRELATED_GROUPS = {
    "Administrative + duration": ["Administrative", "Administrative_Duration"],
    "Informational + duration": ["Informational", "Informational_Duration"],
    "ProductRelated + duration": ["ProductRelated", "ProductRelated_Duration"],
    "BounceRates + ExitRates": ["BounceRates", "ExitRates"],
}
INK, MUTED = "#2b2b2b", "#8a8a85"
FAMILY_COLORS = {"random_forest": "#2a78d6", "xgboost": "#eb6834"}
FAMILY_NAMES = {"random_forest": "Random forest", "xgboost": "XGBoost"}
FEATURE_SET_NAMES = {FULL: "All 17 inputs", NO_PV: "Without PageValues (16)"}


def _published(path: Path, the_split: str) -> pd.DataFrame:
    """Read an earlier run's CSV; refuse it if it was made on another split."""
    frame = pd.read_csv(path)
    if set(frame["split_id"]) != {the_split}:
        raise ValueError(f"{path.relative_to(ROOT)} was not made on {the_split}.")
    return frame


def _with_keys(frame: pd.DataFrame, keys: dict) -> pd.DataFrame:
    frame = frame.copy()
    for offset, (column, value) in enumerate(keys.items()):
        frame.insert(offset, column, value)
    return frame


def parse_setting(text: str) -> dict:
    """Turn a PIP-14 setting label ("max_depth=none, max_features=0.5") into kwargs."""
    setting = {}
    for part in text.split(", "):
        key, value = part.split("=", 1)
        if value == "none":
            setting[key] = None
        elif value in ("sqrt", "log2", "balanced", "balanced_subsample"):
            setting[key] = value
        elif value.lstrip("-").isdigit():
            setting[key] = int(value)
        else:
            setting[key] = float(value)
    return setting


def stability(n: int, purchases: int) -> str:
    non_purchases = n - purchases
    if purchases == 0 or non_purchases == 0:
        return "single_class"
    if n < MIN_SESSIONS or min(purchases, non_purchases) < MIN_PER_CLASS:
        return "unstable"
    return "ok"


def group_metrics(y: np.ndarray, scores: np.ndarray, threshold: float,
                  total_fn: int, total_fp: int) -> dict:
    """Error counts and rates for one subgroup; AP/ROC-AUC only with both classes."""
    predicted = scores >= threshold
    tp = int((predicted & y).sum())
    fp = int((predicted & ~y).sum())
    fn = int((~predicted & y).sum())
    tn = int((~predicted & ~y).sum())
    n, purchases = int(len(y)), int(y.sum())
    flag = stability(n, purchases)
    both = flag != "single_class"
    return {
        "n": n,
        "purchases": purchases,
        "non_purchases": n - purchases,
        "purchase_rate": purchases / n if n else np.nan,
        "mean_score": float(scores.mean()) if n else np.nan,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else float(ZERO_DIVISION),
        "recall": tp / purchases if purchases else np.nan,
        "false_positive_rate": fp / (n - purchases) if n - purchases else np.nan,
        "share_of_all_fn": fn / total_fn if total_fn else np.nan,
        "share_of_all_fp": fp / total_fp if total_fp else np.nan,
        "average_precision": float(average_precision_score(y, scores)) if both else np.nan,
        "roc_auc": float(roc_auc_score(y, scores)) if both else np.nan,
        "stability": flag,
    }


def subgroup_table(frame: pd.DataFrame, models: list[str], thresholds: dict) -> pd.DataFrame:
    """One row per model, threshold rule, grouping and group, in a fixed order."""
    groupings = {
        "overall": (pd.Series("all", index=frame.index), ["all"]),
        "Month": (frame["Month"], [m for m in MONTH_ORDER if m in set(frame["Month"])]),
        "VisitorType": (frame["VisitorType"],
                        [v for v in VISITOR_ORDER if v in set(frame["VisitorType"])]),
        "PageValues": (np.where(frame["PageValues"].gt(0), "> 0", "= 0"), ["= 0", "> 0"]),
    }
    y = frame["Revenue"].to_numpy(dtype=bool)
    rows = []
    for model in models:
        scores = frame[f"score__{model}"].to_numpy()
        for rule, threshold in thresholds[model].items():
            predicted = scores >= threshold
            total_fn, total_fp = int((~predicted & y).sum()), int((predicted & ~y).sum())
            for grouping, (labels, order) in groupings.items():
                labels = np.asarray(labels)
                unexpected = set(labels) - set(order)
                if unexpected:
                    raise ValueError(f"Unexpected {grouping} levels: {sorted(unexpected)}")
                for group in order:
                    mask = labels == group
                    rows.append({"model": model, "threshold_rule": rule,
                                 "threshold": threshold, "grouping": grouping,
                                 "group": group,
                                 **group_metrics(y[mask], scores[mask], threshold,
                                                 total_fn, total_fp)})
    return pd.DataFrame(rows)


def error_examples(frame: pd.DataFrame, model: str, thresholds: dict) -> pd.DataFrame:
    """Most confident false positives and false negatives, with raw inputs."""
    score = frame[f"score__{model}"]
    y = frame["Revenue"].astype(bool)
    fp = frame.loc[~y].assign(_s=score[~y]).sort_values(["_s", "row_index"],
                                                        ascending=[False, True])
    fn = frame.loc[y].assign(_s=score[y]).sort_values(["_s", "row_index"])
    parts = []
    for kind, rows in (("false_positive", fp), ("false_negative", fn)):
        rows = rows.head(EXAMPLES_PER_TYPE).copy()
        rows.insert(0, "error_type", kind)
        rows.insert(1, "rank", np.arange(1, len(rows) + 1))
        parts.append(rows)
    out = pd.concat(parts, ignore_index=True)
    out = out.rename(columns={"_s": "purchase_score"})
    for rule, threshold in thresholds.items():
        predicted = out["purchase_score"] >= threshold
        out[f"wrong_at_{rule}"] = predicted != out["Revenue"].astype(bool)
    out.insert(0, "model", model)
    keep = ["model", "error_type", "rank", "row_index", "Revenue", "purchase_score",
            *[c for c in out.columns if c.startswith("wrong_at_")], *FEATURE_SETS[FULL]]
    return out[keep]


def encoded_feature_map(pipeline, feature_set: str) -> pd.DataFrame:
    """Map each encoded model column to the original input it came from."""
    rows = []
    for name in pipeline.named_steps["preprocess"].get_feature_names_out():
        block, column = name.split("__", 1)
        if block == "categorical":
            source = next(f for f in NOMINAL_CATEGORICAL if column.startswith(f"{f}_"))
            level = column[len(source) + 1:]
        else:
            source, level = column, ""
        rows.append({"feature_set": feature_set, "encoded_column": name,
                     "original_input": source, "category_level": level,
                     "block": block})
    return pd.DataFrame(rows)


def grouped_permutation(pipeline, X: pd.DataFrame, y: np.ndarray, groups: dict) -> pd.DataFrame:
    """Drop in validation AP when a column set is shuffled together (same row order)."""
    base = average_precision_score(y, _scores(pipeline, X))
    rng = np.random.default_rng(SEED)
    orders = [rng.permutation(len(X)) for _ in range(PERMUTATION_REPEATS)]
    rows = []
    for name, columns in groups.items():
        drops = []
        for order in orders:
            shuffled = X.copy()
            shuffled[columns] = X[columns].to_numpy()[order]
            drops.append(base - average_precision_score(y, _scores(pipeline, shuffled)))
        rows.append({"group": name, "columns": " + ".join(columns),
                     "ap_drop_mean": float(np.mean(drops)),
                     "ap_drop_sd": float(np.std(drops, ddof=1))})
    return pd.DataFrame(rows)


def _scores(pipeline, X) -> np.ndarray:
    return pipeline.predict_proba(X)[:, list(pipeline.classes_).index(1)]


def correlated_effects(pipeline, X: pd.DataFrame, y: np.ndarray, feature_set: str) -> pd.DataFrame:
    """Joint vs individual shuffling for each correlated pair that the model uses."""
    present = set(FEATURE_SETS[feature_set])
    groups = {k: v for k, v in CORRELATED_GROUPS.items() if set(v) <= present}
    singles = {c: [c] for cols in groups.values() for c in cols}
    joint = grouped_permutation(pipeline, X, y, groups)
    alone = grouped_permutation(pipeline, X, y, singles).set_index("group")
    rows = []
    for record in joint.itertuples(index=False):
        members = CORRELATED_GROUPS[record.group]
        individual = [alone.loc[c, "ap_drop_mean"] for c in members]
        rows.append({"feature_set": feature_set, "group": record.group,
                     "columns": record.columns,
                     "joint_ap_drop": record.ap_drop_mean,
                     "joint_ap_drop_sd": record.ap_drop_sd,
                     **{f"alone_{i + 1}": c for i, c in enumerate(members)},
                     **{f"alone_{i + 1}_ap_drop": d for i, d in enumerate(individual)},
                     "sum_alone_ap_drop": float(sum(individual)),
                     "joint_minus_sum": record.ap_drop_mean - float(sum(individual))})
    return pd.DataFrame(rows)


def training_support(X_train: pd.DataFrame) -> dict:
    """Ranges and category levels seen in training, for app warnings."""
    numeric = {c: {"min": float(X_train[c].min()), "p99": float(X_train[c].quantile(0.99)),
                   "max": float(X_train[c].max())} for c in NUMERIC}
    categories = {c: sorted(X_train[c].unique().tolist(), key=str) for c in NOMINAL_CATEGORICAL}
    return {"numeric": numeric, "categories": categories, "boolean": list(BOOLEAN)}


def display_contract(influence: pd.DataFrame, subgroups: pd.DataFrame,
                     support: dict, recommended: dict) -> dict:
    """What the PIP-18 app may show and how it must be labelled."""
    ordered = {}
    for fs in FEATURE_SETS_USED:
        model = recommended[fs]
        rows = influence.loc[influence["model"].eq(model)].sort_values("rank")
        ordered[fs] = {"model": model,
                       "inputs": [{"input": r.feature, "ap_drop": round(r.ap_drop_mean, 4),
                                   "ap_drop_sd": round(r.ap_drop_sd, 4)}
                                  for r in rows.itertuples()]}
    pv0 = subgroups.loc[subgroups["model"].eq(recommended[FULL])
                        & subgroups["threshold_rule"].eq("reference_0.5")
                        & subgroups["grouping"].eq("PageValues")
                        & subgroups["group"].eq("= 0")].iloc[0]
    return {
        "schema_version": 1,
        "issue": "PIP-17",
        "consumer": "PIP-18 Streamlit app",
        "probability": {
            "field": "purchase_probability",
            "source": "predict_proba of the saved unweighted pipeline; PIP-16 kept no "
                      "calibrator because calibration did not improve CV Brier",
            "label": "Estimated purchase probability",
            "caveat": "An estimate from a session summary on one website, not a "
                      "guarantee. Validation reliability is reported in PIP-16.",
        },
        "predicted_class": {
            "rule": "purchase when purchase_probability >= threshold",
            "threshold_source": "reports/freeze_manifest.json written by PIP-23; until "
                                "then show the 0.5 reference threshold and say so",
        },
        "influence": {
            "type": "global",
            "local_explanations_supported": False,
            "method": "Permutation importance on validation (PIP-15): mean drop in AP "
                      "over 20 shuffles of one original input, seed 42",
            "required_label": "Global influence: how much the model relies on each "
                              "input across all validation sessions. It does not "
                              "explain this particular prediction.",
            "forbidden_wording": ["because", "this session's top reasons",
                                  "drove this prediction", "contribution to this score"],
            "by_feature_set": ordered,
            "correlated_inputs_note": "Page counts and their durations, and BounceRates "
                                      "and ExitRates, carry overlapping information. "
                                      "Credit for them is split unreliably between "
                                      "members; show pairs together or add this note.",
        },
        "input_warnings": {
            "unseen_category": "A category level not seen in training gets no learned "
                               "effect (all-zero one-hot block); warn the user.",
            "outside_training_range": "Warn when a numeric input is above the training "
                                      "99th percentile; values are still accepted.",
            "pagevalues_zero": (
                f"With PageValues = 0 the recommended model flagged {int(pv0['tp'] + pv0['fp'])} "
                f"of {int(pv0['n'])} validation sessions at 0.5 and found "
                f"{int(pv0['tp'])} of {int(pv0['purchases'])} purchases. Show that "
                "purchases are rarely predicted in this case."),
            "pagevalues_availability": "PageValues comes from past transaction history; "
                                       "if it is unavailable, use the 16-input model, "
                                       "never a zero placeholder.",
            "training_support": support,
        },
        "scope_statement": "Trained and evaluated on session summaries from one website "
                           "over one year, with no timestamps or user IDs. Results do "
                           "not establish performance in later periods, on other sites, "
                           "or at an earlier point in a session.",
    }


def _figure(path: Path, influence: pd.DataFrame) -> None:
    style = {"figure.facecolor": "white", "savefig.facecolor": "white",
             "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
             "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
             "axes.spines.right": False}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(11, 6.2))
        for ax, fs in zip(axes, FEATURE_SETS_USED):
            sub = influence.loc[influence["inputs"].eq(fs)]
            order = (sub.groupby("feature")["ap_drop_mean"].mean()
                     .sort_values(ascending=True).index.tolist())
            positions = np.arange(len(order))
            limit = 0.08
            for offset, family in ((-0.2, "random_forest"), (0.2, "xgboost")):
                rows = sub.loc[sub["family"].eq(family)].set_index("feature").loc[order]
                values = rows["ap_drop_mean"].clip(upper=limit)
                ax.barh(positions + offset, values, height=0.38,
                        xerr=rows["ap_drop_sd"].where(rows["ap_drop_mean"] < limit, 0),
                        color=FAMILY_COLORS[family], ecolor=MUTED, capsize=0,
                        label=FAMILY_NAMES[family])
                for pos, value in zip(positions + offset, rows["ap_drop_mean"]):
                    if value >= limit:
                        ax.text(limit, pos, f" {value:.2f} (bar cut)", va="center",
                                fontsize=8)
            ax.axvline(0, color=MUTED, linewidth=0.8)
            ax.set_yticks(positions, order, fontsize=9)
            ax.set_xlim(-0.005, limit * 1.45)
            ax.set_xlabel("Drop in validation AP when the input is shuffled")
            ax.set_title(FEATURE_SET_NAMES[fs], fontsize=11)
        axes[0].legend(loc="lower right", frameon=False)
        fig.suptitle("Global influence of each original input (permutation importance, "
                     "PIP-15; not a per-session explanation)", fontsize=11)
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
        plt.close(fig)


def run_analysis(output_dir: str | Path = OUTPUT_DIR) -> dict:
    start = time.perf_counter()
    output_dir = Path(output_dir)
    data, assignments, metadata = load_development_splits()
    the_split = split_id(DEFAULT_SPLIT_DIR)
    train_rows = np.sort(assignments.loc[assignments["partition"].eq("train"),
                                         "row_index"].to_numpy())
    val_rows = np.sort(assignments.loc[assignments["partition"].eq("validation"),
                                       "row_index"].to_numpy())
    X_train, y_train = split_features_target(data.loc[train_rows], FULL)
    X_val, y_val_int = split_features_target(data.loc[val_rows], FULL)
    y_val = y_val_int.to_numpy().astype(bool)

    inputs_used = [TUNING_DIR / "shortlist.csv", TUNING_DIR / "predictions.csv",
                   PV_ANALYSIS_DIR / "permutation_importance.csv",
                   CALIBRATION_DIR / "comparison.csv"]
    shortlist = _published(inputs_used[0], the_split)
    shortlisted = shortlist.loc[shortlist["shortlisted"]]
    models = [f"{m}_{fs}" for fs in FEATURE_SETS_USED
              for m in shortlisted.loc[shortlisted["feature_set"].eq(fs), "model"]]
    recommended = {fs: f"{m}_{fs}" for m, fs in shortlisted.loc[
        shortlisted["recommended"], ["model", "feature_set"]].itertuples(index=False)}
    settings_by_model = {f"{m}_{fs}": s for m, fs, s in shortlisted[
        ["model", "feature_set", "setting"]].itertuples(index=False)}

    calibration = _published(inputs_used[3], the_split)
    chosen_cal = calibration.loc[calibration["selected"]]
    uncalibrated = all(
        ((chosen_cal["model"] + "_" + chosen_cal["feature_set"]).eq(key)
         & chosen_cal["weighting"].eq("unweighted")
         & chosen_cal["calibration"].eq("none")).any() for key in models)

    predictions = _published(inputs_used[1], the_split)
    frame = data.loc[val_rows].copy()
    frame.insert(0, "row_index", val_rows)
    rows_match, labels_match = {}, {}
    for model in models:
        published = predictions.loc[predictions["model"].eq(model)].sort_values("row_index")
        rows_match[model] = bool(np.array_equal(published["row_index"].to_numpy(), val_rows))
        labels_match[model] = bool(np.array_equal(published["y_true"].to_numpy(), y_val))
        frame[f"score__{model}"] = published["purchase_score"].to_numpy()

    thresholds = {m: {"reference_0.5": REFERENCE_THRESHOLD,
                      "validation_max_f1": select_f1_threshold(
                          y_val, frame[f"score__{m}"].to_numpy())} for m in models}
    subgroups = subgroup_table(frame, models, thresholds)
    full_models = [m for m in models if m.endswith(FULL)]
    examples = pd.concat([error_examples(frame, m, thresholds[m]) for m in full_models],
                         ignore_index=True)

    importance = _published(inputs_used[2], the_split)
    importance = importance.loc[
        (importance["model"] + "_" + importance["inputs"]).isin(models)].copy()
    importance = importance.rename(columns={"model": "family"})
    importance.insert(3, "model", importance["family"] + "_" + importance["inputs"])
    importance = importance.drop(columns=["run_id", "split_id", "seed"])
    # PIP-15 also shuffled inputs a model never sees (drop exactly 0, as a check);
    # keep only each model's own inputs and rank them again the same way.
    used = importance.apply(lambda r: r["feature"] in FEATURE_SETS[r["inputs"]], axis=1)
    if not importance.loc[~used, "ap_drop_mean"].eq(0).all():
        raise ValueError("An input outside a model's feature set changed its AP.")
    importance = importance.loc[used].sort_values(
        ["model", "ap_drop_mean", "feature"], ascending=[True, False, True])
    importance["rank"] = importance.groupby("model").cumcount() + 1
    importance = importance.sort_values(["inputs", "family", "rank"], ignore_index=True)

    # Refit the recommended forest (no XGBoost needed) for the correlated-input check.
    encoded, correlated, refit_match, ignores_pv = [], [], {}, {}
    for fs in FEATURE_SETS_USED:
        model = recommended[fs]
        if not model.startswith("random_forest"):
            raise ValueError(f"Expected a random forest recommendation, got {model}.")
        setting = parse_setting(settings_by_model[model])
        estimator = RandomForestClassifier(**{**train_random_forest.FIXED_PARAMS, **setting})
        pipeline = make_model_pipeline(estimator, fs, scale_numeric=False)
        pipeline.fit(X_train, y_train)
        scores = _scores(pipeline, X_val)
        refit_match[model] = bool(np.array_equal(scores, frame[f"score__{model}"].to_numpy()))
        if fs != FULL:
            ignores_pv[model] = bool(np.array_equal(
                _scores(pipeline, X_val.assign(PageValues=0.0)), scores))
        encoded.append(encoded_feature_map(pipeline, fs))
        correlated.append(correlated_effects(pipeline, X_val, y_val, fs).assign(model=model))
    encoded = pd.concat(encoded, ignore_index=True)
    correlated = pd.concat(correlated, ignore_index=True)
    correlated.insert(0, "model", correlated.pop("model"))

    support = training_support(X_train)
    contract = display_contract(importance, subgroups, support, recommended)

    overall = subgroups.loc[subgroups["grouping"].eq("overall")]
    groups_only = subgroups.loc[~subgroups["grouping"].eq("overall")]
    sums_ok = all(
        (groups_only.loc[(groups_only["model"].eq(m)) & groups_only["threshold_rule"].eq(r)
                         & groups_only["grouping"].eq(g), ["n", "purchases", "tp", "fp",
                                                           "fn", "tn"]].sum()
         == overall.loc[overall["model"].eq(m) & overall["threshold_rule"].eq(r),
                        ["n", "purchases", "tp", "fp", "fn", "tn"]].iloc[0]).all()
        for m in models for r in thresholds[m] for g in ("Month", "VisitorType", "PageValues"))
    checks = {
        # The development loader holds no test rows, so every scored row is validation.
        "scored_rows_are_validation_only": bool(
            set(assignments["partition"]) == {"train", "validation"}
            and all(rows_match.values())),
        "published_labels_match_source": all(labels_match.values()),
        "shortlisted_models_are_uncalibrated_unweighted": bool(uncalibrated),
        "refits_match_pip14_validation_scores": all(refit_match.values()),
        "models_without_pagevalues_ignore_it": all(ignores_pv.values()),
        "subgroups_sum_to_overall": bool(sums_ok),
        "single_class_groups_have_no_ap": bool(subgroups.loc[
            subgroups["stability"].eq("single_class"), "average_precision"].isna().all()),
        "every_encoded_column_mapped": bool(encoded["original_input"].isin(
            FEATURE_SETS[FULL]).all()),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"PIP-17 checks failed: {', '.join(failed)}")

    config = {
        "task": "PIP-17 error analysis and global influence",
        "models": models,
        "recommended": recommended,
        "settings": {m: settings_by_model[m] for m in models},
        "evaluation_partition": "validation",
        "threshold_rules": {m: thresholds[m] for m in models},
        "groupings": ["Month", "VisitorType", "PageValues = 0 vs > 0"],
        "stability_rule": {"min_sessions": MIN_SESSIONS, "min_per_class": MIN_PER_CLASS,
                           "single_class": "AP and ROC-AUC not defined"},
        "influence_method": "PIP-15 permutation importance (validation AP drop, 20 "
                            "repeats, seed 42) on original inputs",
        "correlated_check": {"model": "recommended random forest per feature set",
                             "groups": CORRELATED_GROUPS,
                             "n_repeats": PERMUTATION_REPEATS},
        "published_inputs_sha256": {str(p.relative_to(ROOT)): file_sha256(p)
                                    for p in inputs_used},
        "seed": SEED,
        "split_id": the_split,
        "source_sha256": metadata["source"]["sha256"],
        "code_sha256": {name: file_sha256(ROOT / "src" / name) for name in (
            "analyze_errors.py", "train_random_forest.py", "evaluation.py",
            "preprocessing.py", "feature_sets.py", "split_data.py")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "matplotlib": matplotlib.__version__},
    }
    run = {"run_id": config_id("errors", config), **config}
    keys = {"run_id": run["run_id"], "split_id": the_split, "seed": SEED}

    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {"subgroup_errors": subgroups, "error_examples": examples,
              "global_influence": importance, "correlated_inputs": correlated,
              "encoded_feature_map": encoded}
    for name, table in tables.items():
        _with_keys(table, keys).to_csv(output_dir / f"{name}.csv", index=False,
                                       lineterminator="\n")
    (output_dir / "display_contract.json").write_text(
        json.dumps({**keys, **contract}, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    (output_dir / "results.json").write_text(
        json.dumps({"run": run, "checks": checks}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    _figure(output_dir / "global_influence.png", importance)
    run_log = {"run_id": run["run_id"],
               "total_seconds": round(time.perf_counter() - start, 3),
               "machine": {"platform": platform.platform(), "processor": platform.machine()}}
    (output_dir / "run_log.json").write_text(json.dumps(run_log, indent=2) + "\n",
                                             encoding="utf-8")
    return {"run": run, "checks": checks, "run_log": run_log, "contract": contract,
            "output_dir": output_dir, **tables}


def main() -> None:
    result = run_analysis()
    sub = result["subgroup_errors"]
    view = sub.loc[sub["threshold_rule"].eq("reference_0.5"),
                   ["model", "grouping", "group", "n", "purchases", "tp", "fp", "fn",
                    "recall", "average_precision", "stability"]]
    print(f"Run {result['run']['run_id']}; validation only, test never loaded")
    print(view.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(result["correlated_inputs"][["model", "group", "joint_ap_drop",
                                       "sum_alone_ap_drop"]].to_string(index=False))
    print(f"Checks: {json.dumps(result['checks'])}")
    print(f"Runtime: {result['run_log']['total_seconds']} s")


if __name__ == "__main__":
    main()
