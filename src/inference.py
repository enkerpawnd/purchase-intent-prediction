"""PIP-18: the stable inference interface behind the demo app.

The app calls only this module. It loads a frozen PIP-19 pipeline unchanged,
checks the file against the recorded hash before unpickling it, validates raw
sessions with row-level messages, and scores them with ``predict_proba >=
threshold``. Nothing is refit, recalibrated or re-thresholded here.

Swapping the model means editing ``results/final_test/app_handoff.json``; the
app and this interface stay the same.
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.evaluation import file_sha256
from src.feature_sets import (
    ALL_17,
    BOOLEAN,
    CODE_CATEGORICAL,
    FEATURE_SETS,
    NUMERIC,
    PAGE_COUNTS,
)
from src.preprocessing import TARGET
from src.split_data import ROOT

HANDOFF_PATH = ROOT / "results/final_test/app_handoff.json"
MANIFEST_PATH = ROOT / "reports/freeze_manifest.json"
CONTRACT_PATH = ROOT / "results/error_analysis/display_contract.json"

FRACTIONS = ("BounceRates", "ExitRates", "SpecialDay")
TEXT_CATEGORICAL = ("Month", "VisitorType")
MAX_MESSAGES = 50
OUTPUT_COLUMNS = ["purchase_probability", "predicted_class", "threshold", "model",
                  "feature_set"]


class ModelIntegrityError(RuntimeError):
    """The model file or its handoff record does not match the frozen release."""


@dataclass(frozen=True)
class ModelSpec:
    name: str
    artifact: str
    sha256: str
    feature_set: str
    threshold: float
    role: str  # "selected" or "fallback without PageValues"

    @property
    def inputs(self) -> list[str]:
        return list(FEATURE_SETS[self.feature_set])


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    inputs: pd.DataFrame | None = None  # typed model inputs when there are no errors
    passthrough: pd.DataFrame | None = None  # extra columns kept for the download
    error_count: int = 0

    @property
    def passthrough_columns(self) -> list[str]:
        return [] if self.passthrough is None else list(self.passthrough.columns)

    @property
    def ok(self) -> bool:
        return not self.errors


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def model_specs(handoff_path: Path = HANDOFF_PATH,
                manifest_path: Path = MANIFEST_PATH) -> dict[str, ModelSpec]:
    """The selected model and its no-PageValues fallback, as PIP-19 handed them off.

    Each entry must agree with the PIP-23 freeze manifest, so the app cannot
    drift from what was tested.
    """
    handoff = _read_json(handoff_path)
    frozen = _read_json(manifest_path)["configuration"]["models"]
    fallback = handoff["fallback_without_pagevalues"]
    entries = [
        (handoff["selected_model"], handoff, "selected"),
        (Path(fallback["artifact"]).stem, fallback, "fallback without PageValues"),
    ]
    specs = {}
    for name, entry, role in entries:
        spec = ModelSpec(name, entry["artifact"], entry["artifact_sha256"],
                         entry["feature_set"], float(entry["threshold"]), role)
        record = frozen.get(name)
        if record is None or (record["artifact"], record["artifact_sha256"],
                              record["feature_set"], float(record["threshold"])) != (
                spec.artifact, spec.sha256, spec.feature_set, spec.threshold):
            raise ModelIntegrityError(
                f"The app handoff for {name} does not match reports/freeze_manifest.json.")
        specs[name] = spec
    return specs


def display_contract(path: Path = CONTRACT_PATH) -> dict:
    return _read_json(path)


class PurchaseModel:
    """A frozen pipeline plus the rules for validating and scoring raw sessions."""

    def __init__(self, spec: ModelSpec, pipeline, contract: dict):
        self.spec = spec
        self.pipeline = pipeline
        self.contract = contract
        self.support = contract["input_warnings"]["training_support"]
        self._purchase = list(pipeline.classes_).index(1)
        self.categories = self._learned_categories()

    @classmethod
    def load(cls, name: str | None = None, root: Path = ROOT,
             handoff_path: Path = HANDOFF_PATH, manifest_path: Path = MANIFEST_PATH,
             contract_path: Path = CONTRACT_PATH) -> "PurchaseModel":
        specs = model_specs(handoff_path, manifest_path)
        name = name or next(n for n, s in specs.items() if s.role == "selected")
        if name not in specs:
            raise ValueError(f"Unknown model {name!r}; choose from {list(specs)}.")
        spec = specs[name]
        path = Path(root) / spec.artifact
        if not path.is_file():
            raise ModelIntegrityError(f"Model file {spec.artifact} is missing.")
        # Check the bytes before unpickling: never load a file that was not tested.
        if file_sha256(path) != spec.sha256:
            raise ModelIntegrityError(
                f"{spec.artifact} does not match the SHA-256 recorded by PIP-19; "
                "refusing to load it.")
        return cls(spec, joblib.load(path), display_contract(contract_path))

    @property
    def inputs(self) -> list[str]:
        return self.spec.inputs

    def _learned_categories(self) -> dict[str, list]:
        """Category levels the fitted one-hot encoder learned from training rows."""
        columns = self.pipeline.named_steps["preprocess"].named_steps["columns"]
        encoder = columns.named_transformers_["categorical"]
        names = columns.transformers_[1][2]
        learned = {}
        for col, levels in zip(names, encoder.categories_):
            if col in CODE_CATEGORICAL:
                learned[col] = sorted(int(v) for v in levels)
            else:
                learned[col] = sorted(str(v) for v in levels)
        return learned

    # ----------------------------------------------------------------- validation

    def validate(self, data: pd.DataFrame) -> ValidationReport:
        """Check columns, types, categories and ranges; report every problem.

        Accepts a feature-only frame (Revenue is never needed). Values may be
        typed or text, as read from a CSV. Row numbers in messages count data
        rows from 1, as a spreadsheet shows them below the header.
        """
        report = ValidationReport()
        if not isinstance(data, pd.DataFrame) or data.empty:
            report.errors.append("Supply at least one session.")
            return report
        columns = [str(c).strip() for c in data.columns]
        if len(set(columns)) != len(columns):
            duplicates = sorted({c for c in columns if columns.count(c) > 1})
            report.errors.append(f"Duplicate column names: {', '.join(duplicates)}.")
            return report
        data = data.set_axis(columns, axis=1).reset_index(drop=True)

        if TARGET in columns:
            report.notes.append("Revenue is the outcome being predicted, so it was "
                                "ignored. It is never needed.")
        missing = [c for c in self.inputs if c not in columns]
        if missing:
            report.errors.append(
                f"Missing required column(s): {', '.join(missing)}. This model needs "
                f"exactly these inputs: {', '.join(self.inputs)}.")
        if "PageValues" in columns and "PageValues" not in self.inputs:
            report.notes.append("PageValues was ignored: this model does not use it.")
        extra = [c for c in columns if c not in ALL_17 and c != TARGET]
        if extra:
            report.notes.append(f"Column(s) not used by the model, kept in the "
                                f"download: {', '.join(extra)}.")
        if missing:
            return report

        parsed = {}
        found: list[tuple[int, int, str]] = []
        for position, col in enumerate(self.inputs):
            column_problems: list[str] = []
            values = []
            for row, value in enumerate(data[col]):
                before = len(column_problems)
                values.append(self._parse(col, value, row + 1, column_problems))
                found += [(row, position, m) for m in column_problems[before:]]
            parsed[col] = values
        problems = [message for *_, message in sorted(found)]  # row order, then column
        report.error_count = len(problems)
        report.errors.extend(problems[:MAX_MESSAGES])
        if len(problems) > MAX_MESSAGES:
            report.errors.append(f"…and {len(problems) - MAX_MESSAGES} more problems.")
        if problems:
            return report

        inputs = pd.DataFrame(parsed, columns=self.inputs)
        report.warnings.extend(self._range_warnings(inputs))
        report.inputs = inputs
        report.passthrough = data.loc[:, extra] if extra else None
        return report

    def _parse(self, col: str, value, row: int, problems: list[str]):
        where = f"Row {row}, {col}"
        text = "" if value is None else str(value).strip()
        if text == "" or text.lower() in ("nan", "none", "na", "n/a", "null"):
            problems.append(f"{where}: value is missing. Blanks are never filled in.")
            return None

        if col in BOOLEAN:
            lowered = text.lower()
            if lowered in ("true", "1", "1.0"):
                return True
            if lowered in ("false", "0", "0.0"):
                return False
            problems.append(f"{where}: {text!r} is not true/false (or 1/0).")
            return None

        if col in TEXT_CATEGORICAL:
            allowed = self.categories[col]
            if text not in allowed:
                hint = " (Jan and Apr never occur in the training data)" if col == "Month" else ""
                problems.append(f"{where}: {text!r} was not seen in training{hint}. "
                                f"Use one of: {', '.join(allowed)}.")
                return None
            return text

        try:
            number = float(text)
        except ValueError:
            problems.append(f"{where}: {text!r} is not a number.")
            return None
        if not math.isfinite(number):
            problems.append(f"{where}: {text!r} is not a finite number.")
            return None
        if number < 0:
            problems.append(f"{where}: {text} is negative; it must be 0 or more.")
            return None
        if (col in PAGE_COUNTS or col in CODE_CATEGORICAL) and number != math.floor(number):
            problems.append(f"{where}: {text} must be a whole number.")
            return None
        if col in FRACTIONS and number > 1:
            problems.append(f"{where}: {text} must be a fraction between 0 and 1.")
            return None
        if col in CODE_CATEGORICAL:
            allowed = self.categories[col]
            if int(number) not in allowed:
                problems.append(f"{where}: code {int(number)} was not seen in training. "
                                f"Use one of: {', '.join(map(str, allowed))}.")
                return None
            return int(number)
        assert col in NUMERIC
        return number

    def _range_warnings(self, inputs: pd.DataFrame) -> list[str]:
        warnings = []
        numeric = self.support["numeric"]
        for col in self.inputs:
            if col not in numeric:
                continue
            p99 = numeric[col]["p99"]
            above = inputs[col].to_numpy(dtype=float) > p99
            if above.any():
                rows = ", ".join(str(i + 1) for i in np.flatnonzero(above)[:10])
                more = "…" if above.sum() > 10 else ""
                warnings.append(
                    f"{col} is above the training 99th percentile ({p99:g}) in "
                    f"{int(above.sum())} row(s) ({rows}{more}). These are still scored, "
                    "but the model saw few sessions like them.")
        return warnings

    # ----------------------------------------------------------------- scoring

    def score(self, inputs: pd.DataFrame) -> np.ndarray:
        """Purchase probabilities for already-validated inputs (predict_proba)."""
        return self.pipeline.predict_proba(inputs.loc[:, self.inputs])[:, self._purchase]

    def predict(self, data: pd.DataFrame) -> tuple[pd.DataFrame | None, ValidationReport]:
        """Validate, then score. Returns (predictions or None, report).

        Predictions keep any extra input columns, then add OUTPUT_COLUMNS.
        """
        report = self.validate(data)
        if not report.ok:
            return None, report
        assert report.inputs is not None
        probability = self.score(report.inputs)
        predicted = probability >= self.spec.threshold
        result = report.inputs.copy()
        if report.passthrough is not None:
            result = pd.concat([report.passthrough, result], axis=1)
        result["purchase_probability"] = probability
        result["predicted_class"] = np.where(predicted, "purchase", "no purchase")
        result["threshold"] = self.spec.threshold
        result["model"] = self.spec.name
        result["feature_set"] = self.spec.feature_set
        return result, report

    def global_influence(self) -> pd.DataFrame:
        """PIP-17 permutation importance for this model's feature set (global only)."""
        entry = self.contract["influence"]["by_feature_set"][self.spec.feature_set]
        if entry["model"] != self.spec.name:
            raise ModelIntegrityError(
                f"PIP-17 influence for {self.spec.feature_set} describes {entry['model']}, "
                f"not {self.spec.name}.")
        return pd.DataFrame(entry["inputs"])


def read_session_csv(source) -> pd.DataFrame:
    """Read a CSV as text so validation, not pandas, decides every type."""
    return pd.read_csv(source, dtype=str, keep_default_na=False, skipinitialspace=True)
