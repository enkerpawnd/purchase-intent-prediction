"""PIP-24: the only way to load the frozen test sessions.

The test partition stays locked until PIP-23 commits a freeze manifest that
records every final choice. ``load_test_partition`` refuses access unless that
manifest exists, its checksum is correct, and the data, split, code and saved
models on disk still match it. Only the PIP-19 final evaluation may call it.

This stops accidental test use. It cannot stop someone from deliberately
opening the raw CSV, so the rule in reports/evaluation_protocol.md still holds.
"""

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from src.evaluation import file_sha256
from src.split_data import (
    DEFAULT_DATA_PATH,
    DEFAULT_SPLIT_DIR,
    ROOT,
    _load_bundle,
    split_id,
)

FREEZE_MANIFEST_PATH = ROOT / "reports/freeze_manifest.json"
UNLOCKING_ISSUE = "PIP-19"
SCHEMA_VERSION = 1
# Code that defines the data, inputs and metrics; it must not change after the freeze.
FROZEN_CODE = ("evaluation.py", "feature_sets.py", "preprocessing.py", "split_data.py")
CONFIGURATION_KEYS = {
    "commit",
    "source_sha256",
    "split_id",
    "code_sha256",
    "selected_model",
    "models",
}
MODEL_KEYS = {"artifact", "artifact_sha256", "feature_set", "threshold"}


class HoldoutLockedError(PermissionError):
    """The test partition may not be loaded yet."""


def configuration_sha256(configuration: dict) -> str:
    payload = json.dumps(
        configuration, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _code_sha256() -> dict[str, str]:
    return {name: file_sha256(ROOT / "src" / name) for name in FROZEN_CODE}


def build_freeze_manifest(
    commit: str,
    selected_model: str,
    models: dict[str, dict],
    data_path: str | Path = DEFAULT_DATA_PATH,
    split_dir: str | Path = DEFAULT_SPLIT_DIR,
    root: str | Path = ROOT,
) -> dict:
    """Describe the frozen choices. PIP-23 writes the result as JSON.

    ``models`` maps every model that will be scored on test, including the
    baselines, to its ``artifact`` path (relative to the repository root),
    ``feature_set`` and ``threshold``. Hashes are computed here.
    """
    configuration = {
        "commit": commit,
        "source_sha256": file_sha256(data_path),
        "split_id": split_id(split_dir),
        "code_sha256": _code_sha256(),
        "selected_model": selected_model,
        "models": {
            name: {
                "artifact": model["artifact"],
                "artifact_sha256": file_sha256(Path(root) / model["artifact"]),
                "feature_set": model["feature_set"],
                "threshold": model["threshold"],
            }
            for name, model in models.items()
        },
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "configuration": configuration,
        "configuration_sha256": configuration_sha256(configuration),
    }


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise HoldoutLockedError(f"Test partition is locked: {reason}")


def _is_threshold(value: object) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1


def verify_freeze_manifest(
    manifest_path: str | Path = FREEZE_MANIFEST_PATH,
    data_path: str | Path = DEFAULT_DATA_PATH,
    split_dir: str | Path = DEFAULT_SPLIT_DIR,
    root: str | Path = ROOT,
) -> dict:
    """Return the frozen configuration, or raise HoldoutLockedError."""
    path = Path(manifest_path)
    _require(path.is_file(), f"no freeze manifest at {path} (PIP-23 writes it).")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise HoldoutLockedError(
            "Test partition is locked: the freeze manifest is not valid JSON."
        ) from exc
    _require(
        isinstance(manifest, dict)
        and set(manifest)
        == {"schema_version", "configuration", "configuration_sha256"}
        and manifest["schema_version"] == SCHEMA_VERSION,
        "the freeze manifest has an unexpected layout.",
    )
    configuration = manifest["configuration"]
    _require(
        isinstance(configuration, dict) and set(configuration) == CONFIGURATION_KEYS,
        "the frozen configuration is incomplete.",
    )
    try:
        checksum = configuration_sha256(configuration)
    except ValueError as exc:  # NaN or infinity
        raise HoldoutLockedError(
            "Test partition is locked: the frozen configuration has invalid numbers."
        ) from exc
    _require(
        manifest["configuration_sha256"] == checksum,
        "the manifest checksum does not match the frozen configuration.",
    )
    _require(
        isinstance(configuration["commit"], str)
        and re.fullmatch(r"[0-9a-f]{40}", configuration["commit"]) is not None,
        "the manifest needs the full hash of the frozen commit.",
    )
    _require(
        configuration["source_sha256"] == file_sha256(data_path),
        "the source CSV differs from the frozen one.",
    )
    _require(
        configuration["split_id"] == split_id(split_dir),
        "the split differs from the frozen one.",
    )
    _require(
        configuration["code_sha256"] == _code_sha256(),
        "data, preprocessing or metric code changed after the freeze.",
    )
    models = configuration["models"]
    _require(
        isinstance(models, dict)
        and isinstance(configuration["selected_model"], str)
        and configuration["selected_model"] in models,
        "the selected model is not among the frozen models.",
    )
    for name, model in models.items():
        _require(
            isinstance(model, dict) and set(model) == MODEL_KEYS,
            f"the frozen entry for {name} is incomplete.",
        )
        _require(
            _is_threshold(model["threshold"]),
            f"{name} needs a frozen threshold between 0 and 1.",
        )
        artifact = Path(root) / str(model["artifact"])
        _require(artifact.is_file(), f"the saved model for {name} is missing.")
        _require(
            model["artifact_sha256"] == file_sha256(artifact),
            f"the saved model for {name} differs from the frozen one.",
        )
    return configuration


def load_test_partition(
    issue: str,
    manifest_path: str | Path = FREEZE_MANIFEST_PATH,
    data_path: str | Path = DEFAULT_DATA_PATH,
    split_dir: str | Path = DEFAULT_SPLIT_DIR,
    root: str | Path = ROOT,
) -> tuple[pd.DataFrame, dict]:
    """Return test sessions (indexed by source row) and the frozen configuration.

    Callers state ``issue="PIP-19"``. Every lock check runs before any test row
    is read.
    """
    _require(issue == UNLOCKING_ISSUE, f"only {UNLOCKING_ISSUE} may unlock it.")
    configuration = verify_freeze_manifest(manifest_path, data_path, split_dir, root)
    data, assignments, _ = _load_bundle(data_path, split_dir)
    rows = assignments.loc[assignments["partition"].eq("test"), "row_index"]
    return data.loc[rows].copy(), configuration
