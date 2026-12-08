# check that the test partition stays locked without a valid freeze manifest

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.holdout import (
    FREEZE_MANIFEST_PATH,
    FROZEN_CODE,
    HoldoutLockedError,
    build_freeze_manifest,
    configuration_sha256,
    freeze,
    load_test_partition,
    verify_freeze_manifest,
)
from src.split_data import DEFAULT_DATA_PATH, DEFAULT_SPLIT_DIR, ROOT


class HoldoutLockTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest_path = self.root / "freeze_manifest.json"
        self.artifact = self.root / "model.joblib"
        self.artifact.write_bytes(b"frozen pipeline")
        self.manifest = build_freeze_manifest(
            commit="a" * 40,
            selected_model="logistic_regression",
            models={
                "logistic_regression": {
                    "artifact": "model.joblib",
                    "feature_set": "all_17",
                    "threshold": 0.6,
                }
            },
            root=self.root,
        )

    def write(self, manifest, resign=False):
        if resign:  # valid checksum over a wrong configuration
            manifest["configuration_sha256"] = configuration_sha256(
                manifest["configuration"]
            )
        self.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def load(self, issue="PIP-19", **paths):
        return load_test_partition(
            issue, manifest_path=self.manifest_path, root=self.root, **paths
        )

    def assert_locked(self, message, **kwargs):
        # A refusal must happen before any test row is read.
        with patch("src.holdout._load_bundle") as read_rows:
            with self.assertRaisesRegex(HoldoutLockedError, message):
                self.load(**kwargs)
            read_rows.assert_not_called()

    def test_valid_manifest_unlocks_exactly_the_test_rows(self):
        self.write(self.manifest)
        data, configuration = self.load()
        expected = pd.read_csv(DEFAULT_SPLIT_DIR / "test.csv")["row_index"]
        self.assertEqual(list(data.index), list(expected))
        self.assertEqual(int(data["Revenue"].sum()), 286)
        self.assertEqual(configuration, self.manifest["configuration"])

    def test_locked_without_a_manifest(self):
        self.assert_locked("no freeze manifest")

    def test_repository_default_is_locked_until_pip_23(self):
        if FREEZE_MANIFEST_PATH.exists():
            self.skipTest("PIP-23 has committed the freeze manifest.")
        with self.assertRaisesRegex(HoldoutLockedError, "no freeze manifest"):
            load_test_partition("PIP-19")

    def test_only_pip_19_may_unlock(self):
        self.write(self.manifest)
        for issue in ("PIP-09", "PIP-12", "PIP-23", "", None):
            with self.subTest(issue=issue):
                self.assert_locked("only PIP-19", issue=issue)

    def test_locked_when_manifest_is_not_readable_json(self):
        for text in ("", "not json", "[]", "{}", '{"schema_version": 1}'):
            with self.subTest(text=text):
                self.manifest_path.write_text(text, encoding="utf-8")
                self.assert_locked("not valid JSON|unexpected layout")

    def test_locked_when_configuration_is_edited_after_the_freeze(self):
        self.manifest["configuration"]["models"]["logistic_regression"][
            "threshold"
        ] = 0.4
        self.write(self.manifest)
        self.assert_locked("checksum does not match")

    def test_locked_when_a_recalculated_checksum_hides_wrong_values(self):
        for key, value, message in (
            ("commit", "abc123", "full hash"),
            ("source_sha256", "0" * 64, "source CSV"),
            ("split_id", "split-other", "split differs"),
            ("code_sha256", {}, "code changed"),
            ("selected_model", "other", "selected model"),
            ("models", {}, "selected model"),
        ):
            with self.subTest(key=key):
                manifest = json.loads(json.dumps(self.manifest))
                manifest["configuration"][key] = value
                self.write(manifest, resign=True)
                self.assert_locked(message)

    def test_locked_when_configuration_fields_are_missing(self):
        for key in self.manifest["configuration"]:
            with self.subTest(key=key):
                manifest = json.loads(json.dumps(self.manifest))
                del manifest["configuration"][key]
                self.write(manifest, resign=True)
                self.assert_locked("incomplete")

    def test_locked_when_threshold_is_not_a_probability(self):
        for value in (None, "0.5", True, -0.1, 1.1):
            with self.subTest(value=value):
                manifest = json.loads(json.dumps(self.manifest))
                manifest["configuration"]["models"]["logistic_regression"][
                    "threshold"
                ] = value
                self.write(manifest, resign=True)
                self.assert_locked("threshold")

    def test_locked_when_threshold_is_nan(self):
        self.manifest["configuration"]["models"]["logistic_regression"][
            "threshold"
        ] = float("nan")
        self.write(self.manifest)
        self.assert_locked("invalid numbers")

    def test_locked_when_the_saved_model_changes_or_disappears(self):
        self.write(self.manifest)
        self.artifact.write_bytes(b"retrained pipeline")
        self.assert_locked("differs from the frozen one")
        self.artifact.unlink()
        self.assert_locked("missing")

    def test_locked_when_source_data_changes(self):
        self.write(self.manifest)
        changed = self.root / "changed.csv"
        changed.write_bytes(DEFAULT_DATA_PATH.read_bytes() + b"\n")
        self.assert_locked("source CSV", data_path=changed)


class FreezeCommandTests(unittest.TestCase):
    """`python -m src.holdout freeze`, run in a scratch git repository."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "src").mkdir()
        for name in FROZEN_CODE:
            shutil.copy(ROOT / "src" / name, self.root / "src" / name)
        (self.root / "models").mkdir()
        self.artifact = self.root / "models/model.joblib"
        self.artifact.write_bytes(b"frozen pipeline")
        self.candidate = self.root / "freeze_candidate.json"
        self.candidate.write_text(json.dumps({
            "selected_model": "model",
            "models": {"model": {"artifact": "models/model.joblib",
                                 "feature_set": "all_17", "threshold": 0.33}},
        }), encoding="utf-8")
        self.manifest_path = self.root / "freeze_manifest.json"
        self.git("init", "-q")

    def git(self, *args):
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=self.root, check=True, capture_output=True, text=True).stdout.strip()

    def commit_all(self):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "freeze")

    def run_freeze(self):
        return freeze(self.candidate, self.manifest_path, root=self.root)

    def test_refuses_until_the_selection_is_committed(self):
        with self.assertRaisesRegex(SystemExit, "Commit"):
            self.run_freeze()
        self.assertFalse(self.manifest_path.exists())

    def test_refuses_when_a_frozen_file_changed_after_the_commit(self):
        self.commit_all()
        self.artifact.write_bytes(b"retrained pipeline")
        with self.assertRaisesRegex(SystemExit, "uncommitted"):
            self.run_freeze()
        self.assertFalse(self.manifest_path.exists())

    def test_writes_a_manifest_that_unlocks_for_the_committed_head(self):
        self.commit_all()
        manifest = self.run_freeze()
        configuration = manifest["configuration"]
        self.assertEqual(configuration["commit"], self.git("rev-parse", "HEAD"))
        self.assertEqual(configuration["selected_model"], "model")
        self.assertEqual(verify_freeze_manifest(self.manifest_path, root=self.root),
                         configuration)


if __name__ == "__main__":
    unittest.main()
