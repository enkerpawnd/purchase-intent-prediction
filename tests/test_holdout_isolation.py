# check that development code has no route to the test partition

import ast
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.baselines import run_baselines
from src.check_preprocessing import verify_pipelines
from src.explore_training_data import load_training_data
from src.split_data import DEFAULT_SPLIT_DIR, ROOT, load_development_splits
from src.train_logistic import train_and_evaluate

# Modules that may use the complete split. Do not add to this list.
SPLIT_INTERNALS = {"split_data.py", "holdout.py"}
# Modules that may unlock the test partition: the lock and the PIP-19 evaluation.
TEST_USERS = {"holdout.py", "evaluate_final.py"}
# load_data.py only prints the raw CSV for setup checks; nothing may import it.
RAW_CSV_READERS = {"split_data.py", "load_data.py"}

PRIVATE_NAMES = {
    "_load_bundle",
    "_read_assignments",
    "_read_source",
    "generate_assignments",
}


def imported_names(tree):
    """Every module part and name that a module imports."""
    for node in ast.walk(tree):
        if isinstance(node, ast.alias):
            yield from node.name.split(".")
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield from node.module.split(".")


def used_names(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            yield node.id
        elif isinstance(node, ast.Attribute):
            yield node.attr


def code_strings(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value


def violations(filename, source):
    tree = ast.parse(source)
    imports = set(imported_names(tree))
    names = imports | set(used_names(tree))
    text = " ".join(code_strings(tree))
    found = []
    if filename not in SPLIT_INTERNALS and names & PRIVATE_NAMES:
        found.append("uses the complete split")
    if filename != "split_data.py" and "test.csv" in text:
        found.append("names test.csv")
    # Only an imported "holdout" counts; CV loops use it as a variable name.
    if filename not in TEST_USERS and (
        "holdout" in imports or "load_test_partition" in names
    ):
        found.append("uses the test loader")
    if filename not in RAW_CSV_READERS and (
        "online_shoppers_intention" in text or "load_data" in names
    ):
        found.append("reads the raw CSV")
    return found


class SourceScanTests(unittest.TestCase):
    def test_no_source_module_bypasses_the_lock(self):
        modules = sorted((ROOT / "src").rglob("*.py"))
        self.assertGreater(len(modules), 5)
        for path in modules:
            with self.subTest(path.name):
                self.assertEqual(violations(path.name, path.read_text("utf-8")), [])

    def test_no_notebook_names_the_test_manifest_or_loader(self):
        for path in sorted((ROOT / "notebooks").rglob("*.ipynb")):
            text = path.read_text("utf-8")
            for name in ("test.csv", "load_test_partition", *PRIVATE_NAMES):
                with self.subTest(path.name, name=name):
                    self.assertNotIn(name, text)

    def test_scan_detects_each_kind_of_bypass(self):
        for code, expected in (
            ("from src.split_data import _load_bundle", "complete split"),
            ("import src.split_data as s\ns._load_bundle()", "complete split"),
            ("p = 'data/processed/splits/test.csv'", "test.csv"),
            ("from src.holdout import load_test_partition", "test loader"),
            ("import src.holdout", "test loader"),
            ("from src import holdout", "test loader"),
            ("from src.load_data import load_data", "raw CSV"),
            ("p = 'data/raw/online_shoppers_intention.csv'", "raw CSV"),
        ):
            with self.subTest(code):
                self.assertIn(expected, " ".join(violations("train_new.py", code)))


class RuntimeTests(unittest.TestCase):
    def test_development_runs_never_parse_the_test_manifest(self):
        read_csv = pd.read_csv

        def guarded(source, *args, **kwargs):
            if Path(str(source)).name == "test.csv":
                raise AssertionError("Development code read the test manifest.")
            return read_csv(source, *args, **kwargs)

        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            with patch("pandas.read_csv", guarded):
                # The guard itself must work before its silence means anything.
                with self.assertRaisesRegex(AssertionError, "test manifest"):
                    pd.read_csv(DEFAULT_SPLIT_DIR / "test.csv")
                data, _, _ = load_development_splits()
                load_training_data()
                verify_pipelines(out / "smoke")
                run_baselines(output_dir=out / "baselines")
                train_and_evaluate(
                    output_dir=out / "logistic", model_path=out / "model.joblib"
                )
        test_rows = pd.read_csv(DEFAULT_SPLIT_DIR / "test.csv")["row_index"]
        self.assertFalse(set(data.index) & set(test_rows))


if __name__ == "__main__":
    unittest.main()
