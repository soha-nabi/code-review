"""Tests for dataset loading and schema validation."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from reviewbench.dataset import (
    DEFAULT_DATA_DIR,
    DatasetValidationError,
    load_dataset,
    load_sample,
)


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_sample_buggy(tmp_path: Path) -> None:
    sample_path = _write_json(
        tmp_path / "01_bug.json",
        {
            "id": "bug-01",
            "title": "Off-by-one pagination",
            "language": "python",
            "diff": "--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n-x = 1\n+x = 2\n",
            "ground_truth": {
                "file": "app.py",
                "line": 2,
                "bug_type": "off_by_one",
                "severity": "medium",
                "description": "Includes an extra item.",
            },
        },
    )
    sample = load_sample(sample_path)
    assert sample.id == "bug-01"
    assert not sample.is_clean
    assert sample.ground_truth is not None
    assert sample.ground_truth.file == "app.py"
    assert sample.ground_truth.line == 2
    assert sample.ground_truth.bug_type == "off_by_one"
    assert sample.ground_truth.severity == "medium"


def test_load_sample_clean(tmp_path: Path) -> None:
    sample_path = _write_json(
        tmp_path / "11_clean.json",
        {
            "id": "clean-01",
            "title": "Clean helper",
            "language": "python",
            "diff": "--- a/util.py\n+++ b/util.py\n@@ -1 +1 @@\n-return a\n+return a + 1\n",
            "ground_truth": None,
        },
    )
    sample = load_sample(sample_path)
    assert sample.is_clean
    assert sample.ground_truth is None


@pytest.mark.parametrize(
    "bad_ground_truth",
    [
        {"file": "app.py", "line": 0, "bug_type": "sql_injection", "severity": "high"},
        {"file": "app.py", "line": True, "bug_type": "sql_injection", "severity": "high"},
        {"file": "app.py", "line": 5, "bug_type": "sql_injection", "severity": "urgent"},
        {"file": "", "line": 5, "bug_type": "sql_injection", "severity": "high"},
    ],
)
def test_load_sample_rejects_invalid_ground_truth(
    tmp_path: Path, bad_ground_truth: dict[str, object]
) -> None:
    sample_path = _write_json(
        tmp_path / "bad.json",
        {
            "id": "bad-01",
            "title": "Bad sample",
            "language": "python",
            "diff": "--- a/app.py\n+++ b/app.py\n",
            "ground_truth": bad_ground_truth,
        },
    )
    with pytest.raises(DatasetValidationError):
        load_sample(sample_path)


def test_load_dataset_rejects_duplicate_ids(tmp_path: Path) -> None:
    base = {
        "id": "dup-01",
        "title": "Sample",
        "language": "python",
        "diff": "--- a/a.py\n+++ b/a.py\n",
        "ground_truth": None,
    }
    _write_json(tmp_path / "01.json", base)
    _write_json(tmp_path / "02.json", base)
    with pytest.raises(DatasetValidationError, match="Duplicate sample id"):
        load_dataset(tmp_path)


def test_load_dataset_rejects_empty_dir(tmp_path: Path) -> None:
    with pytest.raises(DatasetValidationError, match="No JSON dataset files"):
        load_dataset(tmp_path)


_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def _extract_added_lines_by_file(diff: str) -> dict[str, dict[int, str]]:
    """Parse a unified diff into {file_path: {new_line_no: added_text}}."""
    added: dict[str, dict[int, str]] = {}
    current_file: str | None = None
    new_line = 0

    for raw_line in diff.splitlines():
        if raw_line.startswith("+++ b/"):
            current_file = raw_line[6:].strip()
            added.setdefault(current_file, {})
        elif raw_line.startswith("@@ "):
            match = _HUNK_RE.match(raw_line)
            if match:
                new_line = int(match.group(1))
        elif current_file is not None and new_line > 0:
            if raw_line.startswith("+") and not raw_line.startswith("+++"):
                added[current_file][new_line] = raw_line[1:]
                new_line += 1
            elif raw_line.startswith("-") and not raw_line.startswith("---"):
                continue
            else:
                new_line += 1
    return added


def test_default_dataset_counts_and_hunk_line_alignment() -> None:
    samples = load_dataset(DEFAULT_DATA_DIR)
    buggy = [s for s in samples if not s.is_clean]
    clean = [s for s in samples if s.is_clean]

    assert len(samples) == 13
    assert len(buggy) == 10
    assert len(clean) == 3

    for sample in buggy:
        assert sample.ground_truth is not None
        added = _extract_added_lines_by_file(sample.diff)
        assert sample.ground_truth.file in added, (
            f"{sample.id}: file {sample.ground_truth.file} not in diff"
        )
        assert sample.ground_truth.line in added[sample.ground_truth.file], (
            f"{sample.id}: line {sample.ground_truth.line} is not an added '+' line in diff; "
            f"available lines: {sorted(added[sample.ground_truth.file])}"
        )
