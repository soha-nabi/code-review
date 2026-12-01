"""Integration tests for CLI runner, caching reruns, and report generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reviewbench.cli import main
from reviewbench.dataset import DEFAULT_DATA_DIR
from reviewbench.runner import run_benchmark


def test_run_benchmark_writes_json_and_markdown_and_reuses_cache(tmp_path: Path) -> None:
    out_dir = tmp_path / "results"
    cache_dir = tmp_path / "cache"

    first = run_benchmark(
        reviewer_names=["rule_based"],
        data_dir=DEFAULT_DATA_DIR,
        output_dir=out_dir,
        cache_dir=cache_dir,
        line_tolerance=3,
        use_cache=True,
    )

    assert first.results_json_path.is_file()
    assert first.report_md_path.is_file()
    assert first.payload["cache"]["misses"] == 13
    assert first.payload["cache"]["hits"] == 0

    report_text = first.report_md_path.read_text(encoding="utf-8")
    assert "## Leaderboard" in report_text
    assert "## Recall by Bug Type" in report_text
    assert "## Sample-by-Sample Outcomes" in report_text
    assert "`rule_based`" in report_text

    parsed_json = json.loads(first.results_json_path.read_text(encoding="utf-8"))
    assert parsed_json["config"]["buggy_samples"] == 10
    assert parsed_json["config"]["clean_samples"] == 3
    assert parsed_json["leaderboard"][0]["clean_diff_false_positives"] == 0

    # Second run must serve all 13 samples from disk cache ($0).
    second = run_benchmark(
        reviewer_names=["rule_based"],
        data_dir=DEFAULT_DATA_DIR,
        output_dir=out_dir,
        cache_dir=cache_dir,
        line_tolerance=3,
        use_cache=True,
    )
    assert second.payload["cache"]["hits"] == 13
    assert second.payload["cache"]["misses"] == 0


def test_cli_run_and_list_reviewers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["list-reviewers"]) == 0
    listed = capsys.readouterr().out
    assert "rule_based" in listed
    assert "gemini" in listed
    assert "groq" in listed

    exit_code = main(
        [
            "run",
            "--reviewers",
            "rule_based",
            "--output-dir",
            str(tmp_path / "out"),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "review-bench Leaderboard" in stdout
    assert (tmp_path / "out" / "results.json").is_file()
    assert (tmp_path / "out" / "report.md").is_file()


def test_cli_explicit_unconfigured_reviewer_returns_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("reviewbench.runner.load_dotenv", lambda: None)
    exit_code = main(
        [
            "run",
            "--reviewers",
            "groq",
            "--output-dir",
            str(tmp_path / "out"),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    assert exit_code == 1
