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


def test_cli_rejects_negative_tolerance_up_front(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def _fail_if_called(**_: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("run_benchmark should not be called for invalid --tolerance")

    monkeypatch.setattr("reviewbench.cli.run_benchmark", _fail_if_called)

    with pytest.raises(SystemExit) as exc_info:
        main(["run", "--tolerance", "-1"])

    assert exc_info.value.code == 2
    assert called is False


def test_render_markdown_report_shows_skipped_reviewers_when_leaderboard_empty() -> None:
    from reviewbench.report import build_results_payload, render_markdown_report

    payload = build_results_payload(
        [],
        line_tolerance=3,
        cache_hits=0,
        cache_misses=0,
        skipped_reviewers={"gemini": "GEMINI_API_KEY missing"},
    )
    report = render_markdown_report(payload)

    assert "## Skipped Reviewers" in report
    assert "`gemini`: GEMINI_API_KEY missing" in report
    assert "_No reviewers completed._" in report
    assert report.index("## Skipped Reviewers") < report.index("## Leaderboard")


def test_render_markdown_report_collects_samples_when_first_reviewer_empty() -> None:
    from reviewbench.models import ReviewerMetrics, SampleEvaluation
    from reviewbench.report import build_results_payload, render_markdown_report

    empty_first = ReviewerMetrics(
        reviewer_name="aaa_empty",
        total_buggy_samples=1,
        total_clean_samples=0,
        true_positives=0,
        false_positives=0,
        false_negatives=0,
        clean_diff_false_positives=0,
        precision=0.0,
        recall=0.0,
        f1=0.0,
        by_bug_type={},
        sample_evaluations=[],
    )
    populated_second = ReviewerMetrics(
        reviewer_name="zzz_populated",
        total_buggy_samples=1,
        total_clean_samples=0,
        true_positives=0,
        false_positives=0,
        false_negatives=1,
        clean_diff_false_positives=0,
        precision=0.0,
        recall=0.0,
        f1=0.0,
        by_bug_type={},
        sample_evaluations=[
            SampleEvaluation(
                sample_id="01-off-by-one",
                is_clean=False,
                bug_type="off_by_one",
                true_positive=False,
                false_negatives=1,
                false_positives=0,
                matched_finding=None,
                line_distance=None,
                findings=[],
            )
        ],
    )

    payload = build_results_payload(
        [empty_first, populated_second],
        line_tolerance=3,
        cache_hits=0,
        cache_misses=1,
    )
    report = render_markdown_report(payload)

    assert "## Sample-by-Sample Outcomes" in report
    assert "| `01-off-by-one` | - | Missed |" in report


def test_cli_rejects_blank_or_comma_only_reviewers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def _fail_if_called(**_: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("run_benchmark should not be called for empty --reviewers")

    monkeypatch.setattr("reviewbench.cli.run_benchmark", _fail_if_called)

    assert main(["run", "--reviewers", " , , "]) == 1
    assert called is False


def test_non_strict_failed_reviewer_is_marked_skipped_not_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reviewbench.models import Finding
    from reviewbench.reviewers.base import Reviewer, ReviewerError

    class _FailingReviewer(Reviewer):
        name = "failing_bot"

        def review(self, diff: str) -> list[Finding]:
            raise ReviewerError("API rate limit exceeded")

    from reviewbench.reviewers.rule_based import RuleBasedReviewer

    def fake_get_reviewer(name: str) -> Reviewer:
        if name == "failing_bot":
            return _FailingReviewer()
        return RuleBasedReviewer()

    monkeypatch.setattr("reviewbench.runner.get_reviewer", fake_get_reviewer)

    result = run_benchmark(
        reviewer_names=["failing_bot", "rule_based"],
        data_dir=DEFAULT_DATA_DIR,
        output_dir=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        strict=False,
    )

    leaderboard_names = [row["reviewer"] for row in result.payload["leaderboard"]]
    assert leaderboard_names == ["rule_based"]
    assert "failing_bot" in result.payload["skipped_reviewers"]
    assert "API rate limit exceeded" in result.payload["skipped_reviewers"]["failing_bot"]

    report_text = result.report_md_path.read_text(encoding="utf-8")
    assert "## Skipped Reviewers" in report_text
    assert "`failing_bot`" in report_text


def test_run_benchmark_rejects_empty_reviewer_list(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reviewer_names cannot be empty"):
        run_benchmark(
            reviewer_names=[],
            data_dir=DEFAULT_DATA_DIR,
            output_dir=tmp_path / "out",
            cache_dir=tmp_path / "cache",
        )


def test_run_benchmark_dedupes_repeated_reviewer_names(tmp_path: Path) -> None:
    result = run_benchmark(
        reviewer_names=["rule_based", "rule_based"],
        data_dir=DEFAULT_DATA_DIR,
        output_dir=tmp_path / "out",
        cache_dir=tmp_path / "cache",
    )
    assert [row["reviewer"] for row in result.payload["leaderboard"]] == ["rule_based"]
    assert result.payload["cache"]["misses"] == 13
    assert result.payload["cache"]["hits"] == 0


def test_non_strict_malformed_json_from_llm_is_marked_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from io import BytesIO

    class _FakeResponse:
        def read(self) -> bytes:
            return b"not-valid-json"

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *_: object) -> None:
            return None

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(
        "reviewbench.reviewers.llm_base.urllib.request.urlopen",
        lambda *args, **kwargs: _FakeResponse(),
    )

    result = run_benchmark(
        reviewer_names=["gemini", "rule_based"],
        data_dir=DEFAULT_DATA_DIR,
        output_dir=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        strict=False,
    )

    assert [row["reviewer"] for row in result.payload["leaderboard"]] == ["rule_based"]
    assert "gemini" in result.payload["skipped_reviewers"]
    assert "Invalid JSON" in result.payload["skipped_reviewers"]["gemini"]


def test_cli_skip_unconfigured_allows_missing_explicit_reviewer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("reviewbench.runner.load_dotenv", lambda: None)

    exit_code = main(
        [
            "run",
            "--reviewers",
            "rule_based",
            "groq",
            "--skip-unconfigured",
            "--output-dir",
            str(tmp_path / "out"),
            "--cache-dir",
            str(tmp_path / "cache"),
        ]
    )
    assert exit_code == 0
    payload = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert [row["reviewer"] for row in payload["leaderboard"]] == ["rule_based"]
    assert "groq" in payload["skipped_reviewers"]
