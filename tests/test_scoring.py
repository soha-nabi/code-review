"""Unit tests for the review-bench scoring engine."""

from __future__ import annotations

import pytest

from reviewbench.models import DiffSample, Finding, GroundTruth
from reviewbench.scoring import (
    compute_f1,
    evaluate_sample,
    normalize_file_path,
    score_reviewer,
)


def _buggy_sample(
    sample_id: str,
    *,
    file: str = "app/service.py",
    line: int = 20,
    bug_type: str = "sql_injection",
) -> DiffSample:
    return DiffSample(
        id=sample_id,
        title=f"Sample {sample_id}",
        language="python",
        diff="--- a/app/service.py\n+++ b/app/service.py\n",
        ground_truth=GroundTruth(
            file=file,
            line=line,
            bug_type=bug_type,
            severity="high",
        ),
    )


def _clean_sample(sample_id: str) -> DiffSample:
    return DiffSample(
        id=sample_id,
        title=f"Clean {sample_id}",
        language="python",
        diff="--- a/app/clean.py\n+++ b/app/clean.py\n",
        ground_truth=None,
    )


def test_normalize_file_path_strips_diff_prefixes_and_slashes() -> None:
    assert normalize_file_path("b/app/db/orders.py") == "app/db/orders.py"
    assert normalize_file_path("a\\app\\db\\orders.py") == "app/db/orders.py"
    assert normalize_file_path("./app/db/orders.py") == "app/db/orders.py"
    assert normalize_file_path("/app/db/orders.py") == "app/db/orders.py"


def test_normalize_file_path_strips_at_most_one_leading_prefix() -> None:
    assert normalize_file_path("a/b/foo.py") == "b/foo.py"
    assert normalize_file_path("b/a/foo.py") == "a/foo.py"
    assert normalize_file_path("./b/foo.py") == "b/foo.py"
    assert normalize_file_path("/b/foo.py") == "b/foo.py"


def test_evaluate_sample_exact_and_proximity_match() -> None:
    sample = _buggy_sample("s1", file="app/db/orders.py", line=21)
    findings = [
        Finding(file="b/app/db/orders.py", line=23, message="Nearby match"),
        Finding(file="app/db/orders.py", line=21, message="Exact match"),
    ]

    result = evaluate_sample(sample, findings, line_tolerance=3)
    assert result.true_positive is True
    assert result.false_negatives == 0
    # Picks the closest finding (distance 0) and counts extra finding as FP.
    assert result.line_distance == 0
    assert result.matched_finding == findings[1]
    assert result.false_positives == 1


def test_evaluate_sample_rejects_outside_tolerance_or_wrong_file() -> None:
    sample = _buggy_sample("s1", file="app/db/orders.py", line=21)
    findings = [
        Finding(file="app/db/orders.py", line=25, message="Too far away"),
        Finding(file="app/db/other.py", line=21, message="Wrong file"),
    ]

    result = evaluate_sample(sample, findings, line_tolerance=3)
    assert result.true_positive is False
    assert result.false_negatives == 1
    assert result.false_positives == 2
    assert result.matched_finding is None
    assert result.line_distance is None


def test_evaluate_sample_negative_tolerance_raises() -> None:
    with pytest.raises(ValueError, match="line_tolerance"):
        evaluate_sample(_clean_sample("c1"), [], line_tolerance=-1)


def test_evaluate_sample_clean_diff_counts_false_positives() -> None:
    clean = _clean_sample("c1")
    assert evaluate_sample(clean, []).false_positives == 0

    noisy = evaluate_sample(
        clean,
        [
            Finding(file="app/clean.py", line=3, message="False alarm 1"),
            Finding(file="app/clean.py", line=8, message="False alarm 2"),
        ],
    )
    assert noisy.is_clean is True
    assert noisy.true_positive is False
    assert noisy.false_negatives == 0
    assert noisy.false_positives == 2


def test_score_reviewer_metrics_and_bug_type_breakdown() -> None:
    samples = [
        _buggy_sample("s1", line=10, bug_type="sql_injection"),
        _buggy_sample("s2", line=20, bug_type="sql_injection"),
        _buggy_sample("s3", line=30, bug_type="off_by_one"),
        _clean_sample("c1"),
    ]
    findings_by_sample = {
        "s1": [Finding(file="app/service.py", line=11, message="SQLi")],  # TP (dist 1)
        "s2": [Finding(file="app/service.py", line=99, message="Wrong line")],  # FN + 1 FP
        "s3": [],  # FN
        "c1": [Finding(file="app/clean.py", line=5, message="Clean FP")],  # 1 clean FP
    }

    metrics = score_reviewer("test-bot", samples, findings_by_sample, line_tolerance=3)

    assert metrics.reviewer_name == "test-bot"
    assert metrics.total_buggy_samples == 3
    assert metrics.total_clean_samples == 1
    assert metrics.true_positives == 1
    assert metrics.false_negatives == 2
    assert metrics.false_positives == 2  # 1 on s2 + 1 on c1
    assert metrics.clean_diff_false_positives == 1
    assert metrics.precision == pytest.approx(1 / 3)
    assert metrics.recall == pytest.approx(1 / 3)
    assert metrics.f1 == pytest.approx(compute_f1(1 / 3, 1 / 3))

    assert metrics.by_bug_type["sql_injection"].total == 2
    assert metrics.by_bug_type["sql_injection"].true_positives == 1
    assert metrics.by_bug_type["sql_injection"].false_negatives == 1
    assert metrics.by_bug_type["sql_injection"].recall == pytest.approx(0.5)

    assert metrics.by_bug_type["off_by_one"].total == 1
    assert metrics.by_bug_type["off_by_one"].true_positives == 0
    assert metrics.by_bug_type["off_by_one"].false_negatives == 1
    assert metrics.by_bug_type["off_by_one"].recall == pytest.approx(0.0)


def test_score_reviewer_handles_zero_findings_without_division_error() -> None:
    samples = [_buggy_sample("s1"), _clean_sample("c1")]
    metrics = score_reviewer("silent-bot", samples, {})
    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1 == 0.0
    assert metrics.false_negatives == 1
    assert metrics.clean_diff_false_positives == 0


def test_score_reviewer_negative_tolerance_raises_even_with_empty_samples() -> None:
    with pytest.raises(ValueError, match="line_tolerance"):
        score_reviewer("bot", [], {}, line_tolerance=-1)
