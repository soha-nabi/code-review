"""Scoring engine matching reviewer findings against dataset ground truth."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

from reviewbench.models import (
    BugTypeMetrics,
    DiffSample,
    Finding,
    ReviewerMetrics,
    SampleEvaluation,
)

DEFAULT_LINE_TOLERANCE = 3


def normalize_file_path(path: str) -> str:
    """Normalize diff file paths across OS separators and a single leading prefix."""
    cleaned = path.strip().replace("\\", "/")
    for prefix in ("a/", "b/", "./"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    return cleaned.lstrip("/")


def compute_f1(precision: float, recall: float) -> float:
    """Compute harmonic mean F1 score, returning 0.0 when both are zero."""
    if precision + recall == 0.0:
        return 0.0
    return (2.0 * precision * recall) / (precision + recall)


def evaluate_sample(
    sample: DiffSample,
    findings: Sequence[Finding],
    *,
    line_tolerance: int = DEFAULT_LINE_TOLERANCE,
) -> SampleEvaluation:
    """Score one reviewer's findings on a single DiffSample."""
    if line_tolerance < 0:
        raise ValueError("line_tolerance must be >= 0")

    finding_list = list(findings)
    if sample.ground_truth is None:
        return SampleEvaluation(
            sample_id=sample.id,
            is_clean=True,
            bug_type=None,
            true_positive=False,
            false_negatives=0,
            false_positives=len(finding_list),
            matched_finding=None,
            line_distance=None,
            findings=finding_list,
        )

    gt = sample.ground_truth
    gt_file = normalize_file_path(gt.file)

    best_idx: int | None = None
    best_distance: int | None = None
    for idx, finding in enumerate(finding_list):
        if normalize_file_path(finding.file) != gt_file:
            continue
        distance = abs(finding.line - gt.line)
        if distance <= line_tolerance and (best_distance is None or distance < best_distance):
            best_idx = idx
            best_distance = distance

    if best_idx is not None:
        matched_finding = finding_list[best_idx]
        return SampleEvaluation(
            sample_id=sample.id,
            is_clean=False,
            bug_type=gt.bug_type,
            true_positive=True,
            false_negatives=0,
            false_positives=len(finding_list) - 1,
            matched_finding=matched_finding,
            line_distance=best_distance,
            findings=finding_list,
        )

    return SampleEvaluation(
        sample_id=sample.id,
        is_clean=False,
        bug_type=gt.bug_type,
        true_positive=False,
        false_negatives=1,
        false_positives=len(finding_list),
        matched_finding=None,
        line_distance=None,
        findings=finding_list,
    )


def score_reviewer(
    reviewer_name: str,
    samples: Sequence[DiffSample],
    findings_by_sample: Mapping[str, Sequence[Finding]],
    *,
    line_tolerance: int = DEFAULT_LINE_TOLERANCE,
) -> ReviewerMetrics:
    """Aggregate precision, recall, F1, clean-diff FPs, and bug-type breakdown."""
    if line_tolerance < 0:
        raise ValueError("line_tolerance must be >= 0")

    evaluations: list[SampleEvaluation] = []
    bug_type_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [total, tp]

    total_buggy = 0
    total_clean = 0
    tp = 0
    fp = 0
    fn = 0
    clean_fp = 0

    for sample in samples:
        sample_findings = findings_by_sample.get(sample.id, ())
        evaluation = evaluate_sample(
            sample,
            sample_findings,
            line_tolerance=line_tolerance,
        )
        evaluations.append(evaluation)

        if sample.is_clean:
            total_clean += 1
            clean_fp += evaluation.false_positives
        else:
            total_buggy += 1
            assert sample.ground_truth is not None
            bucket = bug_type_counts[sample.ground_truth.bug_type]
            bucket[0] += 1
            if evaluation.true_positive:
                tp += 1
                bucket[1] += 1
            else:
                fn += 1

        fp += evaluation.false_positives

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = compute_f1(precision, recall)

    by_bug_type = {
        bug_type: BugTypeMetrics(
            bug_type=bug_type,
            total=counts[0],
            true_positives=counts[1],
            false_negatives=counts[0] - counts[1],
            recall=(counts[1] / counts[0]) if counts[0] > 0 else 0.0,
        )
        for bug_type, counts in sorted(bug_type_counts.items())
    }

    return ReviewerMetrics(
        reviewer_name=reviewer_name,
        total_buggy_samples=total_buggy,
        total_clean_samples=total_clean,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        clean_diff_false_positives=clean_fp,
        precision=precision,
        recall=recall,
        f1=f1,
        by_bug_type=by_bug_type,
        sample_evaluations=evaluations,
    )
