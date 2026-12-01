"""Core typed data models for review-bench."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Severity = Literal["low", "medium", "high", "critical"]
VALID_SEVERITIES: frozenset[str] = frozenset({"low", "medium", "high", "critical"})


@dataclass(frozen=True, slots=True)
class GroundTruth:
    """Known injected bug metadata for a benchmark pull-request diff."""

    file: str
    line: int
    bug_type: str
    severity: Severity
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DiffSample:
    """A single benchmark case: a PR diff plus optional ground-truth bug."""

    id: str
    title: str
    language: str
    diff: str
    ground_truth: GroundTruth | None = None

    @property
    def is_clean(self) -> bool:
        """Return True when this diff has no injected bug (used for FP measurement)."""
        return self.ground_truth is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "language": self.language,
            "diff": self.diff,
            "ground_truth": self.ground_truth.to_dict() if self.ground_truth else None,
        }


@dataclass(frozen=True, slots=True)
class Finding:
    """A single code review issue reported by a Reviewer."""

    file: str
    line: int
    message: str
    severity: str | None = None
    rule_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "file": self.file,
            "line": self.line,
            "message": self.message,
        }
        if self.severity is not None:
            data["severity"] = self.severity
        if self.rule_id is not None:
            data["rule_id"] = self.rule_id
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Finding:
        return cls(
            file=str(data["file"]),
            line=int(data["line"]),
            message=str(data["message"]),
            severity=str(data["severity"]) if data.get("severity") is not None else None,
            rule_id=str(data["rule_id"]) if data.get("rule_id") is not None else None,
        )


@dataclass(frozen=True, slots=True)
class SampleEvaluation:
    """Scoring result for one reviewer on one DiffSample."""

    sample_id: str
    is_clean: bool
    bug_type: str | None
    true_positive: bool
    false_negatives: int
    false_positives: int
    matched_finding: Finding | None
    line_distance: int | None
    findings: list[Finding] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "is_clean": self.is_clean,
            "bug_type": self.bug_type,
            "true_positive": self.true_positive,
            "false_negatives": self.false_negatives,
            "false_positives": self.false_positives,
            "matched_finding": (
                self.matched_finding.to_dict() if self.matched_finding else None
            ),
            "line_distance": self.line_distance,
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True, slots=True)
class BugTypeMetrics:
    """Detection breakdown for a single bug category."""

    bug_type: str
    total: int
    true_positives: int
    false_negatives: int
    recall: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ReviewerMetrics:
    """Aggregate benchmark metrics for a single reviewer across all samples."""

    reviewer_name: str
    total_buggy_samples: int
    total_clean_samples: int
    true_positives: int
    false_positives: int
    false_negatives: int
    clean_diff_false_positives: int
    precision: float
    recall: float
    f1: float
    by_bug_type: dict[str, BugTypeMetrics]
    sample_evaluations: list[SampleEvaluation]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reviewer_name": self.reviewer_name,
            "total_buggy_samples": self.total_buggy_samples,
            "total_clean_samples": self.total_clean_samples,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "clean_diff_false_positives": self.clean_diff_false_positives,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "by_bug_type": {k: v.to_dict() for k, v in self.by_bug_type.items()},
            "sample_evaluations": [e.to_dict() for e in self.sample_evaluations],
        }
