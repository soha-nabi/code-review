"""Benchmark execution orchestration for review-bench."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reviewbench.cache import DEFAULT_CACHE_DIR, ResponseCache
from reviewbench.dataset import DEFAULT_DATA_DIR, load_dataset
from reviewbench.env import load_dotenv
from reviewbench.models import Finding, ReviewerMetrics
from reviewbench.report import (
    build_results_payload,
    write_markdown_report,
    write_results_json,
)
from reviewbench.reviewers import get_reviewer, list_reviewers
from reviewbench.reviewers.base import Reviewer, ReviewerConfigError, ReviewerError
from reviewbench.scoring import DEFAULT_LINE_TOLERANCE, score_reviewer

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results"


@dataclass(frozen=True, slots=True)
class BenchmarkRunResult:
    """Outputs and metadata produced by a benchmark run."""

    payload: dict[str, Any]
    results_json_path: Path
    report_md_path: Path


def run_benchmark(
    *,
    reviewer_names: Sequence[str] | None = None,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    cache_dir: Path | None = None,
    line_tolerance: int = DEFAULT_LINE_TOLERANCE,
    use_cache: bool = True,
    strict: bool = False,
    skip_unconfigured: bool = False,
) -> BenchmarkRunResult:
    """Execute selected reviewers over the dataset, score them, and write reports."""
    if line_tolerance < 0:
        raise ValueError("line_tolerance must be >= 0")

    load_dotenv()

    samples = load_dataset(data_dir if data_dir is not None else DEFAULT_DATA_DIR)
    explicit_selection = reviewer_names is not None
    if explicit_selection and len(reviewer_names) == 0:
        raise ValueError("reviewer_names cannot be empty; omit it to run all reviewers.")
    selected_names = (
        list(dict.fromkeys(reviewer_names)) if explicit_selection else list_reviewers()
    )

    cache = ResponseCache(
        cache_dir=cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR,
        enabled=use_cache,
    )

    active_reviewers: list[Reviewer] = []
    skipped_reviewers: dict[str, str] = {}

    for name in selected_names:
        try:
            active_reviewers.append(get_reviewer(name))
        except ReviewerConfigError as exc:
            if strict or (explicit_selection and not skip_unconfigured):
                raise
            skipped_reviewers[name] = str(exc)
            print(f"[skip] {name}: {exc}", file=sys.stderr)

    if not active_reviewers:
        raise ReviewerConfigError(
            "No configured reviewers could be initialized. "
            "Check your API keys or pass --reviewers rule_based."
        )

    metrics_list: list[ReviewerMetrics] = []
    for reviewer in active_reviewers:
        findings_by_sample: dict[str, list[Finding]] = {}
        failed_reason: str | None = None
        for sample in samples:
            try:
                findings_by_sample[sample.id] = cache.get_or_run(reviewer, sample.diff)
            except (ReviewerError, json.JSONDecodeError) as exc:
                if strict:
                    if isinstance(exc, json.JSONDecodeError):
                        raise ReviewerError(
                            f"Invalid JSON from {reviewer.name} on {sample.id}: {exc}"
                        ) from exc
                    raise
                failed_reason = f"Failed on {sample.id}: {exc}"
                print(
                    f"[skip] {reviewer.name}: {failed_reason}",
                    file=sys.stderr,
                )
                break

        if failed_reason is not None:
            skipped_reviewers[reviewer.name] = failed_reason
            continue

        metrics_list.append(
            score_reviewer(
                reviewer.name,
                samples,
                findings_by_sample,
                line_tolerance=line_tolerance,
            )
        )

    out_dir = output_dir if output_dir is not None else DEFAULT_OUTPUT_DIR
    buggy_count = sum(1 for sample in samples if not sample.is_clean)
    clean_count = len(samples) - buggy_count
    payload = build_results_payload(
        metrics_list,
        line_tolerance=line_tolerance,
        cache_hits=cache.hits,
        cache_misses=cache.misses,
        skipped_reviewers=skipped_reviewers,
        buggy_samples=buggy_count,
        clean_samples=clean_count,
    )
    results_json_path = write_results_json(payload, out_dir / "results.json")
    report_md_path = write_markdown_report(payload, out_dir / "report.md")

    return BenchmarkRunResult(
        payload=payload,
        results_json_path=results_json_path,
        report_md_path=report_md_path,
    )
