"""JSON and Markdown leaderboard report generation for review-bench."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from reviewbench.models import ReviewerMetrics


def rank_metrics(metrics: Sequence[ReviewerMetrics]) -> list[ReviewerMetrics]:
    """Sort reviewers by F1 desc, precision desc, clean-diff FPs asc, then name."""
    return sorted(
        metrics,
        key=lambda m: (
            -round(m.f1, 6),
            -round(m.precision, 6),
            m.clean_diff_false_positives,
            m.reviewer_name,
        ),
    )


def build_results_payload(
    metrics: Sequence[ReviewerMetrics],
    *,
    line_tolerance: int,
    cache_hits: int,
    cache_misses: int,
    skipped_reviewers: dict[str, str] | None = None,
    buggy_samples: int | None = None,
    clean_samples: int | None = None,
) -> dict[str, Any]:
    """Build serializable results dictionary for results.json and report.md."""
    ranked = rank_metrics(metrics)
    total_buggy = (
        buggy_samples
        if buggy_samples is not None
        else (ranked[0].total_buggy_samples if ranked else 0)
    )
    total_clean = (
        clean_samples
        if clean_samples is not None
        else (ranked[0].total_clean_samples if ranked else 0)
    )

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "config": {
            "line_tolerance": line_tolerance,
            "total_samples": total_buggy + total_clean,
            "buggy_samples": total_buggy,
            "clean_samples": total_clean,
        },
        "cache": {
            "hits": cache_hits,
            "misses": cache_misses,
        },
        "skipped_reviewers": skipped_reviewers or {},
        "leaderboard": [
            {
                "rank": idx,
                "reviewer": m.reviewer_name,
                "f1": round(m.f1, 4),
                "precision": round(m.precision, 4),
                "recall": round(m.recall, 4),
                "true_positives": m.true_positives,
                "false_positives": m.false_positives,
                "false_negatives": m.false_negatives,
                "clean_diff_false_positives": m.clean_diff_false_positives,
            }
            for idx, m in enumerate(ranked, start=1)
        ],
        "reviewers": [m.to_dict() for m in ranked],
    }


def write_results_json(payload: dict[str, Any], output_path: Path) -> Path:
    """Write benchmark results JSON to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render a human-readable Markdown report with leaderboard and breakdowns."""
    config = payload["config"]
    cache = payload["cache"]
    leaderboard = payload["leaderboard"]
    reviewers = payload["reviewers"]
    skipped = payload.get("skipped_reviewers", {})

    lines: list[str] = [
        "# review-bench Benchmark Report",
        "",
        f"- **Generated (UTC):** `{payload['generated_at']}`",
        (
            f"- **Dataset:** {config['total_samples']} diffs "
            f"({config['buggy_samples']} buggy, {config['clean_samples']} clean)"
        ),
        f"- **Line matching tolerance:** `±{config['line_tolerance']}` lines",
        f"- **Cache stats:** {cache['hits']} hits, {cache['misses']} misses",
        "",
    ]

    if skipped:
        lines.extend(["## Skipped Reviewers", ""])
        for name, reason in sorted(skipped.items()):
            lines.append(f"- `{name}`: {reason}")
        lines.append("")

    lines.extend(["## Leaderboard", ""])

    if not leaderboard:
        lines.append("_No reviewers completed._")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| Rank | Reviewer | F1 | Precision | Recall | TP | FP | FN | Clean-Diff FPs |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in leaderboard:
        lines.append(
            f"| {row['rank']} | `{row['reviewer']}` | "
            f"{_fmt_pct(row['f1'])} | {_fmt_pct(row['precision'])} | {_fmt_pct(row['recall'])} | "
            f"{row['true_positives']} | {row['false_positives']} | "
            f"{row['false_negatives']} | {row['clean_diff_false_positives']} |"
        )

    # Breakdown by bug type
    all_bug_types = sorted(
        {bug_type for r in reviewers for bug_type in r.get("by_bug_type", {})}
    )
    if all_bug_types:
        lines.extend(["", "## Recall by Bug Type", ""])
        header = "| Bug Type | " + " | ".join(f"`{r['reviewer_name']}`" for r in reviewers) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in reviewers) + " |"
        lines.extend([header, sep])

        for bug_type in all_bug_types:
            cells: list[str] = []
            for r in reviewers:
                stat = r.get("by_bug_type", {}).get(bug_type)
                if stat is None:
                    cells.append("-")
                else:
                    cells.append(
                        f"{stat['true_positives']}/{stat['total']} ({_fmt_pct(stat['recall'])})"
                    )
            lines.append(f"| `{bug_type}` | " + " | ".join(cells) + " |")

    # Per-sample detection matrix across all reviewers
    sample_ids = list(
        dict.fromkeys(
            ev["sample_id"]
            for r in reviewers
            for ev in r.get("sample_evaluations", [])
        )
    )
    if sample_ids:
        lines.extend(["", "## Sample-by-Sample Outcomes", ""])
        header = "| Sample | " + " | ".join(f"`{r['reviewer_name']}`" for r in reviewers) + " |"
        sep = "| :--- | " + " | ".join(":---:" for _ in reviewers) + " |"
        lines.extend([header, sep])

        eval_lookup = {
            r["reviewer_name"]: {
                ev["sample_id"]: ev for ev in r.get("sample_evaluations", [])
            }
            for r in reviewers
        }
        for sample_id in sample_ids:
            cells = []
            for r in reviewers:
                ev = eval_lookup[r["reviewer_name"]].get(sample_id)
                if ev is None:
                    cells.append("-")
                elif ev["is_clean"]:
                    cells.append(
                        "Clean (0 FP)" if ev["false_positives"] == 0 else f"FP ({ev['false_positives']})"
                    )
                elif ev["true_positive"]:
                    dist = ev["line_distance"]
                    extra = f" +{ev['false_positives']} FP" if ev["false_positives"] else ""
                    cells.append(f"Caught (±{dist}){extra}")
                else:
                    extra = f" +{ev['false_positives']} FP" if ev["false_positives"] else ""
                    cells.append(f"Missed{extra}")
            lines.append(f"| `{sample_id}` | " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def write_markdown_report(payload: dict[str, Any], output_path: Path) -> Path:
    """Write rendered Markdown report to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_markdown_report(payload), encoding="utf-8")
    return output_path
