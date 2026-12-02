"""Command-line interface for review-bench (`python -m reviewbench`)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from reviewbench.dataset import DatasetValidationError
from reviewbench.reviewers import list_reviewers
from reviewbench.reviewers.base import ReviewerError
from reviewbench.runner import run_benchmark
from reviewbench.scoring import DEFAULT_LINE_TOLERANCE


def _non_negative_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: '{raw}'") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("--tolerance must be >= 0")
    return value


def _parse_reviewers(raw_values: list[str] | None) -> list[str] | None:
    if raw_values is None:
        return None
    names: list[str] = []
    for item in raw_values:
        for part in item.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in names:
                names.append(cleaned)
    if not names:
        raise ValueError("--reviewers requires at least one non-empty reviewer name.")
    return names


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reviewbench",
        description="Benchmark AI and static code review tools on pull-request diffs.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run",
        help="Run reviewers against the dataset and generate results.json and report.md.",
    )
    run_parser.add_argument(
        "--reviewers",
        nargs="+",
        help="Reviewer names (space or comma separated). Defaults to all configured reviewers.",
    )
    run_parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to dataset directory (default: ./data).",
    )
    run_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write results.json and report.md (default: ./results).",
    )
    run_parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory for cached reviewer responses (default: ./.cache/responses).",
    )
    run_parser.add_argument(
        "--tolerance",
        type=_non_negative_int,
        default=DEFAULT_LINE_TOLERANCE,
        help=f"Line proximity tolerance for matching findings (default: {DEFAULT_LINE_TOLERANCE}).",
    )
    run_parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass the disk cache and invoke reviewers directly.",
    )
    run_parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail immediately if a reviewer is unconfigured or errors on a sample.",
    )
    run_parser.add_argument(
        "--skip-unconfigured",
        action="store_true",
        help="Skip explicitly requested reviewers whose API keys are missing.",
    )

    subparsers.add_parser(
        "list-reviewers",
        help="List all registered reviewer adapters.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "list-reviewers":
        for name in list_reviewers():
            print(name)
        return 0

    if args.command == "run":
        try:
            result = run_benchmark(
                reviewer_names=_parse_reviewers(args.reviewers),
                data_dir=args.data_dir,
                output_dir=args.output_dir,
                cache_dir=args.cache_dir,
                line_tolerance=args.tolerance,
                use_cache=not args.no_cache,
                strict=args.strict,
                skip_unconfigured=args.skip_unconfigured,
            )
        except (DatasetValidationError, ReviewerError, KeyError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        leaderboard = result.payload["leaderboard"]
        cache = result.payload["cache"]
        print("\n=== review-bench Leaderboard ===")
        if not leaderboard:
            print("(no reviewers completed)")
        for row in leaderboard:
            print(
                f"#{row['rank']} {row['reviewer']:12s} | "
                f"F1: {row['f1']*100:5.1f}% | "
                f"P: {row['precision']*100:5.1f}% | "
                f"R: {row['recall']*100:5.1f}% | "
                f"TP: {row['true_positives']:2d} FP: {row['false_positives']:2d} "
                f"FN: {row['false_negatives']:2d} | "
                f"Clean FPs: {row['clean_diff_false_positives']}"
            )
        print(f"\nCache: {cache['hits']} hits, {cache['misses']} misses")
        print(f"JSON:  {result.results_json_path}")
        print(f"Report:{result.report_md_path}")
        return 0

    return 2
