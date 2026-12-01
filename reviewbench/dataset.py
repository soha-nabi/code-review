"""Dataset loading and schema validation for review-bench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from reviewbench.models import VALID_SEVERITIES, DiffSample, GroundTruth, Severity

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class DatasetValidationError(ValueError):
    """Raised when a dataset JSON file fails schema or integrity checks."""


def _require_non_empty_str(payload: dict[str, Any], key: str, source: Path) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DatasetValidationError(
            f"{source.name}: field '{key}' must be a non-empty string."
        )
    return value


def _parse_ground_truth(raw: Any, source: Path) -> GroundTruth | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise DatasetValidationError(
            f"{source.name}: 'ground_truth' must be an object or null."
        )

    file_path = _require_non_empty_str(raw, "file", source)
    bug_type = _require_non_empty_str(raw, "bug_type", source)
    severity_raw = _require_non_empty_str(raw, "severity", source)
    if severity_raw not in VALID_SEVERITIES:
        allowed = ", ".join(sorted(VALID_SEVERITIES))
        raise DatasetValidationError(
            f"{source.name}: 'ground_truth.severity' must be one of [{allowed}], got '{severity_raw}'."
        )

    line = raw.get("line")
    if isinstance(line, bool) or not isinstance(line, int) or line < 1:
        raise DatasetValidationError(
            f"{source.name}: 'ground_truth.line' must be a positive integer."
        )

    description = raw.get("description", "")
    if not isinstance(description, str):
        raise DatasetValidationError(
            f"{source.name}: 'ground_truth.description' must be a string."
        )

    return GroundTruth(
        file=file_path,
        line=line,
        bug_type=bug_type,
        severity=cast(Severity, severity_raw),
        description=description,
    )


def load_sample(path: Path) -> DiffSample:
    """Load and validate a single DiffSample JSON file."""
    try:
        raw_text = path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except OSError as exc:
        raise DatasetValidationError(f"Failed to read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(f"Invalid JSON in {path.name}: {exc}") from exc

    if not isinstance(payload, dict):
        raise DatasetValidationError(f"{path.name}: top-level JSON value must be an object.")

    sample_id = _require_non_empty_str(payload, "id", path)
    title = _require_non_empty_str(payload, "title", path)
    language = _require_non_empty_str(payload, "language", path)
    diff = _require_non_empty_str(payload, "diff", path)

    if "ground_truth" not in payload:
        raise DatasetValidationError(
            f"{path.name}: missing required key 'ground_truth' (set to null for clean diffs)."
        )
    ground_truth = _parse_ground_truth(payload["ground_truth"], path)

    return DiffSample(
        id=sample_id,
        title=title,
        language=language,
        diff=diff,
        ground_truth=ground_truth,
    )


def load_dataset(data_dir: Path | None = None) -> list[DiffSample]:
    """Load and validate all *.json benchmark samples from data_dir."""
    directory = data_dir if data_dir is not None else DEFAULT_DATA_DIR
    if not directory.exists() or not directory.is_dir():
        raise DatasetValidationError(f"Dataset directory does not exist: {directory}")

    json_files = sorted(directory.glob("*.json"))
    if not json_files:
        raise DatasetValidationError(f"No JSON dataset files found in {directory}")

    samples: list[DiffSample] = []
    seen_ids: set[str] = set()
    for path in json_files:
        sample = load_sample(path)
        if sample.id in seen_ids:
            raise DatasetValidationError(
                f"Duplicate sample id '{sample.id}' found in {path.name}."
            )
        seen_ids.add(sample.id)
        samples.append(sample)

    return samples
