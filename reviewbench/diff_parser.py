"""Unified diff parsing utilities shared across reviewers and tests."""

from __future__ import annotations

import re
from dataclasses import dataclass

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


@dataclass(frozen=True, slots=True)
class AddedLine:
    """A single '+' line from a unified diff with its new-file line number."""

    file: str
    line: int
    text: str


def extract_added_lines(diff: str) -> list[AddedLine]:
    """Return every added ('+') line in a unified diff with its new-file line number."""
    results: list[AddedLine] = []
    current_file: str | None = None
    new_line = 0

    for raw_line in diff.splitlines():
        if raw_line.startswith("+++ b/"):
            current_file = raw_line[6:].strip()
        elif raw_line.startswith("+++ ") and not raw_line.startswith("+++ /dev/null"):
            current_file = raw_line[4:].strip()
        elif raw_line.startswith("@@ "):
            match = _HUNK_RE.match(raw_line)
            if match:
                new_line = int(match.group(1))
        elif current_file is not None and new_line > 0:
            if raw_line.startswith("+") and not raw_line.startswith("+++"):
                results.append(AddedLine(file=current_file, line=new_line, text=raw_line[1:]))
                new_line += 1
            elif raw_line.startswith("-") and not raw_line.startswith("---"):
                continue
            else:
                new_line += 1

    return results
