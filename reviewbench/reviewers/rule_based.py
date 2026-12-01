"""Offline rule-based baseline reviewer (regex + Python AST)."""

from __future__ import annotations

import ast
import re
import textwrap
from dataclasses import dataclass

from reviewbench.diff_parser import AddedLine, extract_added_lines
from reviewbench.models import Finding
from reviewbench.reviewers import register_reviewer
from reviewbench.reviewers.base import Reviewer

_SQL_VERB_RE = re.compile(
    r"\b(SELECT|INSERT|UPDATE|DELETE)\b", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class _RegexRule:
    rule_id: str
    pattern: re.Pattern[str]
    severity: str
    message: str


_REGEX_RULES: tuple[_RegexRule, ...] = (
    _RegexRule(
        rule_id="PY-SUBPROCESS-SHELL",
        pattern=re.compile(r"\bshell\s*=\s*True\b"),
        severity="critical",
        message="subprocess call uses shell=True, risking command injection.",
    ),
    _RegexRule(
        rule_id="PY-PICKLE-LOADS",
        pattern=re.compile(r"\bpickle\.loads?\s*\("),
        severity="critical",
        message="Untrusted pickle deserialization enables arbitrary code execution.",
    ),
    _RegexRule(
        rule_id="PY-YAML-UNSAFE-LOAD",
        pattern=re.compile(r"\byaml\.load\s*\("),
        severity="high",
        message="yaml.load() without SafeLoader can execute arbitrary tags.",
    ),
    _RegexRule(
        rule_id="PY-OS-PATH-JOIN",
        pattern=re.compile(r"\bos\.path\.join\s*\("),
        severity="medium",
        message="os.path.join() does not prevent '../' or absolute path traversal.",
    ),
    _RegexRule(
        rule_id="PY-SQL-FSTRING",
        pattern=re.compile(
            r"""f["'][^"']*\b(SELECT|INSERT|UPDATE|DELETE|WHERE)\b[^"']*\{[^}]+\}""",
            re.IGNORECASE,
        ),
        severity="critical",
        message="SQL query uses f-string interpolation instead of bind parameters.",
    ),
    _RegexRule(
        rule_id="PY-POOL-ACQUIRE-MANUAL",
        pattern=re.compile(r"^\s*\w+\s*=\s*\w+\.acquire\s*\("),
        severity="medium",
        message="Connection acquired without a 'with' context manager may leak on exception.",
    ),
)


def _scan_ast_for_file(file_path: str, lines: list[AddedLine]) -> list[Finding]:
    """Run Python AST checks across added lines for a file when syntactically parseable."""
    if not file_path.endswith(".py") or not lines:
        return []

    source = textwrap.dedent("\n".join(item.text for item in lines))
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    findings: list[Finding] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in node.args.defaults + [
                d for d in node.args.kw_defaults if d is not None
            ]:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    idx = min(max(node.lineno - 1, 0), len(lines) - 1)
                    findings.append(
                        Finding(
                            file=file_path,
                            line=lines[idx].line,
                            message=(
                                f"Function '{node.name}' uses a mutable default argument, "
                                "which is shared across calls."
                            ),
                            severity="medium",
                            rule_id="PY-AST-MUTABLE-DEFAULT",
                        )
                    )
        elif isinstance(node, ast.JoinedStr):
            literal_parts = "".join(
                v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
            )
            if _SQL_VERB_RE.search(literal_parts):
                idx = min(max(node.lineno - 1, 0), len(lines) - 1)
                findings.append(
                    Finding(
                        file=file_path,
                        line=lines[idx].line,
                        message="F-string builds a SQL statement with interpolated expressions.",
                        severity="critical",
                        rule_id="PY-AST-SQL-FSTRING",
                    )
                )
    return findings


@register_reviewer("rule_based")
class RuleBasedReviewer(Reviewer):
    """Zero-cost offline static baseline combining regex rules and Python AST checks."""

    name = "rule_based"

    @property
    def version_tag(self) -> str:
        return "rule_based:v1"

    def review(self, diff: str) -> list[Finding]:
        added_lines = extract_added_lines(diff)
        findings: list[Finding] = []
        seen: set[tuple[str, int, str]] = set()

        by_file: dict[str, list[AddedLine]] = {}
        for item in added_lines:
            by_file.setdefault(item.file, []).append(item)
            for rule in _REGEX_RULES:
                if rule.pattern.search(item.text):
                    key = (item.file, item.line, rule.rule_id)
                    if key not in seen:
                        seen.add(key)
                        findings.append(
                            Finding(
                                file=item.file,
                                line=item.line,
                                message=rule.message,
                                severity=rule.severity,
                                rule_id=rule.rule_id,
                            )
                        )

        for file_path, lines in by_file.items():
            for finding in _scan_ast_for_file(file_path, lines):
                # Avoid duplicate SQL finding on the exact same line as regex rule.
                if any(
                    f.file == finding.file and f.line == finding.line for f in findings
                ):
                    continue
                findings.append(finding)

        return findings
