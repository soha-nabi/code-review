"""Tests for Reviewer interface, registry, disk cache, and adapters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from reviewbench.cache import ResponseCache
from reviewbench.dataset import DEFAULT_DATA_DIR, load_dataset
from reviewbench.env import load_dotenv
from reviewbench.models import Finding
from reviewbench.reviewers import (
    Reviewer,
    get_reviewer,
    list_reviewers,
    register_reviewer,
)
from reviewbench.reviewers.base import ReviewerConfigError
from reviewbench.reviewers.gemini import GeminiReviewer
from reviewbench.reviewers.groq import GroqReviewer
from reviewbench.reviewers.llm_base import parse_llm_findings
from reviewbench.reviewers.rule_based import RuleBasedReviewer


class _CountingDummyReviewer(Reviewer):
    name = "dummy"

    def __init__(self, tag: str = "v1") -> None:
        self._tag = tag
        self.calls = 0

    @property
    def version_tag(self) -> str:
        return self._tag

    def review(self, diff: str) -> list[Finding]:
        self.calls += 1
        return [Finding(file="app.py", line=10, message="Test finding")]


def test_load_dotenv_sets_missing_vars_without_overriding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nGEMINI_API_KEY=\"from-dotenv\"\nGROQ_API_KEY='groq-secret'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    load_dotenv(env_file)

    import os

    assert os.environ["GEMINI_API_KEY"] == "from-env"
    assert os.environ["GROQ_API_KEY"] == "groq-secret"


def test_response_cache_hit_miss_and_version_invalidation(tmp_path: Path) -> None:
    cache = ResponseCache(cache_dir=tmp_path)
    r1 = _CountingDummyReviewer(tag="v1")

    first = cache.get_or_run(r1, "diff-a")
    second = cache.get_or_run(r1, "diff-a")

    assert first == second
    assert r1.calls == 1
    assert cache.misses == 1
    assert cache.hits == 1

    # Changing version_tag must trigger a fresh miss.
    r2 = _CountingDummyReviewer(tag="v2")
    cache.get_or_run(r2, "diff-a")
    assert r2.calls == 1
    assert cache.misses == 2


def test_response_cache_disabled_always_executes(tmp_path: Path) -> None:
    cache = ResponseCache(cache_dir=tmp_path, enabled=False)
    reviewer = _CountingDummyReviewer()

    cache.get_or_run(reviewer, "diff-a")
    cache.get_or_run(reviewer, "diff-a")
    assert reviewer.calls == 2


def test_registry_contains_builtin_reviewers_and_allows_extension() -> None:
    names = list_reviewers()
    assert {"rule_based", "gemini", "groq"}.issubset(set(names))

    @register_reviewer("custom_test_reviewer")
    class CustomTestReviewer(Reviewer):
        def review(self, diff: str) -> list[Finding]:
            return []

    instance = get_reviewer("custom_test_reviewer")
    assert instance.name == "custom_test_reviewer"
    assert instance.review("diff") == []


def test_rule_based_reviewer_catches_static_bugs_with_zero_clean_fps() -> None:
    samples = load_dataset(DEFAULT_DATA_DIR)
    reviewer = RuleBasedReviewer()

    clean_findings = []
    caught_ids: set[str] = set()
    for sample in samples:
        findings = reviewer.review(sample.diff)
        if sample.is_clean:
            clean_findings.extend(findings)
        elif sample.ground_truth is not None:
            for f in findings:
                if (
                    f.file == sample.ground_truth.file
                    and abs(f.line - sample.ground_truth.line) <= 3
                ):
                    caught_ids.add(sample.id)

    assert clean_findings == []
    assert {
        "03-sql-injection",
        "06-resource-leak",
        "07-path-traversal",
        "08-command-injection",
        "09-insecure-deserialization",
        "10-mutable-default",
    }.issubset(caught_ids)


def test_parse_llm_findings_handles_fences_and_invalid_entries() -> None:
    raw = """```json
    {
      "findings": [
        {"file": "b/app/db.py", "line": 21, "severity": "critical", "message": "SQL injection"},
        {"file": "", "line": 5, "message": "missing file"},
        {"file": "app/db.py", "line": 0, "message": "invalid line"}
      ]
    }
    ```"""
    parsed = parse_llm_findings(raw)
    assert len(parsed) == 1
    assert parsed[0] == Finding(
        file="app/db.py",
        line=21,
        message="SQL injection",
        severity="critical",
    )


def test_gemini_and_groq_require_env_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ReviewerConfigError, match="GEMINI_API_KEY"):
        GeminiReviewer()
    with pytest.raises(ReviewerConfigError, match="GROQ_API_KEY"):
        GroqReviewer()


def test_gemini_and_groq_mocked_http_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_calls: list[dict[str, Any]] = []

    def fake_post_json(
        url: str, headers: dict[str, str], payload: dict[str, Any], **_: Any
    ) -> dict[str, Any]:
        captured_calls.append({"url": url, "headers": headers, "payload": payload})
        finding_json = json.dumps(
            {
                "findings": [
                    {
                        "file": "app/orders.py",
                        "line": 21,
                        "severity": "critical",
                        "message": "Unsanitized SQL f-string.",
                    }
                ]
            }
        )
        if "generativelanguage.googleapis.com" in url:
            return {"candidates": [{"content": {"parts": [{"text": finding_json}]}}]}
        return {"choices": [{"message": {"content": finding_json}}]}

    monkeypatch.setattr("reviewbench.reviewers.gemini.post_json", fake_post_json)
    monkeypatch.setattr("reviewbench.reviewers.groq.post_json", fake_post_json)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")

    gemini = GeminiReviewer()
    groq = GroqReviewer()

    gem_findings = gemini.review("diff")
    groq_findings = groq.review("diff")

    assert len(gem_findings) == 1
    assert gem_findings[0].file == "app/orders.py"
    assert len(groq_findings) == 1
    assert groq_findings[0].line == 21
    assert captured_calls[0]["headers"]["x-goog-api-key"] == "test-gem-key"
    assert captured_calls[1]["headers"]["Authorization"] == "Bearer test-groq-key"


def test_post_json_converts_malformed_json_to_reviewer_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from io import BytesIO

    from reviewbench.reviewers.base import ReviewerError
    from reviewbench.reviewers.llm_base import post_json

    class _FakeResponse:
        def __init__(self, body: bytes) -> None:
            self._buf = BytesIO(body)

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *_: object) -> None:
            return None

    monkeypatch.setattr(
        "reviewbench.reviewers.llm_base.urllib.request.urlopen",
        lambda *args, **kwargs: _FakeResponse(b"<html>not json</html>"),
    )

    with pytest.raises(ReviewerError, match="Invalid JSON response"):
        post_json("https://example.invalid/api", headers={}, payload={"x": 1})


def test_llm_version_tag_changes_when_prompt_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    r1 = GeminiReviewer()
    r2 = GeminiReviewer()
    r2.system_prompt = r1.system_prompt + "\nExtra rule."

    assert r1.version_tag != r2.version_tag
