"""Shared prompt, HTTP retry, and JSON parsing logic for LLM reviewers."""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from abc import abstractmethod
from typing import Any

from reviewbench.models import Finding
from reviewbench.reviewers.base import Reviewer, ReviewerError

_SYSTEM_PROMPT = """You are a senior software engineer performing a focused pull-request code review.
Analyze ONLY the unified diff provided. Identify real bugs, security vulnerabilities, race conditions, resource leaks, null-dereference errors, off-by-one bugs, or broken authorization checks introduced or left broken in the new code.
Do NOT report style nitpicks, missing docstrings, formatting, or hypothetical issues when the code is already safe (for example, parameterized SQL queries or properly clamped pagination).

Respond ONLY with valid JSON matching this exact schema:
{
  "findings": [
    {
      "file": "path/to/file.py",
      "line": 42,
      "severity": "low|medium|high|critical",
      "message": "Concise explanation of the bug and why it fails."
    }
  ]
}
If there are no real bugs, respond with: {"findings": []}
Use the NEW file line numbers from the '+' / context lines of the diff hunk (the '+start,count' side of @@)."""

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)


def build_review_prompt(diff: str) -> str:
    """Format the diff into the user prompt sent to an LLM reviewer."""
    return (
        "Review this pull-request unified diff and return JSON findings only.\n\n"
        "```diff\n"
        f"{diff.rstrip()}\n"
        "```"
    )


def parse_llm_findings(raw_text: str) -> list[Finding]:
    """Parse JSON findings from an LLM text response, tolerating markdown fences."""
    cleaned = _CODE_FENCE_RE.sub("", raw_text.strip()).strip()
    if not cleaned:
        return []

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: extract first JSON object if wrapped in commentary.
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            return []
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return []

    items = payload.get("findings", []) if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        return []

    findings: list[Finding] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        file_val = item.get("file")
        line_val = item.get("line")
        msg_val = item.get("message")
        if not isinstance(file_val, str) or not file_val.strip():
            continue
        if not isinstance(msg_val, str) or not msg_val.strip():
            continue
        try:
            line_no = int(line_val)
        except (TypeError, ValueError):
            continue
        if line_no < 1:
            continue
        sev = item.get("severity")
        findings.append(
            Finding(
                file=file_val.strip().lstrip("b/"),
                line=line_no,
                message=msg_val.strip(),
                severity=str(sev).lower() if isinstance(sev, str) and sev.strip() else None,
            )
        )
    return findings


def post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    timeout_seconds: float = 30.0,
    max_retries: int = 3,
) -> dict[str, Any]:
    """POST JSON with simple exponential backoff on transient 429/5xx HTTP responses."""
    body = json.dumps(payload).encode("utf-8")
    merged_headers = {"Content-Type": "application/json", **headers}

    last_error: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=body, headers=merged_headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
                try:
                    return json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ReviewerError(
                        f"Invalid JSON response from {url}: {exc}"
                    ) from exc
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            last_error = ReviewerError(f"HTTP {exc.code} from {url}: {err_body}")
            if exc.code in {429, 500, 502, 503, 504} and attempt + 1 < max_retries:
                time.sleep(1.5 * (2**attempt))
                continue
            raise last_error from exc
        except urllib.error.URLError as exc:
            last_error = ReviewerError(f"Network error calling {url}: {exc.reason}")
            if attempt + 1 < max_retries:
                time.sleep(1.5 * (2**attempt))
                continue
            raise last_error from exc

    assert last_error is not None
    raise last_error


class LLMReviewer(Reviewer):
    """Base adapter for API-backed LLM reviewers with shared prompting & parsing."""

    model: str = ""
    system_prompt: str = _SYSTEM_PROMPT

    @property
    def version_tag(self) -> str:
        prompt_hash = hashlib.sha256(self.system_prompt.encode("utf-8")).hexdigest()[:12]
        return f"{self.name}:{self.model}:v1:{prompt_hash}"

    @abstractmethod
    def _complete(self, system_prompt: str, user_prompt: str) -> str:
        """Send prompts to the underlying LLM API and return raw text output."""

    def review(self, diff: str) -> list[Finding]:
        raw = self._complete(self.system_prompt, build_review_prompt(diff))
        return parse_llm_findings(raw)
