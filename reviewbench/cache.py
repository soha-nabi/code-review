"""Deterministic SHA-256 disk cache for reviewer findings ($0 reruns)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from reviewbench.models import Finding
from reviewbench.reviewers.base import Reviewer

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "responses"


@dataclass
class ResponseCache:
    """Content-addressed disk cache mapping (reviewer, version_tag, diff) -> findings."""

    cache_dir: Path = DEFAULT_CACHE_DIR
    enabled: bool = True
    hits: int = field(default=0, init=False)
    misses: int = field(default=0, init=False)

    def _key_for(self, reviewer: Reviewer, diff: str) -> str:
        payload = json.dumps(
            {
                "reviewer": reviewer.name,
                "version_tag": reviewer.version_tag,
                "diff": diff,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _entry_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.json"

    def get(self, reviewer: Reviewer, diff: str) -> list[Finding] | None:
        """Return cached findings if present and cache is enabled, else None."""
        if not self.enabled:
            return None
        path = self._entry_path(self._key_for(reviewer, diff))
        if not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [Finding.from_dict(item) for item in raw.get("findings", [])]

    def put(self, reviewer: Reviewer, diff: str, findings: list[Finding]) -> None:
        """Persist reviewer findings to disk."""
        if not self.enabled:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._entry_path(self._key_for(reviewer, diff))
        payload = {
            "reviewer": reviewer.name,
            "version_tag": reviewer.version_tag,
            "cached_at": datetime.now(UTC).isoformat(),
            "findings": [finding.to_dict() for finding in findings],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get_or_run(self, reviewer: Reviewer, diff: str) -> list[Finding]:
        """Return cached findings or invoke reviewer.review(diff) and cache the result."""
        cached = self.get(reviewer, diff)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        findings = reviewer.review(diff)
        self.put(reviewer, diff, findings)
        return findings
