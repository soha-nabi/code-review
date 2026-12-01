"""Abstract Reviewer interface and configuration exceptions."""

from __future__ import annotations

from abc import ABC, abstractmethod

from reviewbench.models import Finding


class ReviewerError(RuntimeError):
    """Base error raised when a reviewer fails to execute."""


class ReviewerConfigError(ReviewerError):
    """Raised when required configuration (e.g., API key env var) is missing."""


class Reviewer(ABC):
    """Abstract base class for all code review adapters."""

    name: str = "base"

    @property
    def version_tag(self) -> str:
        """Identifier included in the cache key; change when model/prompt changes."""
        return "v1"

    @abstractmethod
    def review(self, diff: str) -> list[Finding]:
        """Analyze a unified diff and return a list of Findings."""
