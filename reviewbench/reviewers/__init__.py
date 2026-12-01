"""Pluggable reviewer registry for review-bench."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from reviewbench.reviewers.base import Reviewer

_T = TypeVar("_T", bound=Reviewer)
_REGISTRY: dict[str, type[Reviewer]] = {}


def register_reviewer(name: str) -> Callable[[type[_T]], type[_T]]:
    """Decorator to register a Reviewer subclass under a short CLI name."""

    def decorator(cls: type[_T]) -> type[_T]:
        _REGISTRY[name] = cls
        cls.name = name
        return cls

    return decorator


def list_reviewers() -> list[str]:
    """Return sorted registered reviewer names."""
    return sorted(_REGISTRY.keys())


def get_reviewer(name: str) -> Reviewer:
    """Instantiate a registered reviewer by name."""
    if name not in _REGISTRY:
        available = ", ".join(list_reviewers())
        raise KeyError(f"Unknown reviewer '{name}'. Available: {available}")
    return _REGISTRY[name]()


# Register built-in reviewers on package import.
from reviewbench.reviewers import gemini as _gemini  # noqa: E402, F401
from reviewbench.reviewers import groq as _groq  # noqa: E402, F401
from reviewbench.reviewers import rule_based as _rule_based  # noqa: E402, F401

__all__ = [
    "Reviewer",
    "get_reviewer",
    "list_reviewers",
    "register_reviewer",
]
