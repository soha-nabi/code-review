"""Groq free-tier API reviewer adapter (OpenAI-compatible endpoint)."""

from __future__ import annotations

import os

from reviewbench.reviewers import register_reviewer
from reviewbench.reviewers.base import ReviewerConfigError, ReviewerError
from reviewbench.reviewers.llm_base import LLMReviewer, post_json

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
_GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"


@register_reviewer("groq")
class GroqReviewer(LLMReviewer):
    """Code reviewer backed by Groq free-tier API (reads GROQ_API_KEY from env)."""

    name = "groq"

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.environ.get("REVIEWBENCH_GROQ_MODEL") or DEFAULT_GROQ_MODEL
        resolved_key = api_key or os.environ.get("GROQ_API_KEY", "").strip()
        if not resolved_key:
            raise ReviewerConfigError(
                "GROQ_API_KEY is not set. Add it to your environment or .env file."
            )
        self._api_key = resolved_key

    def _complete(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = post_json(
            _GROQ_ENDPOINT,
            headers={"Authorization": f"Bearer {self._api_key}"},
            payload=payload,
        )
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise ReviewerError(f"Unexpected Groq API response shape: {data}") from exc
