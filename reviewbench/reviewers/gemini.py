"""Google Gemini free-tier API reviewer adapter."""

from __future__ import annotations

import os

from reviewbench.reviewers import register_reviewer
from reviewbench.reviewers.base import ReviewerConfigError, ReviewerError
from reviewbench.reviewers.llm_base import LLMReviewer, post_json

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
_GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


@register_reviewer("gemini")
class GeminiReviewer(LLMReviewer):
    """Code reviewer backed by Google Gemini API (reads GEMINI_API_KEY from env)."""

    name = "gemini"

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.environ.get("REVIEWBENCH_GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        if not resolved_key:
            raise ReviewerConfigError(
                "GEMINI_API_KEY is not set. Add it to your environment or .env file."
            )
        self._api_key = resolved_key

    def _complete(self, system_prompt: str, user_prompt: str) -> str:
        url = _GEMINI_ENDPOINT.format(model=self.model)
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        data = post_json(
            url,
            headers={"x-goog-api-key": self._api_key},
            payload=payload,
        )
        try:
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(part.get("text", "") for part in parts)
        except (KeyError, IndexError, TypeError) as exc:
            raise ReviewerError(f"Unexpected Gemini API response shape: {data}") from exc
