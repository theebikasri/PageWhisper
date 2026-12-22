"""
Google Gemini LLM client for PageWhisper using the current `google-genai` SDK.

Uses `gemini-3.8-flash` for grounded answer generation, query rewriting,
summarization, and multi-document comparison, with safe logging and structured
error handling.
"""

from __future__ import annotations

import time
from typing import List, Optional

from google import genai
from google.genai import types

from utils.config import (
    APIKeyMissingError,
    GENERATION_MODEL,
    GeminiAPIError,
    QuotaExceededError,
    classify_gemini_error,
    get_logger,
    load_api_key,
)

logger = get_logger("pagewhisper.llm")


class GeminiLLM:
    """Wrapper around `google-genai` for `gemini-3.8-flash` generation."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = GENERATION_MODEL,
        max_retries: int = 2,
    ):
        self.api_key = api_key if api_key is not None else load_api_key()
        self.model_name = model_name
        self.max_retries = max(1, max_retries)
        self._client: Optional[genai.Client] = None

    def _get_client(self) -> genai.Client:
        if not self.api_key:
            raise APIKeyMissingError(
                "No Gemini API key found. Add `GEMINI_API_KEY=...` to your `.env` file "
                "and restart PageWhisper.",
                technical_detail="GEMINI_API_KEY is missing or empty.",
            )
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
    ) -> str:
        """
        Generate text from `gemini-3.8-flash` with retry handling and safe logging.
        """
        client = self._get_client()

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            system_instruction=system_instruction,
        )

        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                text = (getattr(response, "text", None) or "").strip()
                if not text:
                    raise GeminiAPIError(
                        "Gemini returned an empty response. Try rephrasing your question.",
                        technical_detail=f"Empty response.text; feedback={getattr(response, 'prompt_feedback', None)}",
                    )
                return text
            except Exception as exc:
                classified = classify_gemini_error(exc, operation="answer generation")
                last_err = classified
                is_retryable = isinstance(classified, QuotaExceededError) or (
                    getattr(exc, "code", None) in (429, 500, 502, 503, 504)
                )
                if is_retryable and attempt < self.max_retries:
                    delay = min(2.0 ** attempt, 6.0)
                    logger.warning(
                        "Retryable LLM error (attempt %d/%d, retrying in %.1fs): %s",
                        attempt,
                        self.max_retries,
                        delay,
                        classified.technical_detail,
                    )
                    time.sleep(delay)
                    continue

                logger.error("Gemini generation failed: %s", classified.technical_detail)
                raise classified from exc

        assert last_err is not None
        raise last_err

    def list_available_models(self) -> List[str]:
        """Return available Gemini model names for diagnostics."""
        try:
            client = self._get_client()
            return [m.name for m in client.models.list() if getattr(m, "name", None)]
        except Exception as exc:
            classified = classify_gemini_error(exc, operation="model listing")
            logger.error("Failed to list Gemini models: %s", classified.technical_detail)
            raise classified from exc

    def check_availability(self) -> tuple[bool, str]:
        """Verify that the configured generation model is accessible."""
        try:
            client = self._get_client()
            model_info = client.models.get(model=self.model_name)
            return True, getattr(model_info, "name", self.model_name)
        except Exception as exc:
            classified = classify_gemini_error(exc, operation="generation model verification")
            logger.error("Generation model check failed: %s", classified.technical_detail)
            return False, classified.user_message
