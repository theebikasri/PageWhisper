"""
Central configuration, logging, environment loading, and custom exceptions
for PageWhisper.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Brand & Model Identity
# ---------------------------------------------------------------------------
APP_NAME = "PageWhisper"
APP_TAGLINE = "Where every page has a story to tell."
APP_WELCOME_TITLE = "Your documents, ready to speak."

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.8-flash"

# ---------------------------------------------------------------------------
# RAG Pipeline Defaults
# ---------------------------------------------------------------------------
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 180
DEFAULT_TOP_K = 6
DEFAULT_MIN_SIMILARITY = 0.25
EMBEDDING_BATCH_SIZE = 50
MAX_HISTORY_TURNS = 6

# ---------------------------------------------------------------------------
# Safe Logging Setup
# ---------------------------------------------------------------------------
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


class _SecretRedactingFilter(logging.Filter):
    """Prevents accidental leakage of API keys into log output."""

    _KEY_PATTERN = re.compile(r"(AIza[0-9A-Za-z\-_]{20,})")

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._KEY_PATTERN.sub("[REDACTED_API_KEY]", record.msg)
        if record.args:
            redacted_args = []
            for arg in record.args:
                if isinstance(arg, str):
                    redacted_args.append(
                        self._KEY_PATTERN.sub("[REDACTED_API_KEY]", arg)
                    )
                else:
                    redacted_args.append(arg)
            record.args = tuple(redacted_args)
        return True


def get_logger(name: str = "pagewhisper") -> logging.Logger:
    """Return a configured logger that safely redacts API keys."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        handler.addFilter(_SecretRedactingFilter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


# ---------------------------------------------------------------------------
# Environment / API Key Resolution
# ---------------------------------------------------------------------------
def load_api_key(project_root: Optional[Path] = None) -> Optional[str]:
    """
    Load GEMINI_API_KEY from the project's .env file (or parent folder fallback)
    without ever modifying or overwriting .env.
    """
    base_dir = project_root or Path(__file__).resolve().parent.parent

    # Check project root .env first, then parent folder .env, without overriding
    # already-set environment variables unless empty.
    candidate_env_files = [
        base_dir / ".env",
        base_dir.parent / ".env",
    ]
    for env_path in candidate_env_files:
        if env_path.is_file():
            load_dotenv(dotenv_path=env_path, override=False)
            break
    else:
        # Standard cwd lookup fallback
        load_dotenv(override=False)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key.lower() in {"your_google_gemini_api_key", "your_api_key_here"}:
        return None
    return api_key


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------
class PageWhisperError(Exception):
    """Base exception carrying both a user-safe message and technical detail."""

    def __init__(self, user_message: str, technical_detail: str = ""):
        super().__init__(user_message)
        self.user_message = user_message
        self.technical_detail = technical_detail or user_message


class DocumentProcessingError(PageWhisperError):
    """Raised when a PDF cannot be opened, decrypted, or read."""


class APIKeyMissingError(PageWhisperError):
    """Raised when GEMINI_API_KEY is missing or invalid."""


class QuotaExceededError(PageWhisperError):
    """Raised when Gemini API rate limit or quota is exceeded."""


class GeminiAPIError(PageWhisperError):
    """Raised on general Gemini API or network errors."""


def classify_gemini_error(exc: Exception, operation: str = "Gemini request") -> PageWhisperError:
    """
    Translate raw google-genai or network exceptions into user-friendly
    PageWhisperError instances while preserving safe technical details for logs.
    """
    from google.genai import errors as genai_errors

    status_code = getattr(exc, "code", None)
    status_text = str(getattr(exc, "status", "") or "").upper()
    raw_msg = str(getattr(exc, "message", "") or str(exc))
    lower_msg = raw_msg.lower()
    tech = f"{type(exc).__name__} (code={status_code}, status={status_text}): {raw_msg}"

    if isinstance(exc, PageWhisperError):
        return exc

    if status_code in (401, 403) or "api_key" in lower_msg or "api key" in lower_msg or "permission_denied" in lower_msg:
        return APIKeyMissingError(
            "Authentication failed with the Gemini API. Please verify that your "
            "`GEMINI_API_KEY` in `.env` is valid and active.",
            technical_detail=tech,
        )

    if status_code == 429 or "resource_exhausted" in lower_msg or "quota" in lower_msg or "rate limit" in lower_msg:
        return QuotaExceededError(
            f"The Gemini API rate limit or quota was reached during {operation}. "
            "Please wait a moment and try again, or check your Google AI Studio quota.",
            technical_detail=tech,
        )

    if status_code == 404 or "not_found" in lower_msg or "not found" in lower_msg:
        return GeminiAPIError(
            f"The configured Gemini model was not found during {operation}. "
            "Please verify model availability for your API key.",
            technical_detail=tech,
        )

    if status_code in (500, 502, 503, 504) or "unavailable" in lower_msg or "overloaded" in lower_msg:
        return GeminiAPIError(
            f"Google's Gemini service is temporarily unavailable during {operation}. "
            "Please retry in a few seconds.",
            technical_detail=tech,
        )

    if isinstance(exc, genai_errors.APIError):
        return GeminiAPIError(
            f"Gemini API returned an error during {operation}. Please check the logs for details.",
            technical_detail=tech,
        )

    if any(tok in lower_msg for tok in ("connection", "timeout", "timed out", "dns", "network", "getaddrinfo")):
        return GeminiAPIError(
            f"Could not reach the Gemini API during {operation}. "
            "Please check your internet connection or firewall settings.",
            technical_detail=tech,
        )

    return GeminiAPIError(
        f"An unexpected error occurred during {operation}. Please check the application logs.",
        technical_detail=tech,
    )

