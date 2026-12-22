"""
Backward-compatible Gemini helper facade.

Delegates to `GeminiLLM` and `PromptBuilder` so existing references to
`GeminiHelper` continue to work cleanly without duplicating code.
"""

from __future__ import annotations

from typing import Optional

from utils.config import GENERATION_MODEL
from utils.llm import GeminiLLM
from utils.prompt_builder import PromptBuilder


class GeminiHelper:
    """Thin wrapper preserving the original `GeminiHelper.ask` interface."""

    def __init__(self, api_key: Optional[str] = None, model_name: str = GENERATION_MODEL):
        self.llm = GeminiLLM(api_key=api_key, model_name=model_name)

    def ask(self, context: str, question: str) -> str:
        prompt = (
            "Answer ONLY from the given context.\n"
            "If the answer is not present, reply clearly that you could not find that "
            "information in the uploaded documents.\n\n"
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION:\n{question}\n\n"
            "ANSWER:"
        )
        return self.llm.generate(
            prompt=prompt,
            system_instruction=PromptBuilder.SYSTEM_INSTRUCTION,
        )
