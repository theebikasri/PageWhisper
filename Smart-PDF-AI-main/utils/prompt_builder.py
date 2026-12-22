"""
Grounded prompt construction for PageWhisper.

Centralizes system instructions and prompt templates for:
- Grounded Q&A with strict inline source tags ([S1], [S2], ...)
- Follow-up query contextualization for multi-turn retrieval
- Document summarization
- Multi-document / research paper comparison
- Context-aware suggested questions
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from utils.chunking import TextChunk
from utils.config import APP_NAME, MAX_HISTORY_TURNS
from utils.pdf_loader import DocumentData
from utils.vectordb import SearchResult


class PromptBuilder:
    """Builds grounded prompts that enforce page-level attribution and zero hallucination."""

    SYSTEM_INSTRUCTION = (
        f"You are {APP_NAME}, a meticulous AI document research assistant.\n"
        "Strict rules you must ALWAYS obey:\n"
        "1. Answer ONLY using facts explicitly supported by the provided source excerpts.\n"
        "2. NEVER fabricate facts, quotes, statistics, document names, or page numbers.\n"
        "3. Cite every factual claim inline using the exact bracketed source tag provided, "
        "such as [S1] or [S2]. You may combine tags like [S1][S3]. Never invent tags outside "
        "the provided list.\n"
        "4. If the provided excerpts do not contain enough information to answer the question, "
        "state clearly what is missing and do NOT guess or rely on outside knowledge.\n"
        "5. Write clearly, concisely, and gracefully using structured Markdown (short paragraphs, "
        "bullet points, or comparison tables when helpful)."
    )

    @staticmethod
    def format_sources_block(results: Sequence[SearchResult]) -> str:
        """Render retrieved chunks as numbered source blocks [S1]..[Sn]."""
        blocks: List[str] = []
        for idx, item in enumerate(results, start=1):
            ch = item.chunk
            blocks.append(
                f"[S{idx}] Document: \"{ch.filename}\" | Page: {ch.page_number} "
                f"| Relevance: {item.score:.2f}\n"
                f"{ch.text}"
            )
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def format_chunks_block(chunks: Sequence[TextChunk]) -> str:
        """Render raw TextChunk objects as numbered source blocks [S1]..[Sn]."""
        blocks: List[str] = []
        for idx, ch in enumerate(chunks, start=1):
            blocks.append(
                f"[S{idx}] Document: \"{ch.filename}\" | Page: {ch.page_number}\n"
                f"{ch.text}"
            )
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def format_history(chat_history: Sequence[Dict[str, str]], max_turns: int = MAX_HISTORY_TURNS) -> str:
        """Format recent conversation messages for follow-up understanding."""
        if not chat_history:
            return "No prior conversation."

        recent = chat_history[-(max_turns * 2) :]
        lines: List[str] = []
        for msg in recent:
            role = "User" if msg.get("role") == "user" else APP_NAME
            content = (msg.get("content") or "").strip()
            if len(content) > 600:
                content = content[:600] + "..."
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    def build_qa_prompt(
        self,
        question: str,
        results: Sequence[SearchResult],
        chat_history: Sequence[Dict[str, str]] = (),
        active_doc_names: Sequence[str] = (),
    ) -> str:
        sources_text = self.format_sources_block(results)
        history_text = self.format_history(chat_history)
        docs_line = ", ".join(active_doc_names) if active_doc_names else "Uploaded documents"

        return (
            f"AVAILABLE DOCUMENTS: {docs_line}\n\n"
            f"RECENT CONVERSATION (for resolving follow-up references only; "
            f"do not treat prior assistant text as a source if contradicted by excerpts):\n"
            f"{history_text}\n\n"
            f"RETRIEVED SOURCE EXCERPTS:\n"
            f"{sources_text}\n\n"
            f"USER QUESTION:\n"
            f"{question}\n\n"
            f"INSTRUCTIONS:\n"
            f"- Answer thoroughly yet concisely using ONLY the retrieved source excerpts above.\n"
            f"- Attach exact inline citations like [S1] immediately after each supported claim.\n"
            f"- When referencing multiple documents, clearly distinguish which document says what.\n"
            f"- If the excerpts do not contain the answer, respond honestly that the uploaded "
            f"documents do not contain that information."
        )

    def build_query_rewrite_prompt(
        self,
        question: str,
        chat_history: Sequence[Dict[str, str]],
    ) -> str:
        """
        Rewrite a context-dependent follow-up question into a standalone search query
        so FAISS retrieves the right passages.
        """
        history_text = self.format_history(chat_history, max_turns=3)
        return (
            "Rewrite the follow-up question into a single standalone search query for document "
            "retrieval. Resolve pronouns or references (like 'it', 'they', 'that method', "
            "'the second paper') using the conversation history. If the question is already "
            "standalone, return it unchanged. Output ONLY the rewritten query text, with no "
            "quotes or explanation.\n\n"
            f"CONVERSATION HISTORY:\n{history_text}\n\n"
            f"FOLLOW-UP QUESTION:\n{question}\n\n"
            "STANDALONE QUERY:"
        )

    def build_summary_prompt(
        self,
        chunks: Sequence[TextChunk],
        doc_names: Sequence[str],
    ) -> str:
        sources_text = self.format_chunks_block(chunks)
        title_str = ", ".join(doc_names)
        return (
            f"You are summarizing the following document(s): {title_str}.\n\n"
            f"DOCUMENT EXCERPTS:\n{sources_text}\n\n"
            "Produce a clear, executive-ready summary with these sections:\n"
            "1. **Overview** — Purpose, scope, and main subject.\n"
            "2. **Key Themes & Insights** — 4 to 6 bullet points of the most important points.\n"
            "3. **Notable Evidence, Figures, or Conclusions** — Concrete takeaways found in the text.\n\n"
            "Cite supporting excerpts inline using [S1], [S2], etc. Never fabricate details."
        )

    def build_comparison_prompt(
        self,
        results: Sequence[SearchResult],
        doc_names: Sequence[str],
        focus_question: str = "",
    ) -> str:
        sources_text = self.format_sources_block(results)
        docs_list = "\n".join(f"- {name}" for name in doc_names)
        focus_clause = (
            f"\nSpecific comparison focus from the user: {focus_question}\n"
            if focus_question.strip()
            else ""
        )

        return (
            f"Compare and contrast the following uploaded documents:\n{docs_list}\n"
            f"{focus_clause}\n"
            f"RETRIEVED EXCERPTS ACROSS DOCUMENTS:\n{sources_text}\n\n"
            "Provide a structured, objective comparative analysis covering:\n"
            "1. **At-a-Glance Comparison Table** (Document, Core Focus / Objective, Approach / Methodology, Key Findings).\n"
            "2. **Shared Themes & Agreements**\n"
            "3. **Key Differences & Contrasts**\n"
            "4. **Complementary Insights or Limitations**\n\n"
            "Cite every specific claim inline with [S1], [S2], etc. If a dimension is not "
            "mentioned in one of the documents, explicitly write 'Not stated in provided excerpts'."
        )

    @staticmethod
    def build_suggested_questions(documents: Sequence[DocumentData]) -> List[str]:
        """Generate tailored starter prompts based on the current library state."""
        if not documents:
            return [
                "Upload a PDF in the sidebar to begin exploring your documents.",
                "Summarize the main arguments and key findings of a report.",
                "Compare methodologies and conclusions across two research papers.",
                "Extract definitions, dates, or action items with exact page citations.",
            ]

        if len(documents) == 1:
            name = documents[0].filename
            return [
                f"Give me an executive summary of {name} with key takeaways.",
                f"What are the main findings, conclusions, or recommendations in {name}?",
                f"List the core concepts, terms, or methodologies explained in {name}.",
                f"What limitations, risks, or open questions are mentioned in {name}?",
            ]

        first = documents[0].filename
        second = documents[1].filename
        return [
            f"Compare the core objectives, methods, and findings of {first} and {second}.",
            "What themes or conclusions do all uploaded documents agree on?",
            "Where do the uploaded documents differ or offer contrasting perspectives?",
            "Synthesize the most important takeaways across my entire document library.",
        ]
