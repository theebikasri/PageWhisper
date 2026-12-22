"""
Citation parsing, validation, and display formatting for PageWhisper.

Guarantees that every displayed citation maps 1-to-1 to a genuinely retrieved
PDF chunk with its real document filename, original 1-based page number, and
verbatim supporting passage. Fabricated tags are never accepted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from utils.chunking import TextChunk
from utils.vectordb import SearchResult

_SOURCE_TAG_PATTERN = re.compile(r"\[S(\d+)\]")


@dataclass
class Citation:
    """Verified citation linked to a retrieved source passage."""

    ref_number: int
    source_tag: str
    doc_id: str
    filename: str
    page_number: int
    excerpt: str
    score: float


class CitationFormatter:
    """Parses [S1]-style model tags and formats verified citations cleanly."""

    @staticmethod
    def _build_lookup(
        sources: Sequence[SearchResult | TextChunk],
    ) -> Dict[int, Tuple[TextChunk, float]]:
        lookup: Dict[int, Tuple[TextChunk, float]] = {}
        for idx, item in enumerate(sources, start=1):
            if isinstance(item, SearchResult):
                lookup[idx] = (item.chunk, item.score)
            else:
                lookup[idx] = (item, 1.0)
        return lookup

    @staticmethod
    def short_filename(filename: str, max_len: int = 32) -> str:
        """Compact filename for inline citation badges."""
        clean = filename[:-4] if filename.lower().endswith(".pdf") else filename
        if len(clean) <= max_len:
            return clean
        return clean[: max_len - 1].rstrip() + "…"

    @staticmethod
    def format_excerpt(text: str, max_chars: int = 650) -> str:
        """Trim very long excerpts cleanly on a word boundary."""
        cleaned = (text or "").strip()
        if len(cleaned) <= max_chars:
            return cleaned
        trimmed = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:")
        return trimmed + "…"

    def parse_and_format(
        self,
        raw_answer: str,
        sources: Sequence[SearchResult | TextChunk],
        include_uncited_top: bool = False,
    ) -> Tuple[str, List[Citation]]:
        """
        1. Extract all [S#] tags referenced in `raw_answer`.
        2. Validate each tag strictly against `sources` (ignoring any out-of-range
           or fabricated numbers).
        3. Replace valid `[S#]` markers with clean readable inline references like
           `[Report, p. 4]` (preserving exact filename and page number).
        4. Return `(formatted_answer, verified_citations)`.
        """
        lookup = self._build_lookup(sources)
        if not lookup:
            cleaned = _SOURCE_TAG_PATTERN.sub("", raw_answer).strip()
            return cleaned, []

        cited_indices: List[int] = []
        seen_indices = set()

        for match in _SOURCE_TAG_PATTERN.finditer(raw_answer):
            idx = int(match.group(1))
            if idx in lookup and idx not in seen_indices:
                seen_indices.add(idx)
                cited_indices.append(idx)

        def _replace_tag(match: re.Match) -> str:
            idx = int(match.group(1))
            if idx not in lookup:
                # Strip fabricated / out-of-range citation tags
                return ""
            chunk, _ = lookup[idx]
            short = self.short_filename(chunk.filename, max_len=26)
            return f"`[{short}, p. {chunk.page_number}]`"

        formatted_answer = _SOURCE_TAG_PATTERN.sub(_replace_tag, raw_answer)
        # Clean accidental double spaces left by stripped invalid tags
        formatted_answer = re.sub(r"[ \t]{2,}", " ", formatted_answer).strip()

        # Build verified citation objects in order of first appearance
        citations: List[Citation] = []
        target_indices = cited_indices
        if not target_indices and include_uncited_top:
            target_indices = list(lookup.keys())[: min(3, len(lookup))]

        for display_num, idx in enumerate(target_indices, start=1):
            chunk, score = lookup[idx]
            citations.append(
                Citation(
                    ref_number=display_num,
                    source_tag=f"S{idx}",
                    doc_id=chunk.doc_id,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    excerpt=self.format_excerpt(chunk.text),
                    score=score,
                )
            )

        return formatted_answer, citations


def format_file_size(num_bytes: int) -> str:
    """Human-readable file size (e.g. '1.4 MB')."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{size:.1f} GB"


def make_conversation_title(first_message: str, max_len: int = 40) -> str:
    """Derive a concise sidebar label from the first user prompt."""
    clean = re.sub(r"\s+", " ", (first_message or "").strip())
    if not clean:
        return "Untitled Reading"
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rsplit(" ", 1)[0].rstrip(" ,.;:?") + "…"
