"""
Page-aware recursive text chunking for PageWhisper.

Splits text strictly within each PDF page so every chunk retains an exact
(doc_id, filename, page_number) provenance for accurate citations.
Zero external framework dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from utils.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from utils.pdf_loader import DocumentData


@dataclass
class TextChunk:
    """A single indexed passage with exact source document and page provenance."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)


class TextChunker:
    """
    Recursively splits text along natural boundaries (paragraphs, lines,
    sentences, words) with configurable overlap while keeping page boundaries
    intact.
    """

    DEFAULT_SEPARATORS: Sequence[str] = (
        "\n\n",
        "\n",
        ". ",
        "? ",
        "! ",
        "; ",
        ", ",
        " ",
        "",
    )

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = tuple(separators)

    def _split_recursive(self, text: str, separators: Sequence[str]) -> List[str]:
        """Split a string recursively until pieces fit within chunk_size."""
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        if not separators:
            # Hard character-level split fallback
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size - self.chunk_overlap)
                if text[i : i + self.chunk_size].strip()
            ]

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            return self._split_recursive(text, ())

        if sep not in text:
            return self._split_recursive(text, remaining_seps)

        raw_parts = text.split(sep)
        # Keep sentence punctuation attached to the preceding segment
        preserve_sep_suffix = sep in {". ", "? ", "! ", "; ", ", "}
        pieces: List[str] = []
        for idx, part in enumerate(raw_parts):
            if preserve_sep_suffix and idx < len(raw_parts) - 1:
                piece = part + sep.strip()
            else:
                piece = part
            if piece.strip():
                pieces.append(piece)

        joiner = " " if preserve_sep_suffix else sep
        merged = self._merge_pieces(pieces, joiner, remaining_seps)
        return merged

    def _merge_pieces(
        self,
        pieces: List[str],
        joiner: str,
        remaining_seps: Sequence[str],
    ) -> List[str]:
        """Greedily pack small pieces into overlapping chunks up to chunk_size."""
        chunks: List[str] = []
        current_parts: List[str] = []
        current_len = 0
        joiner_len = len(joiner)

        def flush_current() -> None:
            nonlocal current_parts, current_len
            if not current_parts:
                return
            combined = joiner.join(current_parts).strip()
            if combined:
                chunks.append(combined)

            # Retain trailing pieces that fit within chunk_overlap
            if self.chunk_overlap > 0 and len(current_parts) > 1:
                overlap_parts: List[str] = []
                overlap_len = 0
                for part in reversed(current_parts):
                    added = len(part) + (joiner_len if overlap_parts else 0)
                    if overlap_len + added <= self.chunk_overlap:
                        overlap_parts.insert(0, part)
                        overlap_len += added
                    else:
                        break
                current_parts = overlap_parts
                current_len = overlap_len
            else:
                current_parts = []
                current_len = 0

        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue

            # If a single piece exceeds chunk_size, recursively split it first
            if len(piece) > self.chunk_size:
                if current_parts:
                    flush_current()
                sub_chunks = self._split_recursive(piece, remaining_seps)
                chunks.extend(sub_chunks)
                current_parts = []
                current_len = 0
                continue

            projected = current_len + (joiner_len if current_parts else 0) + len(piece)
            if projected > self.chunk_size and current_parts:
                flush_current()
                # If overlap + new piece still exceeds chunk_size, reset overlap
                if current_parts and (current_len + joiner_len + len(piece) > self.chunk_size):
                    current_parts = []
                    current_len = 0

            current_parts.append(piece)
            current_len += (joiner_len if len(current_parts) > 1 else 0) + len(piece)

        if current_parts:
            combined = joiner.join(current_parts).strip()
            if combined:
                chunks.append(combined)

        return chunks

    def split_text(self, text: str) -> List[str]:
        """Split raw text into overlapping string chunks."""
        cleaned = (text or "").strip()
        if not cleaned:
            return []
        return self._split_recursive(cleaned, self.separators)

    def chunk_document(self, document: DocumentData) -> List[TextChunk]:
        """
        Split a DocumentData object page by page, guaranteeing each chunk maps
        to a single verified original page number.
        """
        chunks: List[TextChunk] = []
        running_index = 0

        for page in document.pages:
            page_pieces = self.split_text(page.text)
            for piece in page_pieces:
                chunks.append(
                    TextChunk(
                        chunk_id=f"{document.doc_id}:p{page.page_number}:c{running_index}",
                        doc_id=document.doc_id,
                        filename=document.filename,
                        page_number=page.page_number,
                        chunk_index=running_index,
                        text=piece,
                    )
                )
                running_index += 1

        return chunks
