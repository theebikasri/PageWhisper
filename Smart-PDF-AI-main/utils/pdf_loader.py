"""
Page-by-page PDF extraction powered by PyMuPDF.

Preserves original 1-based page numbers for every extracted page so downstream
chunks and citations always reference exact source pages.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Union

import pymupdf

from utils.config import DocumentProcessingError, get_logger

logger = get_logger("pagewhisper.pdf_loader")


@dataclass
class PageData:
    """Extracted text and metadata for a single PDF page."""

    page_number: int
    text: str
    char_count: int
    word_count: int


@dataclass
class DocumentData:
    """Structured representation of a processed PDF document."""

    doc_id: str
    filename: str
    file_size: int
    page_count: int
    pages: List[PageData] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def extracted_pages_count(self) -> int:
        return len(self.pages)

    @property
    def total_chars(self) -> int:
        return sum(p.char_count for p in self.pages)

    @property
    def total_words(self) -> int:
        return sum(p.word_count for p in self.pages)

    @property
    def full_text(self) -> str:
        """Combined text with clear page markers (useful for diagnostics/export)."""
        sections = [
            f"----- Page {p.page_number} -----\n{p.text}"
            for p in self.pages
        ]
        return "\n\n".join(sections)


class PDFLoader:
    """
    Handles PDF validation and page-by-page text extraction using PyMuPDF.
    """

    @staticmethod
    def compute_doc_id(file_bytes: bytes, filename: str) -> str:
        """Deterministic ID derived from file content + filename."""
        digest = hashlib.sha256(file_bytes).hexdigest()[:12]
        name_hash = hashlib.sha256(filename.encode("utf-8")).hexdigest()[:6]
        return f"{digest}-{name_hash}"

    @staticmethod
    def clean_page_text(raw_text: str) -> str:
        """
        Normalize extracted PDF text while preserving paragraph boundaries.
        """
        if not raw_text:
            return ""

        # Normalize line endings
        text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

        # Re-join words split by line-break hyphenation (e.g. "inter-\nnational")
        text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)

        # Collapse trailing spaces on lines
        text = re.sub(r"[ \t]+\n", "\n", text)

        # Collapse runs of 3+ newlines into double newline (paragraph break)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Collapse excessive horizontal spaces
        text = re.sub(r"[ \t]{2,}", " ", text)

        return text.strip()

    @staticmethod
    def _read_source(source: Union[bytes, str, Path, Any], filename: Optional[str] = None) -> tuple[bytes, str]:
        """Accept raw bytes, a file path, or a Streamlit UploadedFile."""
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                raise DocumentProcessingError(
                    f"File '{path.name}' could not be found.",
                    technical_detail=f"Path does not exist: {path}",
                )
            data = path.read_bytes()
            return data, filename or path.name

        if isinstance(source, (bytes, bytearray)):
            return bytes(source), filename or "document.pdf"

        # Streamlit UploadedFile or file-like object
        resolved_name = filename or getattr(source, "name", "document.pdf")
        if hasattr(source, "getvalue"):
            data = source.getvalue()
        elif hasattr(source, "read"):
            if hasattr(source, "seek"):
                source.seek(0)
            data = source.read()
            if hasattr(source, "seek"):
                source.seek(0)
        else:
            raise DocumentProcessingError(
                f"Unsupported file input for '{resolved_name}'.",
                technical_detail=f"Unexpected source type: {type(source).__name__}",
            )
        return bytes(data), resolved_name

    def extract_document(
        self,
        source: Union[bytes, str, Path, Any],
        filename: Optional[str] = None,
    ) -> DocumentData:
        """
        Extract text page by page from a PDF and return structured DocumentData.
        """
        file_bytes, resolved_name = self._read_source(source, filename=filename)

        if not file_bytes:
            raise DocumentProcessingError(
                f"'{resolved_name}' is empty and cannot be processed.",
                technical_detail="Uploaded PDF payload is 0 bytes.",
            )

        if not resolved_name.lower().endswith(".pdf") and not file_bytes.startswith(b"%PDF"):
            raise DocumentProcessingError(
                f"'{resolved_name}' does not appear to be a valid PDF file.",
                technical_detail="Missing .pdf extension and %PDF header.",
            )

        try:
            pdf = pymupdf.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            logger.error("PyMuPDF failed to open '%s': %s", resolved_name, exc)
            raise DocumentProcessingError(
                f"Unable to open '{resolved_name}'. The file may be corrupted or not a valid PDF.",
                technical_detail=f"{type(exc).__name__}: {exc}",
            ) from exc

        try:
            if pdf.is_encrypted and pdf.needs_pass:
                raise DocumentProcessingError(
                    f"'{resolved_name}' is password-protected. Please unlock it before uploading.",
                    technical_detail="PDF requires a decryption password.",
                )

            page_count = pdf.page_count
            if page_count == 0:
                raise DocumentProcessingError(
                    f"'{resolved_name}' contains no pages.",
                    technical_detail="pdf.page_count == 0",
                )

            pages: List[PageData] = []
            empty_pages: List[int] = []

            for idx in range(page_count):
                page = pdf.load_page(idx)
                raw_text = page.get_text("text", sort=True)
                cleaned = self.clean_page_text(raw_text)
                page_num = idx + 1

                if cleaned:
                    pages.append(
                        PageData(
                            page_number=page_num,
                            text=cleaned,
                            char_count=len(cleaned),
                            word_count=len(cleaned.split()),
                        )
                    )
                else:
                    empty_pages.append(page_num)

        except DocumentProcessingError:
            raise
        except Exception as exc:
            logger.error("Error extracting pages from '%s': %s", resolved_name, exc)
            raise DocumentProcessingError(
                f"An error occurred while reading pages from '{resolved_name}'.",
                technical_detail=f"{type(exc).__name__}: {exc}",
            ) from exc
        finally:
            pdf.close()

        if not pages:
            raise DocumentProcessingError(
                f"No selectable text was found in '{resolved_name}'. "
                "It may be a scanned image-only PDF.",
                technical_detail=f"0/{page_count} pages yielded extractable text.",
            )

        warnings: List[str] = []
        if empty_pages:
            preview = ", ".join(str(p) for p in empty_pages[:6])
            suffix = "..." if len(empty_pages) > 6 else ""
            warnings.append(
                f"{len(empty_pages)} page(s) had no extractable text (pages {preview}{suffix})."
            )

        doc_id = self.compute_doc_id(file_bytes, resolved_name)
        logger.info(
            "Extracted '%s' (%d/%d pages with text, %d chars).",
            resolved_name,
            len(pages),
            page_count,
            sum(p.char_count for p in pages),
        )

        return DocumentData(
            doc_id=doc_id,
            filename=resolved_name,
            file_size=len(file_bytes),
            page_count=page_count,
            pages=pages,
            warnings=warnings,
        )

    # Backward-compatible method signature from original Smart PDF AI
    def extract_text(self, uploaded_file: Any) -> dict:
        doc = self.extract_document(uploaded_file)
        return {
            "doc_id": doc.doc_id,
            "filename": doc.filename,
            "text": doc.full_text,
            "pages": doc.page_count,
            "page_items": doc.pages,
            "warnings": doc.warnings,
        }
