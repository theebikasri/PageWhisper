"""
PageWhisper End-to-End Verification Suite.

Tests:
1. Multi-page PDF generation & PyMuPDF page-by-page extraction (incl. edge cases)
2. Page-aware recursive text chunking (strict page provenance)
3. FAISS cosine similarity search, multi-PDF filtering, balanced retrieval, & deletion
4. Citation parsing, page-number accuracy, & fabricated-tag rejection
5. Full PageWhisperEngine workflows (multi-PDF Q&A, follow-up questions, summary, comparison)
6. Live Gemini API tests (`gemini-embedding-001` + `gemini-3.8-flash`) when GEMINI_API_KEY is available
"""

from __future__ import annotations

import hashlib
import math
import sys
from typing import List, Optional, Sequence

import numpy as np
import pymupdf

from utils.chunking import TextChunker
from utils.config import (
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    DocumentProcessingError,
    PageWhisperError,
    load_api_key,
)
from utils.embeddings import EmbeddingModel
from utils.formatter import CitationFormatter
from utils.llm import GeminiLLM
from utils.pdf_loader import PDFLoader
from utils.rag_engine import PageWhisperEngine
from utils.vectordb import VectorDatabase


def make_pdf_bytes(pages_text: Sequence[str]) -> bytes:
    """Create a real in-memory multi-page PDF using PyMuPDF."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


class DeterministicTestEmbedder:
    """Bag-of-words hashed embedder for offline deterministic FAISS tests."""

    def __init__(self, dim: int = 128):
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in text.lower().split():
            clean = "".join(ch for ch in token if ch.isalnum())
            if not clean:
                continue
            h = int(hashlib.md5(clean.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else vec

    def create_embeddings(self, texts: Sequence[str], title: Optional[str] = None) -> np.ndarray:
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def create_query_embedding(self, query: str) -> np.ndarray:
        return self._encode_one(query)


class StubGroundedLLM:
    """Stub LLM verifying prompt structure and emitting grounded [S1] tags."""

    def __init__(self):
        self.calls: List[str] = []

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
    ) -> str:
        self.calls.append(prompt)
        if "STANDALONE QUERY:" in prompt:
            return "solar energy battery storage efficiency in Paper Alpha"
        if "Compare and contrast" in prompt:
            return (
                "Paper Alpha emphasizes lithium-iron-phosphate storage [S1], "
                "while Paper Beta focuses on solid-state thermal resilience [S2]."
            )
        if "executive-ready summary" in prompt:
            return "Overview: The manuscript covers renewable microgrids [S1] and storage metrics [S2]."
        return (
            "According to the indexed passages, the microgrid achieved 94.2% efficiency [S1]. "
            "Ignored hallucinated tag test [S99]."
        )


def test_pdf_loader() -> tuple[bytes, bytes]:
    print("[1/6] Testing PyMuPDF page-by-page extraction & error handling...")
    loader = PDFLoader()

    pdf_a = make_pdf_bytes(
        [
            "Paper Alpha Abstract: Solar microgrids improve rural energy reliability across coastal towns.",
            "Methodology on Page Two: We tested lithium iron phosphate battery storage achieving 94.2% round-trip efficiency.",
            "",  # Intentional blank page to verify warning + preserved numbering
            "Conclusions on Page Four: Deployment costs dropped by 28 percent over three years.",
        ]
    )
    pdf_b = make_pdf_bytes(
        [
            "Paper Beta Introduction: Solid-state electrolytes provide superior thermal resilience for grid storage.",
            "Results on Page Two: Thermal runaway threshold exceeded 210 degrees Celsius in laboratory tests.",
        ]
    )

    doc_a = loader.extract_document(pdf_a, filename="Paper_Alpha.pdf")
    assert doc_a.page_count == 4, f"Expected 4 pages, got {doc_a.page_count}"
    assert [p.page_number for p in doc_a.pages] == [1, 2, 4], "Original page numbers must be preserved across blank pages"
    assert len(doc_a.warnings) == 1, "Blank page warning should be reported"
    assert "94.2%" in doc_a.pages[1].text

    doc_b = loader.extract_document(pdf_b, filename="Paper_Beta.pdf")
    assert doc_b.page_count == 2
    assert [p.page_number for p in doc_b.pages] == [1, 2]

    # Verify invalid/corrupted PDF raises clean DocumentProcessingError
    try:
        loader.extract_document(b"not a real pdf", filename="broken.pdf")
        raise AssertionError("Corrupted PDF should raise DocumentProcessingError")
    except DocumentProcessingError:
        pass

    # Verify empty/scanned PDF raises DocumentProcessingError
    try:
        loader.extract_document(make_pdf_bytes([""]), filename="scanned.pdf")
        raise AssertionError("Blank PDF should raise DocumentProcessingError")
    except DocumentProcessingError:
        pass

    print("  PASS: Page-by-page extraction, blank-page preservation, and invalid-PDF errors verified.")
    return pdf_a, pdf_b


def test_chunking_and_vectordb(pdf_a: bytes, pdf_b: bytes) -> None:
    print("[2/6] Testing page-aware chunking & FAISS retrieval / deletion...")
    loader = PDFLoader()
    chunker = TextChunker(chunk_size=120, chunk_overlap=25)
    embedder = DeterministicTestEmbedder()
    vdb = VectorDatabase()

    doc_a = loader.extract_document(pdf_a, filename="Paper_Alpha.pdf")
    doc_b = loader.extract_document(pdf_b, filename="Paper_Beta.pdf")

    chunks_a = chunker.chunk_document(doc_a)
    chunks_b = chunker.chunk_document(doc_b)
    assert all(c.filename == "Paper_Alpha.pdf" for c in chunks_a)
    assert all(c.page_number in (1, 2, 4) for c in chunks_a)

    vdb.add_document(doc_a.doc_id, chunks_a, embedder.create_embeddings([c.text for c in chunks_a]))
    vdb.add_document(doc_b.doc_id, chunks_b, embedder.create_embeddings([c.text for c in chunks_b]))
    assert vdb.total_chunks == len(chunks_a) + len(chunks_b)

    # Search with top_k larger than corpus (regression test for FAISS -1 bug)
    q_vec = embedder.create_query_embedding("lithium iron phosphate battery storage efficiency")
    hits = vdb.search(q_vec, top_k=50, min_score=0.01)
    assert len(hits) <= vdb.total_chunks
    assert hits[0].chunk.filename == "Paper_Alpha.pdf"
    assert hits[0].chunk.page_number == 2

    # Balanced multi-doc retrieval must include both documents
    bal = vdb.search_balanced_multi_doc(q_vec, doc_ids=[doc_a.doc_id, doc_b.doc_id], per_doc_k=2, min_score=0.0)
    retrieved_files = {r.chunk.filename for r in bal}
    assert retrieved_files == {"Paper_Alpha.pdf", "Paper_Beta.pdf"}, f"Expected both docs, got {retrieved_files}"

    # Document deletion must remove only Paper_Alpha without re-embedding Paper_Beta
    assert vdb.remove_document(doc_a.doc_id) is True
    assert vdb.total_chunks == len(chunks_b)
    assert all(c.filename == "Paper_Beta.pdf" for c in vdb.chunks)
    print("  PASS: Page-aware chunking, FAISS cosine search, multi-doc balance, and deletion verified.")


def test_citation_formatter() -> None:
    print("[3/6] Testing strict citation parsing & anti-fabrication guard...")
    loader = PDFLoader()
    chunker = TextChunker()
    doc = loader.extract_document(
        make_pdf_bytes(["First page text.", "Second page contains the exact figure 42."]),
        filename="Annual_Report_2026.pdf",
    )
    chunks = chunker.chunk_document(doc)
    formatter = CitationFormatter()

    formatted, citations = formatter.parse_and_format(
        raw_answer="The key figure is 42 [S2], while fabricated source [S99] should vanish.",
        sources=chunks,
    )
    assert "[Annual_Report_2026, p. 2]" in formatted
    assert "[S99]" not in formatted
    assert len(citations) == 1
    assert citations[0].filename == "Annual_Report_2026.pdf"
    assert citations[0].page_number == 2
    assert "42" in citations[0].excerpt
    print("  PASS: Verified page citations mapped accurately and fabricated tags stripped.")


def test_engine_workflows(pdf_a: bytes, pdf_b: bytes) -> None:
    print("[4/6] Testing PageWhisperEngine (multi-PDF Q&A, follow-up, summary, comparison)...")
    stub_llm = StubGroundedLLM()
    engine = PageWhisperEngine(
        api_key="offline-test-token",
        embedding_model=DeterministicTestEmbedder(),
        llm=stub_llm,
    )

    rep_a = engine.ingest_pdf(pdf_a, filename="Paper_Alpha.pdf")
    rep_a_dup = engine.ingest_pdf(pdf_a, filename="Paper_Alpha.pdf")
    rep_b = engine.ingest_pdf(pdf_b, filename="Paper_Beta.pdf")

    assert not rep_a.skipped_duplicate
    assert rep_a_dup.skipped_duplicate
    assert len(engine.document_list) == 2

    # Q&A turn 1
    ans1 = engine.answer_question("What was the battery storage efficiency?")
    assert ans1.citations, "Expected at least one verified citation"
    assert ans1.citations[0].filename == "Paper_Alpha.pdf"
    assert ans1.citations[0].page_number == 2
    assert "[S99]" not in ans1.answer

    # Follow-up turn 2 (triggers query contextualization)
    history = [
        {"role": "user", "content": "Tell me about Paper Alpha battery storage."},
        {"role": "assistant", "content": ans1.answer},
    ]
    ans2 = engine.answer_question("What about its efficiency?", chat_history=history)
    assert "Paper Alpha" in ans2.search_query
    assert ans2.citations

    # Summarization
    summary = engine.summarize_documents(doc_ids=[rep_a.document.doc_id])
    assert summary.mode == "summary"
    assert summary.citations

    # Multi-document comparison
    comparison = engine.compare_documents()
    assert comparison.mode == "compare"
    assert len(comparison.citations) >= 1

    # Document deletion
    assert engine.remove_document(rep_a.document.doc_id) is True
    assert len(engine.document_list) == 1
    print("  PASS: Multi-PDF ingestion, deduplication, follow-ups, summary, comparison, and deletion verified.")


def test_streamlit_headless_app() -> None:
    print("[5/6] Testing Streamlit app headless load via AppTest...")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app.py", default_timeout=15)
    at.run()
    assert not at.exception, f"Streamlit app raised exceptions: {at.exception}"
    print("  PASS: app.py rendered cleanly in headless Streamlit AppTest with zero exceptions.")


def test_live_gemini_api(pdf_a: bytes, pdf_b: bytes) -> None:
    print(f"[6/6] Checking live Gemini API integration ({EMBEDDING_MODEL} & {GENERATION_MODEL})...")
    api_key = load_api_key()
    if not api_key:
        print(
            "  BLOCKED (expected if .env is absent): GEMINI_API_KEY is not configured in `.env` "
            "or environment variables. Live embedding and generation calls were not executed."
        )
        return

    try:
        engine = PageWhisperEngine(api_key=api_key)
        ok_emb, msg_emb = engine.embedding_model.check_availability()
        ok_llm, msg_llm = engine.llm.check_availability()
        print(f"  Embedding model ({EMBEDDING_MODEL}): {'OK' if ok_emb else 'FAILED'} ({msg_emb})")
        print(f"  Generation model ({GENERATION_MODEL}): {'OK' if ok_llm else 'FAILED'} ({msg_llm})")

        if not (ok_emb and ok_llm):
            print("  BLOCKED: One or more Gemini models could not be reached.")
            return

        report_a = engine.ingest_pdf(pdf_a, filename="Paper_Alpha.pdf")
        report_b = engine.ingest_pdf(pdf_b, filename="Paper_Beta.pdf")
        assert report_a.embedding_dim > 0
        assert report_b.embedding_dim == report_a.embedding_dim

        # Live single-fact Q&A with page citation
        result = engine.answer_question("What round-trip efficiency did lithium iron phosphate battery storage achieve?")
        assert "94.2" in result.answer, f"Expected 94.2 in answer, got: {result.answer}"
        assert result.citations, "Expected at least one verified citation"
        assert any(c.filename == "Paper_Alpha.pdf" and c.page_number == 2 for c in result.citations), (
            f"Expected Paper_Alpha.pdf page 2 citation, got: {result.citations}"
        )

        # Live multi-PDF follow-up & cross-document question
        history = [
            {"role": "user", "content": "What round-trip efficiency did lithium iron phosphate battery storage achieve?"},
            {"role": "assistant", "content": result.answer},
        ]
        result_multi = engine.answer_question(
            "Compare that with the thermal runaway threshold reported in Paper Beta.",
            chat_history=history,
        )
        assert "210" in result_multi.answer, f"Expected 210 in multi-doc answer, got: {result_multi.answer}"
        cited_docs = {c.filename for c in result_multi.citations}
        assert "Paper_Beta.pdf" in cited_docs, f"Expected Paper_Beta.pdf in citations, got: {cited_docs}"

        print(
            f"  PASS: Live {EMBEDDING_MODEL} (dim={report_a.embedding_dim}) + "
            f"{GENERATION_MODEL} multi-PDF Q&A and page-level citations verified!"
        )
    except PageWhisperError as err:
        print(f"  BLOCKED: Live Gemini API call failed — {err.user_message}")
        print(f"           Technical cause: {err.technical_detail}")


def main() -> int:
    pdf_a, pdf_b = test_pdf_loader()
    test_chunking_and_vectordb(pdf_a, pdf_b)
    test_citation_formatter()
    test_engine_workflows(pdf_a, pdf_b)
    test_streamlit_headless_app()
    test_live_gemini_api(pdf_a, pdf_b)
    print("\nAll executable PageWhisper checks completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
