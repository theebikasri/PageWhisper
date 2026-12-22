"""
Core PageWhisper RAG orchestration engine.

Coordinates PDF ingestion, page-aware chunking, Gemini embeddings
(`gemini-embedding-001`), FAISS retrieval, follow-up query contextualization,
grounded answer generation (`gemini-3.8-flash`), document summarization,
multi-document comparison, and verified citation formatting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from utils.chunking import TextChunk, TextChunker
from utils.config import (
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    DocumentProcessingError,
    get_logger,
    load_api_key,
)
from utils.embeddings import EmbeddingModel
from utils.formatter import Citation, CitationFormatter
from utils.llm import GeminiLLM
from utils.pdf_loader import DocumentData, PDFLoader
from utils.prompt_builder import PromptBuilder
from utils.vectordb import SearchResult, VectorDatabase

logger = get_logger("pagewhisper.engine")


@dataclass
class IngestionReport:
    """Result returned after attempting to ingest a PDF document."""

    document: DocumentData
    chunk_count: int
    embedding_dim: int
    skipped_duplicate: bool = False
    warnings: List[str] = field(default_factory=list)


@dataclass
class AnswerResult:
    """Structured response produced by Q&A, summarization, or comparison."""

    answer: str
    citations: List[Citation] = field(default_factory=list)
    retrieved_chunks: List[SearchResult] = field(default_factory=list)
    search_query: str = ""
    mode: str = "qa"


class PageWhisperEngine:
    """Stateful RAG engine managing a user's active document library."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        pdf_loader: Optional[PDFLoader] = None,
        chunker: Optional[TextChunker] = None,
        embedding_model: Optional[EmbeddingModel] = None,
        vector_db: Optional[VectorDatabase] = None,
        llm: Optional[GeminiLLM] = None,
        prompt_builder: Optional[PromptBuilder] = None,
        formatter: Optional[CitationFormatter] = None,
    ):
        resolved_key = api_key if api_key is not None else load_api_key()
        self.api_key = resolved_key

        self.pdf_loader = pdf_loader or PDFLoader()
        self.chunker = chunker or TextChunker()
        self.embedding_model = embedding_model or EmbeddingModel(
            api_key=resolved_key,
            model_name=EMBEDDING_MODEL,
        )
        self.vector_db = vector_db or VectorDatabase()
        self.llm = llm or GeminiLLM(
            api_key=resolved_key,
            model_name=GENERATION_MODEL,
        )
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.formatter = formatter or CitationFormatter()

        self.documents: Dict[str, DocumentData] = {}

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    @property
    def document_list(self) -> List[DocumentData]:
        return list(self.documents.values())

    @property
    def is_ready(self) -> bool:
        return bool(self.documents) and self.vector_db.is_ready

    def get_document_chunk_count(self, doc_id: str) -> int:
        return len(self.vector_db.get_document_chunks(doc_id))

    def ingest_pdf(
        self,
        source: Any,
        filename: Optional[str] = None,
    ) -> IngestionReport:
        """
        Extract, chunk (page-by-page), embed, and index a PDF.
        Automatically skips already-indexed identical documents.
        """
        doc = self.pdf_loader.extract_document(source, filename=filename)

        if doc.doc_id in self.documents:
            existing_chunks = self.vector_db.get_document_chunks(doc.doc_id)
            return IngestionReport(
                document=self.documents[doc.doc_id],
                chunk_count=len(existing_chunks),
                embedding_dim=self.vector_db.dimension or 0,
                skipped_duplicate=True,
                warnings=doc.warnings,
            )

        chunks = self.chunker.chunk_document(doc)
        if not chunks:
            raise DocumentProcessingError(
                f"No indexable text chunks could be created from '{doc.filename}'.",
                technical_detail="chunk_document returned 0 chunks.",
            )

        texts = [c.text for c in chunks]
        embeddings = self.embedding_model.create_embeddings(texts, title=doc.filename)
        self.vector_db.add_document(doc.doc_id, chunks, embeddings)
        self.documents[doc.doc_id] = doc

        return IngestionReport(
            document=doc,
            chunk_count=len(chunks),
            embedding_dim=int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
            skipped_duplicate=False,
            warnings=doc.warnings,
        )

    def remove_document(self, doc_id: str) -> bool:
        """Delete a document from both metadata store and FAISS index."""
        existed = doc_id in self.documents
        self.documents.pop(doc_id, None)
        removed_vec = self.vector_db.remove_document(doc_id)
        return existed or removed_vec

    def clear_documents(self) -> None:
        """Remove all indexed documents."""
        self.documents.clear()
        self.vector_db.clear()

    def _contextualize_query(
        self,
        question: str,
        chat_history: Sequence[Dict[str, str]],
    ) -> str:
        """
        When conversation history exists and the question looks like a short or
        referential follow-up, rewrite it into a standalone retrieval query.
        """
        if not chat_history:
            return question

        q_lower = question.lower()
        referential_markers = (
            " it", " its", " they", " them", " their", " this", " that",
            " these", " those", " above", " previous", " earlier", " more about",
            " elaborate", " explain further", " what about", " how about",
            " compare them", " both", " second one", " first one",
        )
        looks_followup = len(question.split()) <= 10 or any(
            marker in f" {q_lower}" for marker in referential_markers
        )
        if not looks_followup:
            return question

        try:
            rewrite_prompt = self.prompt_builder.build_query_rewrite_prompt(
                question=question,
                chat_history=chat_history,
            )
            rewritten = self.llm.generate(
                prompt=rewrite_prompt,
                temperature=0.0,
                max_output_tokens=160,
            ).strip()
            if rewritten and len(rewritten) <= 400:
                logger.info("Contextualized follow-up query: '%s' -> '%s'", question, rewritten)
                return rewritten
        except Exception as exc:
            # Never fail the user's question just because optional rewrite failed
            logger.warning("Query rewrite skipped due to error: %s", exc)

        return question

    def answer_question(
        self,
        question: str,
        chat_history: Sequence[Dict[str, str]] = (),
        doc_ids: Optional[Sequence[str]] = None,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SIMILARITY,
    ) -> AnswerResult:
        """
        Execute the full RAG loop:
        follow-up contextualization -> query embedding -> FAISS search ->
        grounded Gemini generation -> strict citation verification.
        """
        if not self.is_ready:
            return AnswerResult(
                answer="Please upload at least one PDF document in the sidebar before asking questions.",
                citations=[],
                retrieved_chunks=[],
                search_query=question,
                mode="qa",
            )

        selected_ids = list(doc_ids) if doc_ids else list(self.documents.keys())
        active_names = [
            self.documents[d].filename for d in selected_ids if d in self.documents
        ]

        search_query = self._contextualize_query(question, chat_history)
        query_embedding = self.embedding_model.create_query_embedding(search_query)

        # If querying across multiple documents and comparing/synthesizing, balance coverage
        q_lower = question.lower()
        wants_comparison = len(selected_ids) >= 2 and any(
            kw in q_lower
            for kw in ("compare", "contrast", "difference", "differences", "versus", "vs", "both", "across")
        )

        if wants_comparison:
            results = self.vector_db.search_balanced_multi_doc(
                query_embedding=query_embedding,
                doc_ids=selected_ids,
                per_doc_k=max(2, top_k // len(selected_ids) + 1),
                min_score=min(min_score, 0.15),
            )
        else:
            results = self.vector_db.search(
                query_embedding=query_embedding,
                top_k=top_k,
                doc_ids=selected_ids,
                min_score=min_score,
            )

        if not results:
            return AnswerResult(
                answer=(
                    "I could not find passages in your uploaded documents that are "
                    "relevant enough to answer that question reliably. Try rephrasing "
                    "your question or checking which documents are selected."
                ),
                citations=[],
                retrieved_chunks=[],
                search_query=search_query,
                mode="qa",
            )

        prompt = self.prompt_builder.build_qa_prompt(
            question=question,
            results=results,
            chat_history=chat_history,
            active_doc_names=active_names,
        )
        raw_answer = self.llm.generate(
            prompt=prompt,
            system_instruction=PromptBuilder.SYSTEM_INSTRUCTION,
            temperature=0.2,
        )

        # Detect explicit refusal / "not found" responses so we don't attach misleading citations
        not_found_phrases = (
            "do not contain",
            "does not contain",
            "not mentioned in the uploaded",
            "couldn't find that information",
            "could not find that information",
            "no information in the provided",
        )
        is_not_found = any(p in raw_answer.lower() for p in not_found_phrases)

        formatted_answer, citations = self.formatter.parse_and_format(
            raw_answer=raw_answer,
            sources=results,
            include_uncited_top=not is_not_found,
        )

        return AnswerResult(
            answer=formatted_answer,
            citations=citations,
            retrieved_chunks=results,
            search_query=search_query,
            mode="qa",
        )

    def summarize_documents(
        self,
        doc_ids: Optional[Sequence[str]] = None,
        max_chunks: int = 12,
    ) -> AnswerResult:
        """
        Generate a grounded summary with page-level citations by sampling
        representative chunks evenly across the selected document(s).
        """
        if not self.is_ready:
            return AnswerResult(
                answer="Upload at least one PDF document to generate a summary.",
                mode="summary",
            )

        selected_ids = list(doc_ids) if doc_ids else list(self.documents.keys())
        selected_docs = [self.documents[d] for d in selected_ids if d in self.documents]
        if not selected_docs:
            return AnswerResult(
                answer="No matching documents found to summarize.",
                mode="summary",
            )

        per_doc_budget = max(2, max_chunks // len(selected_docs))
        sampled_chunks: List[TextChunk] = []

        for doc in selected_docs:
            doc_chunks = self.vector_db.get_document_chunks(doc.doc_id)
            if len(doc_chunks) <= per_doc_budget:
                sampled_chunks.extend(doc_chunks)
            else:
                # Evenly sample across beginning, middle, and end of the document
                step = (len(doc_chunks) - 1) / (per_doc_budget - 1)
                indices = sorted({round(i * step) for i in range(per_doc_budget)})
                sampled_chunks.extend(doc_chunks[i] for i in indices)

        doc_names = [d.filename for d in selected_docs]
        prompt = self.prompt_builder.build_summary_prompt(sampled_chunks, doc_names)
        raw_summary = self.llm.generate(
            prompt=prompt,
            system_instruction=PromptBuilder.SYSTEM_INSTRUCTION,
            temperature=0.25,
            max_output_tokens=2200,
        )

        formatted, citations = self.formatter.parse_and_format(
            raw_answer=raw_summary,
            sources=sampled_chunks,
            include_uncited_top=True,
        )
        return AnswerResult(
            answer=formatted,
            citations=citations,
            retrieved_chunks=[SearchResult(chunk=c, score=1.0) for c in sampled_chunks],
            search_query="Document summary",
            mode="summary",
        )

    def compare_documents(
        self,
        doc_ids: Optional[Sequence[str]] = None,
        focus_question: str = "",
        per_doc_k: int = 4,
    ) -> AnswerResult:
        """
        Compare two or more uploaded PDFs (e.g. research papers or reports)
        with balanced multi-document retrieval and verified page citations.
        """
        selected_ids = list(doc_ids) if doc_ids else list(self.documents.keys())
        selected_docs = [self.documents[d] for d in selected_ids if d in self.documents]

        if len(selected_docs) < 2:
            return AnswerResult(
                answer="Please upload and select at least **2 PDF documents** to run a comparison.",
                mode="compare",
            )

        comparison_query = (
            focus_question.strip()
            if focus_question.strip()
            else "main objectives methodology key findings results conclusions and limitations"
        )
        query_embedding = self.embedding_model.create_query_embedding(comparison_query)
        results = self.vector_db.search_balanced_multi_doc(
            query_embedding=query_embedding,
            doc_ids=[d.doc_id for d in selected_docs],
            per_doc_k=per_doc_k,
            min_score=0.10,
        )

        # Fallback: ensure every selected document contributes at least its opening chunks
        present_doc_ids = {r.chunk.doc_id for r in results}
        for doc in selected_docs:
            if doc.doc_id not in present_doc_ids:
                for ch in self.vector_db.get_document_chunks(doc.doc_id)[:2]:
                    results.append(SearchResult(chunk=ch, score=0.5))

        doc_names = [d.filename for d in selected_docs]
        prompt = self.prompt_builder.build_comparison_prompt(
            results=results,
            doc_names=doc_names,
            focus_question=focus_question,
        )
        raw_comparison = self.llm.generate(
            prompt=prompt,
            system_instruction=PromptBuilder.SYSTEM_INSTRUCTION,
            temperature=0.25,
            max_output_tokens=2400,
        )

        formatted, citations = self.formatter.parse_and_format(
            raw_answer=raw_comparison,
            sources=results,
            include_uncited_top=True,
        )
        return AnswerResult(
            answer=formatted,
            citations=citations,
            retrieved_chunks=results,
            search_query=comparison_query,
            mode="compare",
        )
