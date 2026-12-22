"""
PageWhisper — Where every page has a story to tell.

Streamlit application entry point featuring a vintage-library-inspired UI,
multi-PDF RAG with Gemini (`gemini-embedding-001` + `gemini-3.8-flash`),
FAISS cosine search, verified page-level citations, document summarization,
research paper comparison, and multi-conversation history.
"""

from __future__ import annotations

import html
import uuid
from datetime import datetime
from typing import Dict, List, Optional

import streamlit as st

from utils.config import (
    APP_NAME,
    APP_TAGLINE,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
    PageWhisperError,
    get_logger,
    load_api_key,
)
from utils.formatter import Citation, format_file_size, make_conversation_title
from utils.prompt_builder import PromptBuilder
from utils.rag_engine import AnswerResult, PageWhisperEngine
from utils.styles import (
    PAGEWHISPER_CSS,
    render_brand_header,
    render_citation_card,
    render_citation_pills,
    render_doc_card,
    render_welcome_hero,
)

logger = get_logger("pagewhisper.app")

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{APP_NAME} — {APP_TAGLINE}",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(PAGEWHISPER_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def _new_conversation() -> dict:
    return {
        "id": uuid.uuid4().hex[:8],
        "title": "New Reading",
        "created_at": datetime.now().strftime("%H:%M"),
        "messages": [],
    }


def init_session_state() -> None:
    if "engine" not in st.session_state:
        api_key = load_api_key()
        st.session_state.engine = PageWhisperEngine(api_key=api_key)

    if "conversations" not in st.session_state:
        first_convo = _new_conversation()
        st.session_state.conversations = {first_convo["id"]: first_convo}
        st.session_state.active_convo_id = first_convo["id"]

    if "active_convo_id" not in st.session_state:
        first_convo = _new_conversation()
        st.session_state.conversations[first_convo["id"]] = first_convo
        st.session_state.active_convo_id = first_convo["id"]

    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    if "selected_doc_ids" not in st.session_state:
        st.session_state.selected_doc_ids = []

    if "pending_action" not in st.session_state:
        st.session_state.pending_action = None

    if "upload_notices" not in st.session_state:
        st.session_state.upload_notices = []

    if "developer_mode" not in st.session_state:
        st.session_state.developer_mode = False


init_session_state()

engine: PageWhisperEngine = st.session_state.engine


def get_active_conversation() -> dict:
    cid = st.session_state.active_convo_id
    if cid not in st.session_state.conversations:
        convo = _new_conversation()
        st.session_state.conversations[convo["id"]] = convo
        st.session_state.active_convo_id = convo["id"]
        return convo
    return st.session_state.conversations[cid]


def start_new_conversation() -> None:
    active = get_active_conversation()
    # Reuse current empty conversation instead of piling up blank entries
    if not active["messages"]:
        return
    convo = _new_conversation()
    st.session_state.conversations[convo["id"]] = convo
    st.session_state.active_convo_id = convo["id"]


def delete_conversation(convo_id: str) -> None:
    st.session_state.conversations.pop(convo_id, None)
    if not st.session_state.conversations:
        convo = _new_conversation()
        st.session_state.conversations[convo["id"]] = convo
        st.session_state.active_convo_id = convo["id"]
    elif st.session_state.active_convo_id == convo_id:
        st.session_state.active_convo_id = next(iter(st.session_state.conversations))


def serialize_citations(citations: List[Citation]) -> List[dict]:
    return [
        {
            "ref_number": c.ref_number,
            "source_tag": c.source_tag,
            "doc_id": c.doc_id,
            "filename": c.filename,
            "page_number": c.page_number,
            "excerpt": c.excerpt,
            "score": c.score,
        }
        for c in citations
    ]


def deserialize_citations(items: List[dict]) -> List[Citation]:
    return [Citation(**item) for item in items]


def render_message_citations(citations: List[Citation], mode: str = "qa") -> None:
    if not citations:
        return
    st.markdown(render_citation_pills(citations), unsafe_allow_html=True)
    label = f"Source Citations & Supporting Passages ({len(citations)})"
    with st.expander(label, expanded=False):
        show_score = mode != "summary"
        for cite in citations:
            st.markdown(
                render_citation_card(cite, show_score=show_score),
                unsafe_allow_html=True,
            )


def get_effective_doc_ids() -> List[str]:
    """Return active document scope (all docs if none explicitly filtered)."""
    available = set(engine.documents.keys())
    selected = [d for d in st.session_state.selected_doc_ids if d in available]
    return selected if selected else list(engine.documents.keys())


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(render_brand_header(api_ready=engine.has_api_key), unsafe_allow_html=True)

    # New Conversation Button
    if st.button("✦  New Conversation", use_container_width=True, type="primary"):
        start_new_conversation()
        st.rerun()

    # PDF Upload Section
    st.markdown('<div class="pw-section-label">Add Manuscripts (PDF)</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=f"pdf_uploader_{st.session_state.uploader_key}",
        help="Upload one or more text-based PDFs. Each page is indexed individually for accurate citations.",
    )

    if uploaded_files:
        notices: List[tuple[str, str]] = []
        with st.status(f"Indexing {len(uploaded_files)} PDF(s)...", expanded=True) as status:
            success_count = 0
            for uploaded in uploaded_files:
                st.write(f"Reading **{uploaded.name}** page by page…")
                try:
                    report = engine.ingest_pdf(uploaded)
                    if report.skipped_duplicate:
                        notices.append(("info", f"'{report.document.filename}' is already in your library."))
                    else:
                        success_count += 1
                        notices.append(
                            (
                                "success",
                                f"Indexed '{report.document.filename}' "
                                f"({report.document.extracted_pages_count} pages, {report.chunk_count} chunks).",
                            )
                        )
                    for warn in report.warnings:
                        notices.append(("warning", f"{report.document.filename}: {warn}"))
                except PageWhisperError as err:
                    logger.error("PDF ingestion error for '%s': %s", uploaded.name, err.technical_detail)
                    notices.append(("error", err.user_message))
                except Exception as exc:
                    logger.exception("Unexpected ingestion failure for '%s': %s", uploaded.name, exc)
                    notices.append(
                        (
                            "error",
                            f"Could not process '{uploaded.name}'. Please check the file and logs.",
                        )
                    )

            status.update(
                label=f"Library updated ({success_count} new document(s) indexed)",
                state="complete",
                expanded=False,
            )

        st.session_state.upload_notices = notices
        # Reset uploader widget so deleted docs are not re-ingested on rerun
        st.session_state.uploader_key += 1
        st.rerun()

    # Display recent upload notices cleanly
    if st.session_state.upload_notices:
        for level, msg in st.session_state.upload_notices:
            if level == "success":
                st.success(msg)
            elif level == "info":
                st.info(msg)
            elif level == "warning":
                st.warning(msg)
            else:
                st.error(msg)
        st.session_state.upload_notices = []

    # Uploaded Document Library Management
    docs = engine.document_list
    st.markdown(
        f'<div class="pw-section-label">Document Library ({len(docs)})</div>',
        unsafe_allow_html=True,
    )

    if not docs:
        st.caption("No documents indexed yet. Drop PDFs above to get started.")
    else:
        for doc in docs:
            chunk_cnt = engine.get_document_chunk_count(doc.doc_id)
            col_info, col_del = st.columns([0.82, 0.18], vertical_alignment="center")
            with col_info:
                st.markdown(
                    render_doc_card(
                        filename=doc.filename,
                        page_count=doc.page_count,
                        chunk_count=chunk_cnt,
                        size_label=format_file_size(doc.file_size),
                    ),
                    unsafe_allow_html=True,
                )
            with col_del:
                if st.button(
                    "✕",
                    key=f"del_doc_{doc.doc_id}",
                    help=f"Remove {doc.filename}",
                ):
                    engine.remove_document(doc.doc_id)
                    st.session_state.selected_doc_ids = [
                        d for d in st.session_state.selected_doc_ids if d != doc.doc_id
                    ]
                    st.rerun()

        # Document Scope Selector when 2+ documents are present
        if len(docs) >= 2:
            doc_options = {d.doc_id: d.filename for d in docs}
            valid_defaults = [d for d in st.session_state.selected_doc_ids if d in doc_options]
            chosen = st.multiselect(
                "Focus scope (leave empty for all)",
                options=list(doc_options.keys()),
                default=valid_defaults,
                format_func=lambda did: doc_options[did],
                placeholder="All uploaded documents",
            )
            st.session_state.selected_doc_ids = chosen

        # Quick Library Actions
        st.markdown('<div class="pw-section-label">Study Tools</div>', unsafe_allow_html=True)
        act_col1, act_col2 = st.columns(2)
        with act_col1:
            if st.button("Summarize", use_container_width=True, help="Summarize selected or all PDFs"):
                st.session_state.pending_action = {"type": "summarize"}
                st.rerun()
        with act_col2:
            compare_disabled = len(get_effective_doc_ids()) < 2
            if st.button(
                "Compare",
                use_container_width=True,
                disabled=compare_disabled,
                help="Upload at least 2 PDFs to compare papers or reports",
            ):
                st.session_state.pending_action = {"type": "compare"}
                st.rerun()

        if st.button("Clear All Documents", use_container_width=True):
            engine.clear_documents()
            st.session_state.selected_doc_ids = []
            st.rerun()

    # Recent Conversations
    st.markdown('<div class="pw-section-label">Recent Conversations</div>', unsafe_allow_html=True)
    convo_items = list(reversed(list(st.session_state.conversations.values())))
    for convo in convo_items:
        is_active = convo["id"] == st.session_state.active_convo_id
        msg_count = len(convo["messages"])
        prefix = "◆ " if is_active else "◇ "
        label = f"{prefix}{convo['title']}"
        if msg_count:
            label = f"{label} ({msg_count // 2 or 1})"

        c_btn, c_del = st.columns([0.84, 0.16], vertical_alignment="center")
        with c_btn:
            if st.button(
                label,
                key=f"open_convo_{convo['id']}",
                use_container_width=True,
            ):
                st.session_state.active_convo_id = convo["id"]
                st.rerun()
        with c_del:
            if len(st.session_state.conversations) > 1 or msg_count > 0:
                if st.button(
                    "✕",
                    key=f"del_convo_{convo['id']}",
                    help="Delete conversation",
                ):
                    delete_conversation(convo["id"])
                    st.rerun()

    # Diagnostics toggle (modernized Developer Mode)
    st.markdown("---")
    st.session_state.developer_mode = st.toggle(
        "RAG Diagnostics",
        value=st.session_state.developer_mode,
        help="Inspect active models, chunk counts, embedding dimension, and retrieval scores.",
    )
    if st.session_state.developer_mode:
        st.caption(
            f"**Embedding:** `{EMBEDDING_MODEL}`  \n"
            f"**LLM:** `{GENERATION_MODEL}`  \n"
            f"**Indexed Chunks:** `{engine.vector_db.total_chunks}`  \n"
            f"**Vector Dim:** `{engine.vector_db.dimension or '—'}`"
        )


# ---------------------------------------------------------------------------
# Main Reading Room Canvas
# ---------------------------------------------------------------------------
active_convo = get_active_conversation()
docs = engine.document_list
total_pages = sum(d.page_count for d in docs)
total_chunks = engine.vector_db.total_chunks

# Missing API Key Guidance Banner
if not engine.has_api_key:
    st.warning(
        "**Gemini API key not detected.** Create or update a `.env` file in the project root "
        "with `GEMINI_API_KEY=your_api_key` and reload the app to enable embeddings and answers."
    )

# Welcome Screen vs. Active Conversation Header
if not active_convo["messages"]:
    st.markdown(
        render_welcome_hero(
            doc_count=len(docs),
            total_pages=total_pages,
            total_chunks=total_chunks,
        ),
        unsafe_allow_html=True,
    )

    suggested = PromptBuilder.build_suggested_questions(docs)
    st.markdown('<div class="pw-prompts-heading">Suggested Inquiries</div>', unsafe_allow_html=True)

    row1 = st.columns(2)
    row2 = st.columns(2)
    card_slots = [row1[0], row1[1], row2[0], row2[1]]

    for idx, (slot, prompt_text) in enumerate(zip(card_slots, suggested)):
        with slot:
            if st.button(
                prompt_text,
                key=f"suggested_q_{idx}",
                use_container_width=True,
                disabled=not engine.is_ready,
            ):
                st.session_state.pending_action = {"type": "ask", "question": prompt_text}
                st.rerun()
else:
    scope_ids = get_effective_doc_ids()
    scope_desc = (
        f"Searching {len(scope_ids)} of {len(docs)} document(s)"
        if len(docs) > 0
        else "No documents loaded"
    )
    st.markdown(
        f"""
        <div class="pw-chat-topbar">
            <div class="pw-chat-topbar-title">{html.escape(active_convo['title'])}</div>
            <div class="pw-chat-topbar-meta">{html.escape(scope_desc)} &middot; {total_chunks} indexed passages</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Render Existing Conversation Messages
for msg in active_convo["messages"]:
    avatar = "🧑" if msg["role"] == "user" else "📖"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("citations"):
            render_message_citations(
                deserialize_citations(msg["citations"]),
                mode=msg.get("mode", "qa"),
            )
        if (
            st.session_state.developer_mode
            and msg["role"] == "assistant"
            and msg.get("debug")
        ):
            with st.expander("Retrieval Diagnostics", expanded=False):
                st.json(msg["debug"])


# ---------------------------------------------------------------------------
# Execute Action (User Input, Suggested Prompt, Summarize, or Compare)
# ---------------------------------------------------------------------------
def execute_turn(
    user_label: str,
    action_type: str,
    question: Optional[str] = None,
) -> None:
    """Append user turn, invoke RAG engine with live status, render & save reply."""
    # History prior to this turn for follow-up contextualization
    prior_history = [
        {"role": m["role"], "content": m["content"]}
        for m in active_convo["messages"]
    ]

    if not active_convo["messages"]:
        active_convo["title"] = make_conversation_title(user_label)

    active_convo["messages"].append({"role": "user", "content": user_label})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_label)

    scope_ids = get_effective_doc_ids()

    with st.chat_message("assistant", avatar="📖"):
        status_title = {
            "ask": "Consulting your documents…",
            "summarize": "Composing grounded summary…",
            "compare": "Comparing passages across documents…",
        }.get(action_type, "Working…")

        result: Optional[AnswerResult] = None
        error_text: Optional[str] = None

        with st.status(status_title, expanded=False) as status:
            try:
                if action_type == "summarize":
                    st.write("Sampling key pages across selected documents…")
                    result = engine.summarize_documents(doc_ids=scope_ids)
                elif action_type == "compare":
                    st.write("Retrieving balanced passages from each document…")
                    result = engine.compare_documents(doc_ids=scope_ids)
                else:
                    st.write("Embedding question and searching FAISS index…")
                    result = engine.answer_question(
                        question=question or user_label,
                        chat_history=prior_history,
                        doc_ids=scope_ids,
                    )
                status.update(label="Answer ready", state="complete", expanded=False)
            except PageWhisperError as err:
                logger.error("RAG execution error (%s): %s", action_type, err.technical_detail)
                error_text = err.user_message
                status.update(label="Unable to complete request", state="error", expanded=False)
            except Exception as exc:
                logger.exception("Unexpected error during %s: %s", action_type, exc)
                error_text = (
                    "An unexpected error occurred while generating the response. "
                    "Technical details have been recorded in the application logs."
                )
                status.update(label="Unexpected error", state="error", expanded=False)

        if error_text:
            st.error(error_text)
            active_convo["messages"].append(
                {
                    "role": "assistant",
                    "content": f"⚠️ {error_text}",
                    "citations": [],
                    "mode": action_type,
                }
            )
            return

        assert result is not None
        st.markdown(result.answer)
        render_message_citations(result.citations, mode=result.mode)

        debug_info: Dict[str, object] = {
            "mode": result.mode,
            "search_query": result.search_query,
            "retrieved_count": len(result.retrieved_chunks),
            "cited_count": len(result.citations),
            "top_matches": [
                {
                    "filename": r.chunk.filename,
                    "page": r.chunk.page_number,
                    "score": round(r.score, 4),
                }
                for r in result.retrieved_chunks
            ],
        }

        if st.session_state.developer_mode:
            with st.expander("Retrieval Diagnostics", expanded=False):
                st.json(debug_info)

        active_convo["messages"].append(
            {
                "role": "assistant",
                "content": result.answer,
                "citations": serialize_citations(result.citations),
                "mode": result.mode,
                "debug": debug_info,
            }
        )


# Handle queued sidebar / suggested-card action
pending = st.session_state.pending_action
if pending:
    st.session_state.pending_action = None
    act_type = pending.get("type")
    if act_type == "summarize":
        scope_names = [engine.documents[d].filename for d in get_effective_doc_ids() if d in engine.documents]
        label = (
            f"Summarize {', '.join(scope_names)}"
            if len(scope_names) <= 2
            else f"Summarize {len(scope_names)} selected documents"
        )
        execute_turn(user_label=label, action_type="summarize")
        st.rerun()
    elif act_type == "compare":
        scope_names = [engine.documents[d].filename for d in get_effective_doc_ids() if d in engine.documents]
        label = f"Compare {' vs. '.join(scope_names)}"
        execute_turn(user_label=label, action_type="compare")
        st.rerun()
    elif act_type == "ask":
        q = pending.get("question", "")
        execute_turn(user_label=q, action_type="ask", question=q)
        st.rerun()

# Chat Input
placeholder = (
    "Ask a question about your uploaded documents..."
    if engine.is_ready
    else "Upload a PDF in the sidebar to start asking questions..."
)
user_prompt = st.chat_input(placeholder)

if user_prompt:
    execute_turn(user_label=user_prompt, action_type="ask", question=user_prompt)
    st.rerun()
