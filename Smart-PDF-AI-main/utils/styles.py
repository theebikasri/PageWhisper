"""
Vintage-library design system and HTML rendering helpers for PageWhisper.

Color palette:
- Warm Ivory Background : #F8F5EF
- Soft Parchment Surface: #FBF9F4 / #F1EAE0
- Espresso Brown Text   : #352A24
- Antique Gold Accents  : #B68A67
- Muted Sage Accents    : #89977C
"""

from __future__ import annotations

import html
from typing import Sequence

from utils.config import APP_NAME, APP_TAGLINE, APP_WELCOME_TITLE
from utils.formatter import Citation

PAGEWHISPER_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;0,700;1,400;1,500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
    --pw-ivory: #F8F5EF;
    --pw-parchment: #FBF9F4;
    --pw-linen: #F1EAE0;
    --pw-espresso: #352A24;
    --pw-espresso-muted: #6C5D53;
    --pw-gold: #B68A67;
    --pw-gold-dark: #976B49;
    --pw-gold-soft: rgba(182, 138, 103, 0.14);
    --pw-sage: #89977C;
    --pw-sage-soft: rgba(137, 151, 124, 0.16);
    --pw-border: #E5DCD0;
    --pw-shadow: 0 6px 24px rgba(53, 42, 36, 0.05);
    --pw-shadow-sm: 0 2px 10px rgba(53, 42, 36, 0.04);
    --pw-serif: 'Cormorant Garamond', Georgia, 'Times New Roman', serif;
    --pw-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* Global Canvas */
html, body, [data-testid="stAppViewContainer"], .stApp {
    background-color: var(--pw-ivory) !important;
    color: var(--pw-espresso) !important;
    font-family: var(--pw-sans) !important;
}

/* Subtle paper grain ambiance */
[data-testid="stAppViewContainer"] {
    background-image:
        radial-gradient(circle at 12% 8%, rgba(182, 138, 103, 0.06) 0%, transparent 38%),
        radial-gradient(circle at 88% 90%, rgba(137, 151, 124, 0.07) 0%, transparent 40%);
}

/* Clean header */
header[data-testid="stHeader"] {
    background: rgba(248, 245, 239, 0.85) !important;
    backdrop-filter: blur(8px);
    border-bottom: 1px solid rgba(229, 220, 208, 0.55);
}

/* Main reading column */
.block-container {
    max-width: 920px !important;
    padding-top: 2.2rem !important;
    padding-bottom: 6rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}

/* Typography */
h1, h2, h3, .pw-serif {
    font-family: var(--pw-serif) !important;
    color: var(--pw-espresso) !important;
    letter-spacing: -0.01em;
}

p, li, span, label, input, textarea {
    font-family: var(--pw-sans);
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background-color: #F2ECE2 !important;
    border-right: 1px solid var(--pw-border) !important;
}

section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.25rem !important;
}

.pw-brand-card {
    padding: 0.4rem 0.25rem 0.9rem 0.25rem;
    border-bottom: 1px solid var(--pw-border);
    margin-bottom: 1rem;
}

.pw-brand-row {
    display: flex;
    align-items: center;
    gap: 0.7rem;
}

.pw-brand-icon {
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: linear-gradient(145deg, #B68A67, #976B49);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 12px rgba(151, 107, 73, 0.24);
    flex-shrink: 0;
}

.pw-brand-title {
    font-family: var(--pw-serif);
    font-size: 1.75rem;
    font-weight: 700;
    line-height: 1.05;
    color: var(--pw-espresso);
    margin: 0;
}

.pw-brand-tagline {
    font-family: var(--pw-serif);
    font-style: italic;
    font-size: 0.96rem;
    color: var(--pw-espresso-muted);
    margin: 0.35rem 0 0 0;
}

.pw-section-label {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: var(--pw-gold-dark);
    margin: 1.1rem 0 0.5rem 0;
}

.pw-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.24rem 0.65rem;
    border-radius: 999px;
    margin-top: 0.55rem;
}

.pw-status-ok {
    background-color: var(--pw-sage-soft);
    color: #46543B;
    border: 1px solid rgba(137, 151, 124, 0.35);
}

.pw-status-warn {
    background-color: rgba(182, 138, 103, 0.16);
    color: #7D5130;
    border: 1px solid rgba(182, 138, 103, 0.4);
}

.pw-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
}

.pw-dot-ok { background-color: #6B7E5C; }
.pw-dot-warn { background-color: #B68A67; }

/* Buttons */
.stButton > button {
    border-radius: 11px !important;
    border: 1px solid var(--pw-border) !important;
    background-color: var(--pw-parchment) !important;
    color: var(--pw-espresso) !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    padding: 0.48rem 0.9rem !important;
    box-shadow: var(--pw-shadow-sm) !important;
    transition: all 0.18s ease !important;
}

.stButton > button:hover {
    border-color: var(--pw-gold) !important;
    background-color: #FFFDF9 !important;
    color: var(--pw-espresso) !important;
    box-shadow: 0 4px 14px rgba(182, 138, 103, 0.18) !important;
    transform: translateY(-1px);
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #B68A67 0%, #9E7250 100%) !important;
    color: #FFFDF9 !important;
    border: 1px solid #9A6E4D !important;
}

.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #A47855 0%, #8C6140 100%) !important;
    color: #FFFDF9 !important;
}

/* File Uploader */
[data-testid="stFileUploader"] section {
    background-color: var(--pw-parchment) !important;
    border: 1.5px dashed #CBB7A1 !important;
    border-radius: 14px !important;
    padding: 0.85rem !important;
}

[data-testid="stFileUploader"] section:hover {
    border-color: var(--pw-gold) !important;
    background-color: #FFFDF9 !important;
}

/* Document Library Cards in Sidebar */
.pw-doc-card {
    background-color: var(--pw-parchment);
    border: 1px solid var(--pw-border);
    border-left: 3px solid var(--pw-sage);
    border-radius: 10px;
    padding: 0.55rem 0.72rem;
    margin-bottom: 0.4rem;
    box-shadow: var(--pw-shadow-sm);
}

.pw-doc-name {
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--pw-espresso);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.pw-doc-meta {
    font-size: 0.73rem;
    color: var(--pw-espresso-muted);
    margin-top: 0.14rem;
}

/* Welcome Hero */
.pw-welcome-box {
    text-align: center;
    background: linear-gradient(180deg, #FBF9F4 0%, #F6F0E6 100%);
    border: 1px solid var(--pw-border);
    border-radius: 22px;
    padding: 2.6rem 2.2rem 2.2rem 2.2rem;
    margin: 0.5rem 0 1.8rem 0;
    box-shadow: var(--pw-shadow);
}

.pw-ornament {
    display: inline-flex;
    align-items: center;
    gap: 0.6rem;
    color: var(--pw-gold);
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    margin-bottom: 0.85rem;
}

.pw-ornament-line {
    width: 28px;
    height: 1px;
    background-color: var(--pw-gold);
    opacity: 0.6;
}

.pw-welcome-title {
    font-family: var(--pw-serif) !important;
    font-size: 2.85rem !important;
    font-weight: 600 !important;
    line-height: 1.12 !important;
    color: var(--pw-espresso) !important;
    margin: 0 0 0.75rem 0 !important;
}

.pw-welcome-sub {
    font-size: 1rem;
    line-height: 1.6;
    color: var(--pw-espresso-muted);
    max-width: 580px;
    margin: 0 auto 1.35rem auto;
}

.pw-library-ribbon {
    display: inline-flex;
    align-items: center;
    flex-wrap: wrap;
    justify-content: center;
    gap: 0.55rem;
    background-color: var(--pw-parchment);
    border: 1px solid var(--pw-border);
    border-radius: 999px;
    padding: 0.42rem 1rem;
    font-size: 0.82rem;
    color: var(--pw-espresso);
}

.pw-ribbon-badge {
    background-color: var(--pw-sage-soft);
    color: #46543B;
    font-weight: 600;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.76rem;
}

/* Suggested Questions Heading */
.pw-prompts-heading {
    font-family: var(--pw-serif);
    font-size: 1.25rem;
    font-weight: 600;
    color: var(--pw-espresso);
    margin: 0.25rem 0 0.75rem 0.15rem;
}

/* Chat Messages */
[data-testid="stChatMessage"] {
    background-color: var(--pw-parchment) !important;
    border: 1px solid var(--pw-border) !important;
    border-radius: 18px !important;
    padding: 1.15rem 1.35rem !important;
    margin-bottom: 1rem !important;
    box-shadow: var(--pw-shadow-sm) !important;
}

/* Distinguish user message subtly */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background-color: #F3ECE1 !important;
    border-color: #E2D5C3 !important;
}

/* Inline citation pills inside markdown */
[data-testid="stChatMessage"] code {
    background-color: var(--pw-gold-soft) !important;
    color: #774F31 !important;
    border: 1px solid rgba(182, 138, 103, 0.35);
    border-radius: 6px !important;
    padding: 0.1rem 0.38rem !important;
    font-size: 0.8rem !important;
    font-family: var(--pw-sans) !important;
    font-weight: 600 !important;
}

/* Source Citation Chips & Cards */
.pw-cite-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.42rem;
    margin: 0.65rem 0 0.5rem 0;
}

.pw-cite-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    background-color: var(--pw-sage-soft);
    border: 1px solid rgba(137, 151, 124, 0.38);
    color: #3E4D34;
    border-radius: 999px;
    padding: 0.2rem 0.68rem;
    font-size: 0.76rem;
    font-weight: 600;
}

.pw-cite-card {
    background-color: #FAF7F1;
    border: 1px solid var(--pw-border);
    border-left: 3.5px solid var(--pw-gold);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.7rem;
}

.pw-cite-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
}

.pw-cite-doc {
    font-size: 0.85rem;
    font-weight: 700;
    color: var(--pw-espresso);
}

.pw-cite-tags {
    display: flex;
    gap: 0.4rem;
    align-items: center;
}

.pw-cite-page {
    background-color: var(--pw-gold-soft);
    color: #774F31;
    font-size: 0.73rem;
    font-weight: 700;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
}

.pw-cite-score {
    background-color: var(--pw-sage-soft);
    color: #46543B;
    font-size: 0.73rem;
    font-weight: 600;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
}

.pw-cite-excerpt {
    font-size: 0.86rem;
    line-height: 1.58;
    color: #4D4037;
    background-color: #FFFDF9;
    border: 1px solid rgba(229, 220, 208, 0.7);
    border-radius: 8px;
    padding: 0.65rem 0.8rem;
    white-space: pre-wrap;
}

/* Expander styling */
[data-testid="stExpander"] {
    background-color: var(--pw-parchment) !important;
    border: 1px solid var(--pw-border) !important;
    border-radius: 12px !important;
    overflow: hidden;
}

[data-testid="stExpander"] summary {
    font-weight: 600 !important;
    font-size: 0.86rem !important;
    color: var(--pw-espresso) !important;
}

/* Chat Input Bar */
[data-testid="stBottom"] {
    background: linear-gradient(180deg, rgba(248, 245, 239, 0) 0%, #F8F5EF 28%) !important;
    padding-top: 0.8rem !important;
}

[data-testid="stChatInput"] {
    border-radius: 16px !important;
    border: 1.5px solid #D9CCBC !important;
    background-color: #FFFDF9 !important;
    box-shadow: 0 6px 22px rgba(53, 42, 36, 0.06) !important;
}

[data-testid="stChatInput"]:focus-within {
    border-color: var(--pw-gold) !important;
    box-shadow: 0 0 0 3px rgba(182, 138, 103, 0.18) !important;
}

/* Top reading bar when chat is active */
.pw-chat-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.6rem;
    padding: 0.65rem 1rem;
    margin-bottom: 1.25rem;
    background-color: var(--pw-parchment);
    border: 1px solid var(--pw-border);
    border-radius: 14px;
    box-shadow: var(--pw-shadow-sm);
}

.pw-chat-topbar-title {
    font-family: var(--pw-serif);
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--pw-espresso);
}

.pw-chat-topbar-meta {
    font-size: 0.8rem;
    color: var(--pw-espresso-muted);
}

/* Active conversation highlight */
.pw-convo-active {
    font-size: 0.72rem;
    color: var(--pw-gold-dark);
    font-weight: 600;
}

/* Tables inside answers */
[data-testid="stChatMessage"] table {
    border-collapse: collapse;
    width: 100%;
    margin: 0.75rem 0;
    font-size: 0.88rem;
}

[data-testid="stChatMessage"] th {
    background-color: #EFE8DD;
    color: var(--pw-espresso);
    border: 1px solid var(--pw-border);
    padding: 0.5rem 0.7rem;
    text-align: left;
}

[data-testid="stChatMessage"] td {
    border: 1px solid var(--pw-border);
    padding: 0.5rem 0.7rem;
    background-color: #FFFDF9;
}

/* Hide Streamlit default footer */
footer { visibility: hidden; }
</style>
"""


def render_brand_header(api_ready: bool) -> str:
    """Render the PageWhisper sidebar emblem, serif wordmark, tagline, and API badge."""
    status_cls = "pw-status-ok" if api_ready else "pw-status-warn"
    dot_cls = "pw-dot-ok" if api_ready else "pw-dot-warn"
    status_text = "Gemini 3.8 Flash Connected" if api_ready else "API Key Required (.env)"

    return f"""
    <div class="pw-brand-card">
        <div class="pw-brand-row">
            <div class="pw-brand-icon" aria-hidden="true">
                <svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="#FFFDF9" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M2 5.5A2.5 2.5 0 0 1 4.5 3H11v17H4.5A2.5 2.5 0 0 0 2 22V5.5z"/>
                    <path d="M22 5.5A2.5 2.5 0 0 0 19.5 3H13v17h6.5a2.5 2.5 0 0 1 2.5 2V5.5z"/>
                </svg>
            </div>
            <div>
                <div class="pw-brand-title">{html.escape(APP_NAME)}</div>
            </div>
        </div>
        <div class="pw-brand-tagline">{html.escape(APP_TAGLINE)}</div>
        <div class="pw-status-pill {status_cls}">
            <span class="pw-dot {dot_cls}"></span>
            <span>{html.escape(status_text)}</span>
        </div>
    </div>
    """


def render_welcome_hero(doc_count: int, total_pages: int, total_chunks: int) -> str:
    """Render the vintage-library welcome hero card."""
    if doc_count == 0:
        subtitle = (
            "Upload one or more PDF documents in the sidebar to index every page. "
            "Ask nuanced questions, summarize reports, or compare research papers "
            "with verifiable page-level citations."
        )
        ribbon = (
            '<div class="pw-library-ribbon">'
            '<span class="pw-ribbon-badge">Reading Room Ready</span>'
            '<span>No documents uploaded yet — add PDFs in the sidebar</span>'
            '</div>'
        )
    else:
        doc_label = "document" if doc_count == 1 else "documents"
        page_label = "page" if total_pages == 1 else "pages"
        subtitle = (
            "Your library is indexed page by page. Ask any question below, explore "
            "a suggested prompt, or use the sidebar to summarize and compare documents."
        )
        ribbon = (
            '<div class="pw-library-ribbon">'
            f'<span class="pw-ribbon-badge">{doc_count} {doc_label} indexed</span>'
            f'<span>{total_pages} {page_label} &middot; {total_chunks} searchable passages</span>'
            '</div>'
        )

    return f"""
    <div class="pw-welcome-box">
        <div class="pw-ornament">
            <span class="pw-ornament-line"></span>
            <span>{html.escape(APP_NAME)}</span>
            <span class="pw-ornament-line"></span>
        </div>
        <h1 class="pw-welcome-title">{html.escape(APP_WELCOME_TITLE)}</h1>
        <p class="pw-welcome-sub">{html.escape(subtitle)}</p>
        {ribbon}
    </div>
    """


def render_doc_card(filename: str, page_count: int, chunk_count: int, size_label: str) -> str:
    """Render a compact document card in the sidebar library."""
    safe_name = html.escape(filename)
    return f"""
    <div class="pw-doc-card" title="{safe_name}">
        <div class="pw-doc-name">{safe_name}</div>
        <div class="pw-doc-meta">{page_count} pg &middot; {chunk_count} chunks &middot; {html.escape(size_label)}</div>
    </div>
    """


def render_citation_pills(citations: Sequence[Citation]) -> str:
    """Render compact verified citation pills directly below an assistant reply."""
    if not citations:
        return ""
    pills = []
    for c in citations:
        short = c.filename[:-4] if c.filename.lower().endswith(".pdf") else c.filename
        if len(short) > 26:
            short = short[:25].rstrip() + "…"
        pills.append(
            f'<span class="pw-cite-pill">[{c.ref_number}] {html.escape(short)} &middot; p. {c.page_number}</span>'
        )
    return f'<div class="pw-cite-pills">{"".join(pills)}</div>'


def render_citation_card(citation: Citation, show_score: bool = True) -> str:
    """Render an expandable supporting passage card with exact document & page."""
    safe_name = html.escape(citation.filename)
    safe_excerpt = html.escape(citation.excerpt)
    score_html = ""
    if show_score and 0.0 < citation.score < 0.999:
        pct = max(1, min(99, round(citation.score * 100)))
        score_html = f'<span class="pw-cite-score">{pct}% match</span>'

    return f"""
    <div class="pw-cite-card">
        <div class="pw-cite-header">
            <div class="pw-cite-doc">[{citation.ref_number}] {safe_name}</div>
            <div class="pw-cite-tags">
                <span class="pw-cite-page">Page {citation.page_number}</span>
                {score_html}
            </div>
        </div>
        <div class="pw-cite-excerpt">{safe_excerpt}</div>
    </div>
    """
