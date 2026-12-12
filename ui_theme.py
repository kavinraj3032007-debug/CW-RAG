"""Frontend styling module for the Sage Green & Warm Cream light theme."""

from __future__ import annotations

import streamlit as st

SAGE_CREAM_CSS = """
<style>
:root {
    --sage-green: #8B9A6E;
    --warm-cream: #F7F2EB;
    --soft-beige: #EAE2D6;
    --light-gray: #EEEEEE;
    --charcoal-text: #2C302A;
    --charcoal-muted: rgba(44, 48, 42, 0.72);
    --sage-tint: rgba(139, 154, 110, 0.16);
    --sage-glow: rgba(139, 154, 110, 0.28);
    --subtle-border: rgba(44, 48, 42, 0.12);
    --subtle-shadow: 0 2px 10px rgba(44, 48, 42, 0.05);
}

/* Global typography & app background */
html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background-color: var(--warm-cream) !important;
    color: var(--charcoal-text) !important;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}

[data-testid="stHeader"] {
    background-color: rgba(247, 242, 235, 0.92) !important;
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--soft-beige);
}

[data-testid="stMainBlockContainer"] {
    padding-top: 2rem;
    padding-bottom: 6.5rem;
    max-width: 1120px;
}

h1, h2, h3, h4, p, span, label, div {
    color: var(--charcoal-text);
}

a {
    color: var(--sage-green) !important;
}

/* Custom minimal scrollbars */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
::-webkit-scrollbar-track {
    background: var(--soft-beige);
    border-radius: 999px;
}
::-webkit-scrollbar-thumb {
    background: var(--sage-green);
    border-radius: 999px;
}
::-webkit-scrollbar-thumb:hover {
    background: rgba(139, 154, 110, 0.85);
}

/* Sidebar workspace styling */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
    background-color: var(--soft-beige) !important;
    border-right: 1px solid var(--subtle-border);
}

[data-testid="stSidebarContent"] {
    padding-top: 1.25rem;
    padding-left: 0.85rem;
    padding-right: 0.85rem;
}

[data-testid="stSidebar"] h2 {
    font-size: 1rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em;
    margin-top: 0.75rem;
    margin-bottom: 0.5rem;
    color: var(--charcoal-text) !important;
}

/* Conversation list container inside sidebar */
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--warm-cream) !important;
    border: 1px solid var(--subtle-border) !important;
    border-radius: 14px !important;
    box-shadow: var(--subtle-shadow);
    padding: 0.35rem;
}

/* Buttons: Primary (#8B9A6E / #F7F2EB) & Secondary (#EAE2D6 / #2C302A) */
.stButton > button,
.stDownloadButton > button {
    border-radius: 10px !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    padding: 0.45rem 0.85rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 1px 3px rgba(44, 48, 42, 0.04) !important;
}

.stButton > button[kind="primary"] {
    background-color: var(--sage-green) !important;
    color: var(--warm-cream) !important;
    border: 1px solid var(--sage-green) !important;
}

.stButton > button[kind="primary"] p,
.stButton > button[kind="primary"] span,
.stButton > button[kind="primary"] svg {
    color: var(--warm-cream) !important;
    fill: var(--warm-cream) !important;
}

.stButton > button[kind="primary"]:hover:not(:disabled) {
    background-color: var(--sage-green) !important;
    filter: brightness(0.94);
    transform: translateY(-1px);
    box-shadow: 0 4px 12px var(--sage-glow) !important;
}

.stButton > button[kind="secondary"],
.stDownloadButton > button {
    background-color: var(--soft-beige) !important;
    color: var(--charcoal-text) !important;
    border: 1px solid var(--subtle-border) !important;
}

[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background-color: var(--soft-beige) !important;
    border: 1px solid rgba(44, 48, 42, 0.10) !important;
    justify-content: flex-start !important;
    text-align: left !important;
}

.stButton > button[kind="secondary"]:hover:not(:disabled),
.stDownloadButton > button:hover:not(:disabled) {
    background-color: var(--light-gray) !important;
    border-color: var(--sage-green) !important;
    transform: translateY(-1px);
    box-shadow: 0 3px 10px rgba(44, 48, 42, 0.07) !important;
}

.stButton > button:disabled,
.stDownloadButton > button:disabled {
    opacity: 0.5 !important;
    cursor: not-allowed !important;
}

/* Chat message bubbles: User (#EAE2D6) & Assistant (#EEEEEE) */
[data-testid="stChatMessage"] {
    border-radius: 16px !important;
    padding: 1rem 1.2rem !important;
    margin-bottom: 0.9rem !important;
    border: 1px solid var(--subtle-border) !important;
    box-shadow: var(--subtle-shadow);
    transition: box-shadow 0.2s ease;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background-color: var(--soft-beige) !important;
    border-color: rgba(139, 154, 110, 0.22) !important;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background-color: var(--light-gray) !important;
    border-color: var(--soft-beige) !important;
}

/* Chat avatars */
[data-testid="stChatMessageAvatarAssistant"] {
    background-color: var(--sage-green) !important;
    color: var(--warm-cream) !important;
    border-radius: 10px !important;
}

[data-testid="stChatMessageAvatarAssistant"] svg,
[data-testid="stChatMessageAvatarAssistant"] span {
    color: var(--warm-cream) !important;
    fill: var(--warm-cream) !important;
}

[data-testid="stChatMessageAvatarUser"] {
    background-color: var(--warm-cream) !important;
    color: var(--charcoal-text) !important;
    border: 1px solid var(--sage-green) !important;
    border-radius: 10px !important;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
    line-height: 1.65;
    font-size: 0.96rem;
}

/* Chat input bar */
[data-testid="stBottom"],
[data-testid="stBottom"] > div {
    background-color: var(--warm-cream) !important;
    border-top: 1px solid var(--soft-beige);
}

[data-testid="stChatInput"] {
    background-color: transparent !important;
}

[data-testid="stChatInput"] > div {
    background-color: var(--light-gray) !important;
    border: 1.5px solid var(--soft-beige) !important;
    border-radius: 14px !important;
    box-shadow: var(--subtle-shadow);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

[data-testid="stChatInput"] > div:focus-within {
    border-color: var(--sage-green) !important;
    box-shadow: 0 0 0 3px var(--sage-tint) !important;
}

[data-testid="stChatInput"] textarea {
    background-color: var(--light-gray) !important;
    color: var(--charcoal-text) !important;
    caret-color: var(--sage-green) !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: var(--charcoal-muted) !important;
}

[data-testid="stChatInputSubmitButton"] {
    background-color: var(--sage-green) !important;
    color: var(--warm-cream) !important;
    border-radius: 10px !important;
    transition: filter 0.2s ease !important;
}

[data-testid="stChatInputSubmitButton"] svg {
    fill: var(--warm-cream) !important;
    color: var(--warm-cream) !important;
}

[data-testid="stChatInputSubmitButton"]:hover:not(:disabled) {
    filter: brightness(0.93);
}

/* Expanders & cards */
[data-testid="stExpander"] {
    background-color: var(--warm-cream) !important;
    border: 1px solid var(--subtle-border) !important;
    border-radius: 12px !important;
    box-shadow: 0 1px 4px rgba(44, 48, 42, 0.04);
    overflow: hidden;
    margin-bottom: 0.65rem;
}

[data-testid="stExpander"] summary {
    background-color: var(--light-gray) !important;
    color: var(--charcoal-text) !important;
    font-weight: 500 !important;
    padding: 0.55rem 0.85rem !important;
    border-radius: 12px !important;
}

[data-testid="stExpander"] summary:hover {
    background-color: var(--soft-beige) !important;
}

/* Form inputs, number inputs, textareas & select dropdowns */
[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div,
[data-baseweb="select"] > div {
    background-color: var(--light-gray) !important;
    border: 1px solid var(--soft-beige) !important;
    border-radius: 10px !important;
    color: var(--charcoal-text) !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

[data-baseweb="input"] > div:focus-within,
[data-baseweb="textarea"] > div:focus-within,
[data-baseweb="select"] > div:focus-within {
    border-color: var(--sage-green) !important;
    box-shadow: 0 0 0 2px var(--sage-tint) !important;
}

[data-baseweb="popover"] ul,
[data-baseweb="menu"] {
    background-color: var(--warm-cream) !important;
    border: 1px solid var(--soft-beige) !important;
    border-radius: 10px !important;
}

[data-baseweb="menu"] li:hover {
    background-color: var(--soft-beige) !important;
}

/* File uploader */
[data-testid="stFileUploaderDropzone"] {
    background-color: var(--light-gray) !important;
    border: 1.5px dashed var(--sage-green) !important;
    border-radius: 12px !important;
    padding: 0.9rem !important;
    transition: background-color 0.2s ease;
}

[data-testid="stFileUploaderDropzone"]:hover {
    background-color: var(--soft-beige) !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background-color: var(--soft-beige) !important;
    color: var(--charcoal-text) !important;
    border: 1px solid var(--subtle-border) !important;
    border-radius: 8px !important;
}

/* Sliders, checkboxes, toggles & progress bar */
[data-testid="stSlider"] [role="slider"] {
    background-color: var(--sage-green) !important;
    border-color: var(--sage-green) !important;
}

[data-testid="stProgress"] > div > div > div > div {
    background-color: var(--sage-green) !important;
}

[data-testid="stProgress"] > div > div > div {
    background-color: var(--light-gray) !important;
    border-radius: 999px !important;
}

input[type="checkbox"]:checked {
    accent-color: var(--sage-green) !important;
}

/* Metrics inside dashboard */
[data-testid="stMetric"] {
    background-color: var(--light-gray);
    border: 1px solid var(--soft-beige);
    border-radius: 10px;
    padding: 0.5rem 0.7rem;
}

[data-testid="stMetricValue"] {
    color: var(--charcoal-text) !important;
    font-weight: 600 !important;
}

/* Alerts & notifications */
[data-testid="stAlert"] {
    background-color: var(--light-gray) !important;
    color: var(--charcoal-text) !important;
    border: 1px solid var(--soft-beige) !important;
    border-left: 4px solid var(--sage-green) !important;
    border-radius: 12px !important;
    box-shadow: var(--subtle-shadow);
}

[data-testid="stStatusWidget"] {
    background-color: var(--light-gray) !important;
    border: 1px solid var(--soft-beige) !important;
    border-radius: 12px !important;
}

/* Code blocks */
code, pre, [data-testid="stCode"] {
    background-color: var(--light-gray) !important;
    color: var(--charcoal-text) !important;
    border-radius: 8px !important;
}

/* Responsive adjustments */
@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"] {
        padding-top: 1.25rem;
        padding-left: 0.9rem;
        padding-right: 0.9rem;
    }

    [data-testid="stChatMessage"] {
        padding: 0.85rem 0.95rem !important;
        border-radius: 12px !important;
    }

    .stButton > button,
    .stDownloadButton > button {
        font-size: 0.82rem !important;
        padding: 0.4rem 0.65rem !important;
    }
}
</style>
"""


def apply_sage_cream_theme() -> None:
    """Inject the Sage Green & Warm Cream light theme stylesheet across reruns."""
    st.markdown(SAGE_CREAM_CSS, unsafe_allow_html=True)
