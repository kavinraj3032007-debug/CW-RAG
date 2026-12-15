"""Streamlit frontend for Context Window Management + RAG Chatbot using Groq."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import streamlit as st
from web_search import (
    WebSearchResponse,
    perform_live_web_search,
    should_use_web_search,
)

from config import (
    DEFAULT_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    ENV_PATH,
    SUGGESTED_GROQ_MODELS,
    AppConfig,
    ConfigurationError,
    load_config,
    resolve_context_limit,
)
from context_manager import (
    ContextStats,
    count_total_tokens,
    get_context_stats,
)
from conversation_memory import GlobalMemoryManager, summarize_trimmed_turns
from conversation_store import (
    DEFAULT_USER_ID,
    ConversationRecord,
    ConversationStore,
    ConversationStoreError,
)
from groq_client import GroqChatClient, GroqClientError
from rag_engine import RAGEngine
from ui_theme import apply_sage_cream_theme

st.set_page_config(
    page_title="Context Window & RAG Groq Chatbot",
    page_icon=":material/psychology:",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_MODEL_OPTION = "Custom model ID..."

LIMIT_SOURCE_LABELS = {
    "user_override": "User override",
    "known_registry": "Known model metadata",
    "conservative_estimate": "Conservative estimate (unverified model)",
}


def init_session_state(base_config: AppConfig) -> None:
    """Initialize Streamlit session state variables once per session."""
    if "conversation_store" not in st.session_state:
        st.session_state.conversation_store = ConversationStore()
    if "active_conversation_id" not in st.session_state:
        st.session_state.active_conversation_id = None
    if "loaded_conversation_id" not in st.session_state:
        st.session_state.loaded_conversation_id = None
    if "messages" not in st.session_state:
        # Clean user/assistant turns sent for conversation memory (no RAG blobs).
        st.session_state.messages = []
    if "message_metadata" not in st.session_state:
        # Parallel list storing per-message UI metadata (sources, warning, etc.).
        st.session_state.message_metadata = []
    if "rag_engine" not in st.session_state:
        st.session_state.rag_engine = RAGEngine()
    if "global_memory_manager" not in st.session_state:
        st.session_state.global_memory_manager = GlobalMemoryManager(
            store=st.session_state.conversation_store,
            embedding_manager=st.session_state.rag_engine.embedding_manager,
        )
    if "system_prompt" not in st.session_state:
        st.session_state.system_prompt = base_config.system_prompt
    if "account_models" not in st.session_state:
        st.session_state.account_models = []
    if "model_check_status" not in st.session_state:
        st.session_state.model_check_status = None
    if "last_context_stats" not in st.session_state:
        st.session_state.last_context_stats = None
    if "last_trim_warning" not in st.session_state:
        st.session_state.last_trim_warning = None
    if "last_memory_used" not in st.session_state:
        st.session_state.last_memory_used = False
    if "last_ingestion_notice" not in st.session_state:
        st.session_state.last_ingestion_notice = None
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0


def reset_conversation() -> None:
    """Reset transient UI telemetry without deleting the RAG knowledge base."""
    st.session_state.messages = []
    st.session_state.message_metadata = []
    st.session_state.last_context_stats = None
    st.session_state.last_trim_warning = None
    st.session_state.last_memory_used = False


def sync_active_conversation(
    store: ConversationStore,
    base_config: AppConfig,
) -> ConversationRecord:
    """Resolve active conversation from query params / DB and load its history."""
    query_chat_id = st.query_params.get("chat_id")
    if isinstance(query_chat_id, list):
        query_chat_id = query_chat_id[0] if query_chat_id else None

    requested_id = query_chat_id or st.session_state.active_conversation_id
    active_conv = store.ensure_conversation(
        conversation_id=requested_id,
        model=base_config.groq_model,
        system_prompt=base_config.system_prompt,
    )

    if st.session_state.loaded_conversation_id != active_conv.id:
        st.session_state.last_context_stats = None
        st.session_state.last_trim_warning = None
        st.session_state.last_memory_used = False
        if active_conv.system_prompt:
            st.session_state.system_prompt = active_conv.system_prompt
        else:
            st.session_state.system_prompt = base_config.system_prompt
        st.session_state.loaded_conversation_id = active_conv.id

    st.session_state.active_conversation_id = active_conv.id
    if st.query_params.get("chat_id") != active_conv.id:
        st.query_params["chat_id"] = active_conv.id

    records = store.get_messages(active_conv.id)
    st.session_state.messages = [rec.to_chat_dict() for rec in records]
    st.session_state.message_metadata = [{"sources": rec.sources} for rec in records]
    return active_conv


def switch_to_conversation(conversation_id: str) -> None:
    """Switch active conversation ID and query parameter cleanly."""
    st.session_state.active_conversation_id = conversation_id
    st.session_state.loaded_conversation_id = None
    st.query_params["chat_id"] = conversation_id
    st.session_state.last_context_stats = None
    st.session_state.last_trim_warning = None
    st.session_state.last_memory_used = False


def format_chat_as_txt(
    messages: list[dict[str, str]],
    metadata_list: list[dict[str, Any]],
    model: str,
) -> str:
    """Export conversation history as readable plain text."""
    lines = [
        "Context Window Management & RAG Chatbot (Groq API)",
        f"Model: {model}",
        f"Exported (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "=" * 60,
        "",
    ]
    for idx, msg in enumerate(messages):
        role = msg.get("role", "unknown").upper()
        content = msg.get("content", "")
        lines.append(f"[{role}]")
        lines.append(content)
        meta = metadata_list[idx] if idx < len(metadata_list) else {}
        sources = [
            s for s in (meta.get("sources") or []) if s.get("kind") != "web_meta"
        ]
        if sources:
            lines.append("Sources:")
            for src in sources:
                page = f", Page {src['page']}" if src.get("page") is not None else ""
                url_part = f" | {src['url']}" if src.get("url") else ""
                lines.append(
                    f"  - {src.get('source', 'Document')}{page} (score: {src.get('score', 0):.2f}){url_part}"
                )
        lines.append("")
    return "\n".join(lines)


def format_chat_as_json(
    messages: list[dict[str, str]],
    metadata_list: list[dict[str, Any]],
    model: str,
) -> str:
    """Export conversation history as structured JSON."""
    turns = []
    for idx, msg in enumerate(messages):
        meta = metadata_list[idx] if idx < len(metadata_list) else {}
        turns.append(
            {
                "role": msg.get("role"),
                "content": msg.get("content"),
                "sources": meta.get("sources", []),
            }
        )
    payload = {
        "model": model,
        "exported_utc": datetime.now(timezone.utc).isoformat(),
        "messages": turns,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def compute_idle_context_stats(
    active_config: AppConfig,
    rag_engine: RAGEngine,
) -> ContextStats:
    """Compute live estimated context stats from current session messages and settings."""
    limit_info = active_config.context_limit_info
    if st.session_state.last_context_stats is not None:
        # Refresh budget parameters if the user adjusted sidebar numbers after last turn.
        prev: ContextStats = st.session_state.last_context_stats
        try:
            return get_context_stats(
                model=active_config.groq_model,
                context_limit=limit_info.limit,
                context_limit_source=limit_info.source,
                context_limit_is_estimate=limit_info.is_estimate,
                reserved_output_tokens=active_config.reserved_output_tokens,
                safety_margin=active_config.safety_margin,
                rag_chunks_count=prev.rag_chunks_count,
                estimated_input_tokens=prev.estimated_input_tokens,
                retained_messages_count=prev.retained_messages_count,
                estimator_method=prev.estimator_method,
            )
        except ValueError:
            pass

    breakdown = count_total_tokens(
        messages=st.session_state.messages,
        system_prompt=active_config.system_prompt,
        rag_context="",
        model=active_config.groq_model,
    )
    return get_context_stats(
        model=active_config.groq_model,
        context_limit=limit_info.limit,
        context_limit_source=limit_info.source,
        context_limit_is_estimate=limit_info.is_estimate,
        reserved_output_tokens=active_config.reserved_output_tokens,
        safety_margin=active_config.safety_margin,
        rag_chunks_count=0 if rag_engine.has_documents else 0,
        estimated_input_tokens=breakdown.total_tokens,
        retained_messages_count=len(st.session_state.messages),
        estimator_method=breakdown.method,
    )


def build_web_sources_metadata(web_response: WebSearchResponse | None) -> list[dict[str, Any]]:
    """Serialize live search metadata and results for UI rendering and DB persistence."""
    if web_response is None or not (web_response.search_used or web_response.status == "unconfigured"):
        return []

    items: list[dict[str, Any]] = [
        {
            "kind": "web_meta",
            "search_performed_at": web_response.search_performed_at,
            "result_count": len(web_response.results),
            "search_type": web_response.search_type,
            "time_range": web_response.time_range,
            "status": web_response.status,
            "error": web_response.error,
        }
    ]
    for item in web_response.results:
        items.append(
            {
                "kind": "web",
                "source": item.title,
                "domain": item.domain,
                "url": item.url,
                "preview": item.content[:500],
                "published_date": item.published_date,
                "score": item.score,
                "is_authoritative": item.is_authoritative,
            }
        )
    return items


def render_sources_expander(sources: list[dict[str, Any]]) -> None:
    """Render retrieved RAG source citations and Live Web Sources cards."""
    if not sources:
        return

    doc_sources = [
        s for s in sources if s.get("kind") not in {"web", "web_meta"}
    ]
    web_meta_list = [s for s in sources if s.get("kind") == "web_meta"]
    web_sources = [s for s in sources if s.get("kind") == "web"]

    if doc_sources:
        with st.expander(f"Retrieved sources ({len(doc_sources)})", expanded=False):
            for idx, src in enumerate(doc_sources, start=1):
                filename = src.get("source", "Document")
                page = src.get("page")
                page_str = f" · Page {page}" if page is not None else ""
                score = src.get("score", 0.0)
                preview = src.get("preview", "")
                st.markdown(f"**{idx}. {filename}{page_str}** — Similarity: `{score:.2f}`")
                if preview:
                    st.caption(preview)
                source_url = src.get("url")
                if source_url:
                    st.markdown(f"[Open web source]({source_url})")

    if web_meta_list or web_sources:
        meta = web_meta_list[0] if web_meta_list else {}
        status = meta.get("status", "success" if web_sources else "empty")
        search_type = meta.get("search_type", "general")
        performed_at = meta.get("search_performed_at", "")
        result_count = meta.get("result_count", len(web_sources))

        st.caption(
            f"🌐 Web search indicator: **{status.upper()}** · "
            f"Type: `{search_type}` · Results: `{result_count}`"
            + (f" · {performed_at}" if performed_at else "")
        )

        with st.expander("🌐 Live Web Sources", expanded=False):
            if meta:
                st.markdown("**Search Information**")
                info_col1, info_col2, info_col3, info_col4 = st.columns(4)
                info_col1.caption(f"**Performed:** {performed_at or 'N/A'}")
                info_col2.caption(f"**Results:** {result_count}")
                info_col3.caption(f"**Search type:** {search_type}")
                info_col4.caption(f"**Status:** {status}")
                if meta.get("error"):
                    st.warning(meta["error"])

            if web_sources:
                st.markdown("**Live Search Results**")
                for idx, src in enumerate(web_sources, start=1):
                    title = src.get("source") or "Web Source"
                    domain = src.get("domain") or "Unknown domain"
                    pub_date = src.get("published_date") or "Not provided"
                    score = src.get("score")
                    preview = src.get("preview") or ""
                    url = src.get("url") or ""
                    auth_label = " · Authoritative" if src.get("is_authoritative") else ""

                    with st.container(border=True):
                        st.markdown(f"**{idx}. {title}**")
                        score_str = (
                            f" · Relevance: `{float(score):.2f}`"
                            if score is not None
                            else ""
                        )
                        st.caption(
                            f"Website: `{domain}`{auth_label} · "
                            f"Published: `{pub_date}`{score_str}"
                        )
                        if preview:
                            st.write(preview)
                        if url:
                            st.markdown(f"[{url}]({url})")


def main() -> None:
    """Run the Streamlit application."""
    apply_sage_cream_theme()

    try:
        base_config = load_config(validate_settings=False)
    except ConfigurationError as exc:
        st.error(f"Configuration error in environment variables: {exc}")
        base_config = AppConfig()

    init_session_state(base_config)
    rag_engine: RAGEngine = st.session_state.rag_engine
    store: ConversationStore = st.session_state.conversation_store
    global_memory_manager: GlobalMemoryManager = st.session_state.global_memory_manager

    try:
        active_conv = sync_active_conversation(store, base_config)
        conversations_list = store.list_conversations()
    except ConversationStoreError as exc:
        st.error(f"Conversation storage error: {exc}")
        return

    # ------------------------------------------------------------------
    # Sidebar: Conversations, Settings, Documents & Context Monitoring
    # ------------------------------------------------------------------
    with st.sidebar:
        st.markdown("## :material/forum: Conversations")
        if st.button(
            "New Chat",
            key="sidebar_new_chat",
            icon=":material/add_comment:",
            type="primary",
            width="stretch",
            help="Create a new isolated conversation while saving existing chats.",
        ):
            new_conv = store.create_conversation(
                model=base_config.groq_model,
                system_prompt=st.session_state.system_prompt,
            )
            switch_to_conversation(new_conv.id)
            st.rerun()

        container_height = 210 if len(conversations_list) > 4 else "content"
        with st.container(height=container_height, border=True):
            for conv in conversations_list:
                is_active = conv.id == active_conv.id
                label = f"{conv.title} ({conv.message_count})"
                if st.button(
                    label,
                    key=f"select_conv_{conv.id}",
                    icon=":material/chat_bubble:" if is_active else ":material/chat_bubble_outline:",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                ):
                    if not is_active:
                        switch_to_conversation(conv.id)
                        st.rerun()

        with st.expander("Manage active chat", expanded=False):
            rename_input = st.text_input(
                "Conversation title",
                value=active_conv.title,
                key=f"rename_input_{active_conv.id}",
            )
            col_ren, col_del = st.columns(2)
            with col_ren:
                if st.button("Save title", width="stretch"):
                    store.update_conversation_title(active_conv.id, rename_input)
                    st.rerun()
            with col_del:
                if st.button(
                    "Delete chat",
                    icon=":material/delete:",
                    width="stretch",
                    help="Permanently delete only this conversation.",
                ):
                    store.delete_conversation(active_conv.id)
                    global_memory_manager.invalidate_cache(user_id=DEFAULT_USER_ID)
                    remaining = store.list_conversations(limit=1)
                    if remaining:
                        switch_to_conversation(remaining[0].id)
                    else:
                        fresh = store.create_conversation(
                            model=base_config.groq_model,
                            system_prompt=DEFAULT_SYSTEM_PROMPT,
                        )
                        switch_to_conversation(fresh.id)
                    st.rerun()

        st.markdown("## :material/tune: Workspace Controls")

        # 1. Model settings
        with st.expander("Model settings", expanded=True):
            available_choices: list[str] = list(
                dict.fromkeys(
                    ([base_config.groq_model] if base_config.groq_model else [])
                    + list(st.session_state.account_models)
                    + SUGGESTED_GROQ_MODELS
                )
            )
            if not available_choices:
                available_choices = [DEFAULT_MODEL]
            selector_options = available_choices + [CUSTOM_MODEL_OPTION]

            default_idx = (
                selector_options.index(base_config.groq_model)
                if base_config.groq_model in selector_options
                else 0
            )
            selected_choice = st.selectbox(
                "Groq model",
                options=selector_options,
                index=default_idx,
                help="Select a Groq model or choose 'Custom model ID...' to enter one manually.",
            )

            if selected_choice == CUSTOM_MODEL_OPTION:
                selected_model = st.text_input(
                    "Custom model ID",
                    value=base_config.groq_model or DEFAULT_MODEL,
                    placeholder="e.g. llama-3.3-70b-versatile",
                ).strip()
            else:
                selected_model = selected_choice

            if base_config.is_api_key_configured:
                if st.button(
                    "Verify model on Groq account",
                    icon=":material/verified:",
                    width="stretch",
                ):
                    try:
                        client = GroqChatClient(api_key=base_config.groq_api_key)
                        check = client.verify_model_available(selected_model)
                        st.session_state.account_models = check.available_models
                        st.session_state.model_check_status = (
                            "success" if check.available else "error",
                            check.message,
                        )
                    except GroqClientError as exc:
                        st.session_state.model_check_status = ("error", str(exc))

                if st.session_state.model_check_status:
                    status_kind, status_msg = st.session_state.model_check_status
                    if status_kind == "success":
                        st.success(status_msg)
                    else:
                        st.warning(status_msg)

            detected_limit = resolve_context_limit(
                model_name=selected_model,
                manual_override=None,
                conservative_default=base_config.conservative_context_limit,
            )
            st.caption(
                f"Detected limit: **{detected_limit.limit:,}** tokens "
                f"({LIMIT_SOURCE_LABELS.get(detected_limit.source, detected_limit.source)})"
            )

            use_manual_limit = st.checkbox(
                "Override context limit manually",
                value=base_config.manual_context_limit is not None,
            )
            manual_context_limit: int | None = None
            if use_manual_limit:
                manual_context_limit = int(
                    st.number_input(
                        "Manual context limit (tokens)",
                        min_value=512,
                        max_value=2000000,
                        value=int(
                            base_config.manual_context_limit or detected_limit.limit
                        ),
                        step=1024,
                    )
                )

            col_res, col_margin = st.columns(2)
            with col_res:
                reserved_output_tokens = int(
                    st.number_input(
                        "Reserved output",
                        min_value=64,
                        max_value=65536,
                        value=int(base_config.reserved_output_tokens),
                        step=128,
                    )
                )
            with col_margin:
                safety_margin = int(
                    st.number_input(
                        "Safety margin",
                        min_value=0,
                        max_value=16384,
                        value=int(base_config.safety_margin),
                        step=64,
                    )
                )

            temperature = float(
                st.slider(
                    "Temperature",
                    min_value=0.0,
                    max_value=2.0,
                    value=float(base_config.temperature),
                    step=0.05,
                )
            )
            max_response_tokens = int(
                st.number_input(
                    "Max response tokens",
                    min_value=64,
                    max_value=65536,
                    value=int(
                        min(base_config.max_response_tokens, reserved_output_tokens)
                    ),
                    step=128,
                )
            )
            stream_enabled = st.toggle("Stream responses", value=True)

        # 2. System instructions
        with st.expander("System instructions", expanded=False):
            system_prompt_input = st.text_area(
                "System prompt",
                value=st.session_state.system_prompt,
                height=140,
                help="Always preserved at the start of every request.",
            )
            if system_prompt_input != st.session_state.system_prompt:
                st.session_state.system_prompt = system_prompt_input
                store.update_conversation_settings(
                    active_conv.id,
                    system_prompt=system_prompt_input,
                )
            if st.button("Reset default system prompt", width="stretch"):
                st.session_state.system_prompt = DEFAULT_SYSTEM_PROMPT
                store.update_conversation_settings(
                    active_conv.id,
                    system_prompt=DEFAULT_SYSTEM_PROMPT,
                )
                st.rerun()

        # 3. RAG / documents
        with st.expander("RAG / documents", expanded=True):
            uploaded_files = st.file_uploader(
                "Upload PDF, TXT, or DOCX",
                type=["pdf", "txt", "docx"],
                accept_multiple_files=True,
                key=f"doc_uploader_{st.session_state.uploader_key}",
            )

            col_cs, col_co = st.columns(2)
            with col_cs:
                chunk_size = int(
                    st.number_input(
                        "Chunk size (chars)",
                        min_value=100,
                        max_value=4000,
                        value=int(base_config.chunk_size),
                        step=50,
                    )
                )
            with col_co:
                chunk_overlap = int(
                    st.number_input(
                        "Overlap (chars)",
                        min_value=0,
                        max_value=2000,
                        value=int(base_config.chunk_overlap),
                        step=25,
                    )
                )

            replace_kb = st.checkbox(
                "Replace existing documents on process",
                value=True,
                help="Uncheck only if you intentionally want to combine multiple upload batches.",
            )

            col_proc, col_clear_kb = st.columns(2)
            with col_proc:
                process_clicked = st.button(
                    "Process docs",
                    icon=":material/upload_file:",
                    type="primary",
                    width="stretch",
                    disabled=not uploaded_files,
                )
            with col_clear_kb:
                clear_kb_clicked = st.button(
                    "Clear KB",
                    icon=":material/delete_sweep:",
                    width="stretch",
                    disabled=not rag_engine.has_documents,
                )

            if clear_kb_clicked:
                rag_engine.clear_knowledge_base()
                st.session_state.uploader_key += 1
                st.session_state.last_ingestion_notice = (
                    "info",
                    "Document knowledge base cleared.",
                )
                st.rerun()

            if process_clicked and uploaded_files:
                if chunk_overlap >= chunk_size:
                    st.error("Chunk overlap must be smaller than chunk size.")
                else:
                    file_payloads = [
                        (uf.name, uf.getvalue()) for uf in uploaded_files
                    ]
                    with st.status("Indexing documents...", expanded=True) as status:
                        def _report_status(msg: str) -> None:
                            status.write(msg)

                        report = rag_engine.ingest_files(
                            files=file_payloads,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                            replace_existing=replace_kb,
                            status_callback=_report_status,
                        )
                        if report.total_chunks_added > 0 and not report.errors:
                            status.update(
                                label=f"Indexed {report.total_chunks_added} chunk(s)",
                                state="complete",
                            )
                        elif report.total_chunks_added > 0:
                            status.update(
                                label=f"Indexed {report.total_chunks_added} chunk(s) with warnings",
                                state="complete",
                            )
                        else:
                            status.update(
                                label="Document indexing failed",
                                state="error",
                            )

                    if report.errors:
                        st.session_state.last_ingestion_notice = (
                            "warning" if report.total_chunks_added > 0 else "error",
                            " | ".join(report.errors),
                        )
                    else:
                        st.session_state.last_ingestion_notice = (
                            "success",
                            f"Indexed {report.total_chunks_added} chunk(s) into session FAISS store.",
                        )

            if st.session_state.last_ingestion_notice:
                notice_kind, notice_msg = st.session_state.last_ingestion_notice
                if notice_kind == "success":
                    st.success(notice_msg)
                elif notice_kind == "warning":
                    st.warning(notice_msg)
                else:
                    st.info(notice_msg) if notice_kind == "info" else st.error(notice_msg)

            indexed_docs = rag_engine.get_indexed_documents()
            if indexed_docs:
                st.caption("Indexed documents:")
                for doc_name, count in indexed_docs.items():
                    st.markdown(f"- `{doc_name}` ({count} chunks)")
            else:
                st.caption("No documents indexed. Chat runs in normal mode.")

            retrieval_top_k = int(
                st.slider(
                    "Retrieval top-k",
                    min_value=1,
                    max_value=10,
                    value=int(base_config.retrieval_top_k),
                )
            )
            min_similarity = float(
                st.slider(
                    "Min relevance score",
                    min_value=0.0,
                    max_value=0.8,
                    value=float(base_config.min_similarity_score),
                    step=0.05,
                )
            )
            allow_general_fallback = st.checkbox(
                "Allow general fallback if docs lack answer",
                value=False,
                help="When enabled, answers outside document coverage are explicitly labeled as general knowledge.",
            )

        # Build active runtime configuration and validate
        active_config = AppConfig(
            groq_api_key=base_config.groq_api_key,
            tavily_api_key=base_config.tavily_api_key,
            groq_model=selected_model,
            manual_context_limit=manual_context_limit,
            conservative_context_limit=base_config.conservative_context_limit,
            reserved_output_tokens=reserved_output_tokens,
            safety_margin=safety_margin,
            temperature=temperature,
            max_response_tokens=max_response_tokens,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            retrieval_top_k=retrieval_top_k,
            min_similarity_score=min_similarity,
            embedding_model_name=base_config.embedding_model_name,
            system_prompt=st.session_state.system_prompt,
        )
        config_errors = active_config.validate(require_api_key=False)

        # 4. Context monitoring dashboard
        with st.expander("Context monitoring dashboard", expanded=True):
            if config_errors:
                st.error("Fix configuration errors to compute context budget.")
            else:
                stats = compute_idle_context_stats(active_config, rag_engine)
                source_label = LIMIT_SOURCE_LABELS.get(
                    stats.context_limit_source, stats.context_limit_source
                )
                st.markdown(f"**Chat:** `{active_conv.title}`")
                st.markdown(f"**Model:** `{stats.model}`")
                st.markdown(
                    f"**Context limit:** `{stats.context_limit:,}` tokens  \n"
                    f"*Source: {source_label}*"
                )
                if st.session_state.last_memory_used or active_conv.summary:
                    st.caption(
                        "Long-conversation memory active for this chat "
                        f"({active_conv.summarized_message_count} older message(s) summarized)."
                    )
                stored_mem_count = len(store.list_user_memories(user_id=DEFAULT_USER_ID))
                if stored_mem_count > 0:
                    st.caption(
                        f"Global cross-chat memory: {stored_mem_count} stored user fact(s) active across all chats."
                    )
                tavily_state = "Configured" if active_config.is_tavily_configured else "Missing TAVILY_API_KEY"
                st.caption(f"Live web search (Tavily): **{tavily_state}**")

                st.progress(
                    stats.usage_ratio,
                    text=f"Estimated input budget usage: {stats.usage_ratio * 100:.0f}%",
                )

                m1, m2 = st.columns(2)
                m1.metric("Est. input used", f"{stats.estimated_input_tokens:,}")
                m2.metric("Input budget", f"{stats.available_input_budget:,}")

                m3, m4 = st.columns(2)
                m3.metric("Remaining budget", f"{stats.remaining_input_budget:,}")
                m4.metric("Output reserve", f"{stats.reserved_output_tokens:,}")

                m5, m6 = st.columns(2)
                m5.metric("Safety margin", f"{stats.safety_margin:,}")
                m6.metric("RAG chunks used", f"{stats.rag_chunks_count}")

                m7, m8 = st.columns(2)
                m7.metric("Retained msgs", f"{stats.retained_messages_count}")
                m8.metric(
                    "Removed msgs / turns",
                    f"{stats.removed_messages_count} / {stats.removed_turns_count}",
                )

                st.caption(
                    f"Token counts are **estimates** via `{stats.estimator_method}` "
                    "(not exact provider-side token counts)."
                )

                if st.session_state.last_trim_warning:
                    st.warning(st.session_state.last_trim_warning)
                elif stats.warning:
                    st.warning(stats.warning)

    # ------------------------------------------------------------------
    # Main chat area
    # ------------------------------------------------------------------
    header_left, header_right = st.columns([3, 2])
    with header_left:
        st.title(":material/psychology: Context Window & RAG Chatbot")
        st.caption(
            f"Active chat: **{active_conv.title}** · "
            "Persistent multi-session memory with token budgeting & local FAISS RAG."
        )

    with header_right:
        ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns(4)
        with ctrl_col1:
            if st.button(
                "New Chat",
                icon=":material/add_comment:",
                width="stretch",
                help="Create a new chat while preserving previous conversations and documents.",
            ):
                new_conv = store.create_conversation(
                    model=active_config.groq_model,
                    system_prompt=st.session_state.system_prompt,
                )
                switch_to_conversation(new_conv.id)
                st.rerun()
        with ctrl_col2:
            if st.button(
                "Clear Chat",
                icon=":material/mop:",
                width="stretch",
                disabled=not st.session_state.messages,
                help="Clear messages in the active conversation only (documents remain indexed).",
            ):
                store.clear_conversation_messages(active_conv.id)
                global_memory_manager.invalidate_cache(user_id=DEFAULT_USER_ID)
                reset_conversation()
                st.rerun()
        with ctrl_col3:
            txt_export = format_chat_as_txt(
                st.session_state.messages,
                st.session_state.message_metadata,
                active_config.groq_model,
            )
            st.download_button(
                "TXT",
                data=txt_export,
                file_name="chat_history.txt",
                mime="text/plain",
                icon=":material/download:",
                width="stretch",
                disabled=not st.session_state.messages,
            )
        with ctrl_col4:
            json_export = format_chat_as_json(
                st.session_state.messages,
                st.session_state.message_metadata,
                active_config.groq_model,
            )
            st.download_button(
                "JSON",
                data=json_export,
                file_name="chat_history.json",
                mime="application/json",
                icon=":material/data_object:",
                width="stretch",
                disabled=not st.session_state.messages,
            )

    # API key & configuration readiness banner
    api_key_ready = active_config.is_api_key_configured
    if not api_key_ready:
        col_warn, col_reload = st.columns([4, 1])
        with col_warn:
            st.warning(
                "Groq API key is not configured. Copy `.env.example` to `.env`, set "
                "`GROQ_API_KEY=your_key`, and click **Reload .env** (or restart Streamlit). "
                "Sending messages is disabled until configured."
            )
        with col_reload:
            if st.button("Reload .env", icon=":material/refresh:", width="stretch"):
                load_config(env_path=ENV_PATH, override_env=True, validate_settings=False)
                st.rerun()

    if config_errors:
        for err in config_errors:
            st.error(err)

    if st.session_state.last_trim_warning:
        st.info(st.session_state.last_trim_warning, icon=":material/content_cut:")

    # Render existing conversation
    if not st.session_state.messages:
        mode_hint = (
            "Knowledge base active — ask questions grounded in your uploaded documents."
            if rag_engine.has_documents
            else "No documents uploaded — chatting in general mode, or upload PDF/TXT/DOCX files in the sidebar."
        )
        st.info(mode_hint, icon=":material/chat:")

    for idx, msg in enumerate(st.session_state.messages):
        role = msg["role"]
        with st.chat_message(role):
            st.markdown(msg["content"])
            if role == "assistant" and idx < len(st.session_state.message_metadata):
                render_sources_expander(
                    st.session_state.message_metadata[idx].get("sources", [])
                )

    can_send_messages = api_key_ready and not config_errors
    user_prompt = st.chat_input(
        "Ask a question about your documents or start a conversation...",
        disabled=not can_send_messages,
        submit_mode="disable",
    )

    if user_prompt and can_send_messages:
        cleaned_prompt = user_prompt.strip()
        if not cleaned_prompt:
            st.warning("Please enter a non-empty message.")
            return

        with st.chat_message("user"):
            st.markdown(cleaned_prompt)

        # Always read authoritative persisted history for this conversation ID only.
        fresh_conv = store.get_conversation(active_conv.id) or active_conv
        prior_history = [
            rec.to_chat_dict() for rec in store.get_messages(active_conv.id)
        ]

        with st.chat_message("assistant"):
            web_response: WebSearchResponse | None = None
            if should_use_web_search(cleaned_prompt):
                with st.status("🔍 Searching the web...", expanded=True) as web_status:
                    web_status.write("🔍 Searching the web...")
                    web_status.write("🌐 Retrieving live information...")
                    web_response = perform_live_web_search(
                        cleaned_prompt,
                        api_key=active_config.tavily_api_key,
                    )
                    web_status.write("📄 Analyzing search results...")
                    if web_response.status == "success":
                        web_status.write("✅ Preparing your answer...")
                        web_status.update(
                            label=(
                                f"✅ Retrieved {len(web_response.results)} live web source(s) "
                                f"({web_response.search_type})"
                            ),
                            state="complete",
                            expanded=False,
                        )
                    else:
                        web_status.update(
                            label="⚠️ Live web search issue",
                            state="error",
                            expanded=True,
                        )
                        st.warning(
                            web_response.error
                            or "Live web search did not return usable results."
                        )

            status_placeholder = st.empty()
            try:
                def _rag_status(msg: str) -> None:
                    status_placeholder.caption(msg)

                limit_info = active_config.context_limit_info
                prepared = rag_engine.prepare_budgeted_request(
                    user_query=cleaned_prompt,
                    chat_history=prior_history,
                    system_prompt=active_config.system_prompt,
                    model=active_config.groq_model,
                    model_context_limit=limit_info.limit,
                    reserved_output_tokens=active_config.reserved_output_tokens,
                    safety_margin=active_config.safety_margin,
                    top_k=active_config.retrieval_top_k,
                    min_score=active_config.min_similarity_score,
                    allow_general_fallback=allow_general_fallback,
                    status_callback=_rag_status,
                    conversation_summary=fresh_conv.summary,
                    summarized_message_count=fresh_conv.summarized_message_count,
                    global_memory_manager=global_memory_manager,
                    active_conversation_id=active_conv.id,
                    user_id=DEFAULT_USER_ID,
                    web_response=web_response,
                )
            except Exception as exc:
                status_placeholder.empty()
                st.error(f"Failed to prepare request: {exc}")
                return

            status_placeholder.empty()

            if not prepared.can_send:
                st.error(prepared.error or "Request exceeds available input token budget.")
                return

            if prepared.warning:
                st.session_state.last_trim_warning = prepared.warning
                st.warning(prepared.warning)
            else:
                st.session_state.last_trim_warning = None

            st.session_state.last_memory_used = prepared.memory_context_used

            # Update context monitoring snapshot before calling Groq
            st.session_state.last_context_stats = get_context_stats(
                model=active_config.groq_model,
                context_limit=limit_info.limit,
                context_limit_source=limit_info.source,
                context_limit_is_estimate=limit_info.is_estimate,
                reserved_output_tokens=active_config.reserved_output_tokens,
                safety_margin=active_config.safety_margin,
                trim_result=prepared.trim_result,
                rag_chunks_count=prepared.rag_chunks_used,
            )

            try:
                client = GroqChatClient(api_key=active_config.groq_api_key)
                if stream_enabled:
                    stream_gen = client.chat_completion(
                        messages=prepared.final_messages,
                        model=active_config.groq_model,
                        temperature=active_config.temperature,
                        max_tokens=active_config.max_response_tokens,
                        stream=True,
                    )
                    assistant_reply = str(st.write_stream(stream_gen))
                else:
                    with st.spinner("Waiting for Groq response..."):
                        assistant_reply = str(
                            client.chat_completion(
                                messages=prepared.final_messages,
                                model=active_config.groq_model,
                                temperature=active_config.temperature,
                                max_tokens=active_config.max_response_tokens,
                                stream=False,
                            )
                        )
                    st.markdown(assistant_reply)

                sources_meta = list(prepared.retrieval_result.sources)
                sources_meta.extend(build_web_sources_metadata(web_response))
                render_sources_expander(sources_meta)

                # Persist clean user + assistant turns to SQLite under active conversation ID.
                user_rec = store.add_message(active_conv.id, "user", cleaned_prompt)
                assistant_rec = store.add_message(
                    active_conv.id,
                    "assistant",
                    assistant_reply,
                    sources=sources_meta,
                )
                store.update_conversation_settings(
                    active_conv.id,
                    model=active_config.groq_model,
                    system_prompt=active_config.system_prompt,
                )

                # Extract global user memories & index turn embedding for cross-chat recall.
                global_memory_manager.record_interaction(
                    conversation_id=active_conv.id,
                    user_message=cleaned_prompt,
                    assistant_response=assistant_reply,
                    user_message_id=user_rec.id,
                    assistant_message_id=assistant_rec.id,
                    user_id=DEFAULT_USER_ID,
                )

                # Persist updated summary when older turns were trimmed beyond prior summary.
                trimmed_count = len(prepared.trimmed_messages)
                if trimmed_count > fresh_conv.summarized_message_count:
                    newly_trimmed = prepared.trimmed_messages[
                        fresh_conv.summarized_message_count :
                    ]
                    updated_summary = summarize_trimmed_turns(
                        trimmed_messages=newly_trimmed,
                        existing_summary=fresh_conv.summary,
                        groq_client=client,
                        model=active_config.groq_model,
                    )
                    store.update_conversation_summary(
                        active_conv.id,
                        summary=updated_summary,
                        summarized_message_count=trimmed_count,
                    )

                sync_active_conversation(store, base_config)
                st.rerun()

            except GroqClientError as exc:
                st.error(str(exc))
            except Exception:
                st.error(
                    "An unexpected error occurred while generating the response. Please try again."
                )


if __name__ == "__main__":
    main()
