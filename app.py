"""Streamlit frontend for Context Window Management + ChromaDB RAG Chatbot using Gemini API."""

from __future__ import annotations

import inspect
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st

from config import (
    DEFAULT_CHROMA_COLLECTION,
    DEFAULT_HF_IMAGE_MODEL,
    DEFAULT_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    ENV_PATH,
    SUGGESTED_GEMINI_MODELS,
    VECTOR_DB_DIR,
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
from gemini_client import GeminiChatClient, GeminiClientError
from image_generator import SUPPORTED_IMAGE_STYLES, generate_ai_image
from image_history import ConversationImageHistory
from image_search import (
    OnlineImageSearchResponse,
    fetch_image_bytes_safe,
    search_online_images,
)
from query_router import QueryRouteDecision, classify_user_query
from rag_engine import RAGEngine
from ui_theme import apply_sage_cream_theme
from url_memory import ConversationUrlMemory, is_url_followup_query
from url_reader import (
    UrlReadResponse,
    extract_urls_from_text,
    read_url_content,
)
from web_search import WebSearchResponse, perform_live_web_search

st.set_page_config(
    page_title="Context Window & RAG Gemini Chatbot",
    page_icon=":material/psychology:",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_MODEL_OPTION = "Custom model ID..."

LIMIT_SOURCE_LABELS = {
    "user_override": "User override",
    "known_registry": "Known Gemini model metadata",
    "conservative_estimate": "Conservative estimate (unverified model)",
}


def _call_with_supported_kwargs(func: Any, **kwargs: Any) -> Any:
    """Invoke a callable passing only arguments accepted by its signature."""
    sig = inspect.signature(func)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_var_kw:
        return func(**kwargs)

    pos_args: list[Any] = []
    kw_args: dict[str, Any] = {}
    for name, param in sig.parameters.items():
        if name in kwargs:
            if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                pos_args.append(kwargs[name])
            else:
                kw_args[name] = kwargs[name]
    return func(*pos_args, **kw_args)


def _get_field(obj: Any, *names: str, default: Any = None) -> Any:
    """Read the first non-None attribute or dict key from an object."""
    if obj is None:
        return default
    for name in names:
        if isinstance(obj, dict) and obj.get(name) is not None:
            return obj[name]
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return default


def _get_stored_urls_for_chat(url_memory: Any, conversation_id: str) -> list[Any]:
    """Safely retrieve stored URL records for a conversation."""
    for method_name in ("get_conversation_urls", "get_urls", "list_urls"):
        if hasattr(url_memory, method_name):
            res = getattr(url_memory, method_name)(conversation_id)
            return list(res) if res else []
    return []


def init_session_state(base_config: AppConfig) -> None:
    """Initialize Streamlit session state variables once per session."""
    if "conversation_store" not in st.session_state:
        st.session_state.conversation_store = ConversationStore()
    if "active_conversation_id" not in st.session_state:
        st.session_state.active_conversation_id = None
    if "loaded_conversation_id" not in st.session_state:
        st.session_state.loaded_conversation_id = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "message_metadata" not in st.session_state:
        st.session_state.message_metadata = []
    if "rag_engine" not in st.session_state:
        st.session_state.rag_engine = RAGEngine(
            collection_name=base_config.chroma_collection_name or DEFAULT_CHROMA_COLLECTION,
            persist_directory=VECTOR_DB_DIR,
        )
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
    if "last_route_info" not in st.session_state:
        st.session_state.last_route_info = None
    if "last_ingestion_notice" not in st.session_state:
        st.session_state.last_ingestion_notice = None
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    if "url_memory" not in st.session_state:
        st.session_state.url_memory = ConversationUrlMemory()
    if "image_history" not in st.session_state:
        st.session_state.image_history = ConversationImageHistory()
    if "selected_image_style" not in st.session_state:
        st.session_state.selected_image_style = "auto"
    if "pending_image_clarification" not in st.session_state:
        st.session_state.pending_image_clarification = None


def reset_conversation() -> None:
    """Reset transient UI telemetry without deleting the ChromaDB knowledge base."""
    st.session_state.messages = []
    st.session_state.message_metadata = []
    st.session_state.last_context_stats = None
    st.session_state.last_trim_warning = None
    st.session_state.last_memory_used = False
    st.session_state.last_route_info = None
    st.session_state.pending_image_clarification = None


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
        model=base_config.gemini_model,
        system_prompt=base_config.system_prompt,
    )

    if st.session_state.loaded_conversation_id != active_conv.id:
        st.session_state.last_context_stats = None
        st.session_state.last_trim_warning = None
        st.session_state.last_memory_used = False
        st.session_state.last_route_info = None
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
    st.session_state.last_route_info = None
    st.session_state.pending_image_clarification = None


def format_chat_as_txt(
    messages: list[dict[str, str]],
    metadata_list: list[dict[str, Any]],
    model: str,
) -> str:
    """Export conversation history as readable plain text."""
    lines = [
        "Context Window Management & RAG Chatbot (Gemini API + ChromaDB)",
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
            s
            for s in (meta.get("sources") or [])
            if s.get("kind")
            not in {"web_meta", "url_meta", "generated_image", "online_image", "route_meta"}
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
) -> ContextStats:
    """Compute live estimated context stats from current session messages and settings."""
    limit_info = active_config.context_limit_info
    if st.session_state.last_context_stats is not None:
        prev: ContextStats = st.session_state.last_context_stats
        try:
            return get_context_stats(
                model=active_config.gemini_model,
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
        model=active_config.gemini_model,
    )
    return get_context_stats(
        model=active_config.gemini_model,
        context_limit=limit_info.limit,
        context_limit_source=limit_info.source,
        context_limit_is_estimate=limit_info.is_estimate,
        reserved_output_tokens=active_config.reserved_output_tokens,
        safety_margin=active_config.safety_margin,
        rag_chunks_count=0,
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


def build_url_sources_metadata(url_response: UrlReadResponse | None) -> list[dict[str, Any]]:
    """Serialize extracted URL metadata for UI citation display and DB persistence."""
    if url_response is None:
        return []

    target_url = url_response.normalized_url or url_response.url
    preview_text = " ".join((url_response.content or "").split())[:400]
    if len(url_response.content or "") > 400:
        preview_text += "..."

    return [
        {
            "kind": "url",
            "source": url_response.title or target_url,
            "url": target_url,
            "content_type": url_response.content_type,
            "extraction_method": url_response.extraction_method,
            "fetched_at": url_response.fetched_at,
            "is_from_memory": bool(url_response.is_from_memory),
            "success": bool(url_response.success),
            "error": url_response.error,
            "preview": preview_text,
            "score": 1.0 if url_response.success else 0.0,
        }
    ]


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_online_image_bytes(image_url: str) -> bytes | None:
    """Cache fetched online photo bytes across Streamlit reruns."""
    return fetch_image_bytes_safe(image_url, timeout=6.0)


def render_online_image_results_in_message(
    sources: list[dict[str, Any]],
    message_idx: int,
) -> None:
    """Render online image search results in a responsive gallery with attribution."""
    if not sources:
        return

    online_images = [s for s in sources if s.get("kind") == "online_image"]
    if not online_images:
        return

    cols_per_row = min(3, len(online_images))
    for start in range(0, len(online_images), cols_per_row):
        row_items = online_images[start : start + cols_per_row]
        cols = st.columns(len(row_items))
        for offset, item in enumerate(row_items):
            img_url = str(item.get("image_url") or "").strip()
            title = str(item.get("title") or "Online Image").strip()
            source_url = str(item.get("source_url") or img_url).strip()
            source_domain = str(item.get("source_domain") or "web").strip()
            is_auth = bool(item.get("is_authoritative", False))

            with cols[offset]:
                with st.container(border=True):
                    img_bytes = _cached_online_image_bytes(img_url)
                    if img_bytes:
                        st.image(img_bytes, use_container_width=True)
                    else:
                        st.caption("Preview unavailable due to source host restrictions.")

                    st.markdown(f"**{title[:90]}**")
                    badge = "Verified / Reliable source" if is_auth else "Web source"
                    st.caption(f"Source: `{source_domain}` · {badge}")
                    if source_url:
                        st.markdown(f"[Open original source]({source_url})")
                    if img_url and img_url != source_url:
                        st.markdown(f"[Open direct image]({img_url})")


def render_generated_images_in_message(
    sources: list[dict[str, Any]],
    image_history: ConversationImageHistory,
    message_idx: int,
) -> None:
    """Render persisted AI-generated images with download buttons inside chat messages."""
    if not sources:
        return

    image_entries = [s for s in sources if s.get("kind") == "generated_image"]
    for img_idx, entry in enumerate(image_entries):
        file_path_str = str(entry.get("file_path") or "").strip()
        image_id = str(entry.get("image_id") or "").strip()
        prompt_text = str(entry.get("prompt") or "Generated AI image")
        style_text = str(entry.get("style") or "auto")
        model_text = str(entry.get("model") or DEFAULT_HF_IMAGE_MODEL)

        img_bytes = image_history.load_image_bytes(file_path_str)
        filename = (
            Path(file_path_str).name
            if file_path_str
            else f"generated_image_{message_idx}_{img_idx}.png"
        )

        if img_bytes:
            st.image(
                img_bytes,
                caption=f"Style: {style_text} · Model: {model_text}",
                use_container_width=True,
            )
            st.caption(f"Prompt: *{prompt_text}*")
            st.download_button(
                label="Download Image (PNG)",
                data=img_bytes,
                file_name=filename,
                mime="image/png",
                icon=":material/download:",
                key=f"dl_gen_img_{message_idx}_{img_idx}_{image_id or filename}",
            )
        else:
            st.warning(
                f"Generated image file is no longer available on disk (Prompt: {prompt_text})."
            )


def render_sources_expander(sources: list[dict[str, Any]]) -> None:
    """Render query route badge, retrieved ChromaDB citations, URL citations, and Live Web Sources."""
    if not sources:
        return

    route_meta = [s for s in sources if s.get("kind") == "route_meta"]
    if route_meta:
        rm = route_meta[0]
        cat = rm.get("category", "")
        caps = ", ".join(rm.get("capabilities") or [])
        if cat:
            st.caption(f"Route: **{cat}**" + (f" · Active: `{caps}`" if caps else ""))

    doc_sources = [
        s
        for s in sources
        if s.get("kind")
        not in {
            "web",
            "web_meta",
            "url",
            "url_meta",
            "generated_image",
            "online_image",
            "route_meta",
        }
    ]
    web_meta_list = [s for s in sources if s.get("kind") == "web_meta"]
    web_sources = [s for s in sources if s.get("kind") == "web"]
    url_sources = [s for s in sources if s.get("kind") == "url"]

    if doc_sources:
        with st.expander(f"Retrieved ChromaDB sources ({len(doc_sources)})", expanded=False):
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

    if url_sources:
        with st.expander(f"Read Webpage Source ({len(url_sources)})", expanded=False):
            for idx, src in enumerate(url_sources, start=1):
                title = src.get("source") or "Webpage"
                url = src.get("url") or ""
                content_type = src.get("content_type") or "webpage"
                method = src.get("extraction_method") or "html"
                from_mem = src.get("is_from_memory", False)
                status_badge = "From chat URL memory" if from_mem else "Fetched live"
                st.markdown(f"**{idx}. {title}**")
                st.caption(
                    f"Type: `{content_type}` · Extractor: `{method}` · `{status_badge}`"
                )
                if src.get("error"):
                    st.warning(src["error"])
                elif src.get("preview"):
                    st.write(src["preview"])
                if url:
                    st.markdown(f"[{url}]({url})")

    if web_meta_list or web_sources:
        meta = web_meta_list[0] if web_meta_list else {}
        status = meta.get("status", "success" if web_sources else "empty")
        search_type = meta.get("search_type", "general")
        performed_at = meta.get("search_performed_at", "")
        result_count = meta.get("result_count", len(web_sources))

        st.caption(
            f"Web search indicator: **{status.upper()}** · "
            f"Type: `{search_type}` · Results: `{result_count}`"
            + (f" · {performed_at}" if performed_at else "")
        )

        with st.expander("Live Web Sources", expanded=False):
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
    url_memory: ConversationUrlMemory = st.session_state.url_memory
    image_history: ConversationImageHistory = st.session_state.image_history

    try:
        active_conv = sync_active_conversation(store, base_config)
        conversations_list = store.list_conversations()
    except ConversationStoreError as exc:
        st.error(f"Conversation storage error: {exc}")
        return

    # ------------------------------------------------------------------
    # Sidebar: Conversations, Settings, ChromaDB Documents & Context Monitoring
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
                model=base_config.gemini_model,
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
                    url_memory.clear_conversation_urls(active_conv.id)
                    image_history.clear_conversation_images(active_conv.id)
                    global_memory_manager.invalidate_cache(user_id=DEFAULT_USER_ID)
                    remaining = store.list_conversations(limit=1)
                    if remaining:
                        switch_to_conversation(remaining[0].id)
                    else:
                        fresh = store.create_conversation(
                            model=base_config.gemini_model,
                            system_prompt=DEFAULT_SYSTEM_PROMPT,
                        )
                        switch_to_conversation(fresh.id)
                    st.rerun()

        st.markdown("## :material/tune: Workspace Controls")

        # 1. Gemini Model settings
        with st.expander("Gemini model settings", expanded=True):
            available_choices: list[str] = list(
                dict.fromkeys(
                    ([base_config.gemini_model] if base_config.gemini_model else [])
                    + list(st.session_state.account_models)
                    + SUGGESTED_GEMINI_MODELS
                )
            )
            if not available_choices:
                available_choices = [DEFAULT_MODEL]
            selector_options = available_choices + [CUSTOM_MODEL_OPTION]

            default_idx = (
                selector_options.index(base_config.gemini_model)
                if base_config.gemini_model in selector_options
                else 0
            )
            selected_choice = st.selectbox(
                "Gemini model",
                options=selector_options,
                index=default_idx,
                help="Select a Gemini model or choose 'Custom model ID...' to enter one manually.",
            )

            if selected_choice == CUSTOM_MODEL_OPTION:
                selected_model = st.text_input(
                    "Custom Gemini model ID",
                    value=base_config.gemini_model or DEFAULT_MODEL,
                    placeholder="e.g. gemini-2.5-flash",
                ).strip()
            else:
                selected_model = selected_choice

            if base_config.is_api_key_configured:
                if st.button(
                    "Verify model on Gemini API",
                    icon=":material/verified:",
                    width="stretch",
                ):
                    try:
                        client = GeminiChatClient(api_key=base_config.gemini_api_key)
                        check = client.verify_model_available(selected_model)
                        st.session_state.account_models = check.available_models
                        st.session_state.model_check_status = (
                            "success" if check.available else "error",
                            check.message,
                        )
                    except GeminiClientError as exc:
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
                        max_value=2097152,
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
                help="Always preserved at the start of every Gemini request.",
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

        # 3. ChromaDB RAG / documents
        with st.expander("ChromaDB RAG / documents", expanded=True):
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
                help="Uncheck to append additional documents to the persistent ChromaDB collection.",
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
                    "ChromaDB document collection cleared.",
                )
                st.rerun()

            if process_clicked and uploaded_files:
                if chunk_overlap >= chunk_size:
                    st.error("Chunk overlap must be smaller than chunk size.")
                else:
                    file_payloads = [
                        (uf.name, uf.getvalue()) for uf in uploaded_files
                    ]
                    with st.status("Indexing into ChromaDB...", expanded=True) as status:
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
                                label=f"Indexed {report.total_chunks_added} chunk(s) into ChromaDB",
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
                            f"Indexed {report.total_chunks_added} chunk(s) into persistent ChromaDB.",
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
                st.caption("Indexed ChromaDB documents:")
                for doc_name, count in indexed_docs.items():
                    st.markdown(f"- `{doc_name}` ({count} chunks)")
            else:
                st.caption("No documents indexed. General, coding, and web modes run directly.")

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
                help="Applies only to document questions when uploaded docs lack the requested answer.",
            )

        active_config = AppConfig(
            gemini_api_key=base_config.gemini_api_key,
            tavily_api_key=base_config.tavily_api_key,
            hf_token=base_config.hf_token,
            hf_image_model=base_config.hf_image_model,
            gemini_model=selected_model,
            chroma_collection_name=base_config.chroma_collection_name,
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

        # 4. URL Reader & AI Image Settings
        with st.expander("URL Reader & AI Image Settings", expanded=False):
            hf_state = (
                "Configured"
                if active_config.is_hf_configured
                else "Missing HF_TOKEN"
            )
            tavily_img_state = (
                "Configured"
                if active_config.is_tavily_configured
                else "Missing TAVILY_API_KEY"
            )
            st.caption(f"Online image search (Tavily): **{tavily_img_state}**")
            st.caption(f"AI image generation (Hugging Face): **{hf_state}**")
            st.caption(f"Image model: `{active_config.hf_image_model}`")

            if isinstance(SUPPORTED_IMAGE_STYLES, dict):
                style_options = list(SUPPORTED_IMAGE_STYLES.keys())
            else:
                style_options = list(SUPPORTED_IMAGE_STYLES)
            if "auto" not in style_options:
                style_options = ["auto"] + style_options

            current_style = st.session_state.selected_image_style
            style_idx = (
                style_options.index(current_style)
                if current_style in style_options
                else 0
            )
            st.session_state.selected_image_style = st.selectbox(
                "Default image style",
                options=style_options,
                index=style_idx,
                help="Used when generating AI images unless overridden in your prompt.",
            )

            stored_urls = _get_stored_urls_for_chat(url_memory, active_conv.id)
            st.caption(f"Remembered URLs in this chat: **{len(stored_urls)}**")
            if stored_urls and st.button(
                "Clear chat URL memory",
                width="stretch",
                key=f"clear_urls_{active_conv.id}",
            ):
                url_memory.clear_conversation_urls(active_conv.id)
                st.rerun()

        # 5. Context monitoring dashboard
        with st.expander("Context monitoring dashboard", expanded=True):
            if config_errors:
                st.error("Fix configuration errors to compute context budget.")
            else:
                stats = compute_idle_context_stats(active_config)
                source_label = LIMIT_SOURCE_LABELS.get(
                    stats.context_limit_source, stats.context_limit_source
                )
                st.markdown(f"**Chat:** `{active_conv.title}`")
                st.markdown(f"**Gemini Model:** `{stats.model}`")
                st.markdown(
                    f"**Context limit:** `{stats.context_limit:,}` tokens  \n"
                    f"*Source: {source_label}*"
                )
                if st.session_state.last_route_info:
                    st.caption(f"Last query route: **{st.session_state.last_route_info}**")
                if st.session_state.last_memory_used or active_conv.summary:
                    st.caption(
                        "Long-conversation memory active for this chat "
                        f"({active_conv.summarized_message_count} older message(s) summarized)."
                    )
                stored_mem_count = len(store.list_user_memories(user_id=DEFAULT_USER_ID))
                if stored_mem_count > 0:
                    st.caption(
                        f"Global cross-chat memory: {stored_mem_count} stored user fact(s) active."
                    )
                tavily_state = (
                    "Configured"
                    if active_config.is_tavily_configured
                    else "Missing TAVILY_API_KEY"
                )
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
                m6.metric("Chroma chunks used", f"{stats.rag_chunks_count}")

                m7, m8 = st.columns(2)
                m7.metric("Retained msgs", f"{stats.retained_messages_count}")
                m8.metric(
                    "Removed msgs / turns",
                    f"{stats.removed_messages_count} / {stats.removed_turns_count}",
                )

                st.caption(
                    f"Token counts are **estimates** via `{stats.estimator_method}`."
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
        st.title(":material/psychology: Context Window & RAG Gemini Chatbot")
        st.caption(
            f"Active chat: **{active_conv.title}** · "
            "Intelligent query routing with Gemini API, ChromaDB RAG & live web search."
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
                    model=active_config.gemini_model,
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
                help="Clear messages in the active conversation only (ChromaDB docs remain indexed).",
            ):
                store.clear_conversation_messages(active_conv.id)
                url_memory.clear_conversation_urls(active_conv.id)
                image_history.clear_conversation_images(active_conv.id)
                global_memory_manager.invalidate_cache(user_id=DEFAULT_USER_ID)
                reset_conversation()
                st.rerun()
        with ctrl_col3:
            txt_export = format_chat_as_txt(
                st.session_state.messages,
                st.session_state.message_metadata,
                active_config.gemini_model,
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
                active_config.gemini_model,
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

    api_key_ready = active_config.is_api_key_configured
    if not api_key_ready:
        col_warn, col_reload = st.columns([4, 1])
        with col_warn:
            st.warning(
                "Gemini API key is not configured. Copy `.env.example` to `.env`, set "
                "`GEMINI_API_KEY=your_key`, and click **Reload .env** (or restart Streamlit). "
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

    if not st.session_state.messages:
        mode_hint = (
            "ChromaDB knowledge base ready — ask general, coding, live web, or uploaded-document questions."
            if rag_engine.has_documents
            else "Ask any general, technical, coding, math, live web, or image question — or upload PDF/TXT/DOCX files in the sidebar."
        )
        st.info(mode_hint, icon=":material/chat:")

    for idx, msg in enumerate(st.session_state.messages):
        role = msg["role"]
        with st.chat_message(role):
            st.markdown(msg["content"])
            if role == "assistant" and idx < len(st.session_state.message_metadata):
                msg_sources = st.session_state.message_metadata[idx].get("sources", [])
                render_online_image_results_in_message(msg_sources, idx)
                render_generated_images_in_message(
                    msg_sources,
                    image_history,
                    idx,
                )
                render_sources_expander(msg_sources)

    can_send_messages = api_key_ready and not config_errors

    pending_clarify = st.session_state.pending_image_clarification
    forced_image_action: tuple[str, str, str] | None = None
    if (
        isinstance(pending_clarify, dict)
        and pending_clarify.get("conversation_id") == active_conv.id
        and can_send_messages
    ):
        clarify_subject = str(pending_clarify.get("subject") or "")
        clarify_style = str(pending_clarify.get("style") or "auto")
        c_col1, c_col2, c_col3 = st.columns([2, 2, 1])
        with c_col1:
            if st.button(
                f"Search online photos of '{clarify_subject}'",
                icon=":material/image_search:",
                width="stretch",
                key="btn_clarify_online_search",
            ):
                st.session_state.pending_image_clarification = None
                forced_image_action = ("online_search", clarify_subject, clarify_style)
        with c_col2:
            if st.button(
                f"Generate new AI image of '{clarify_subject}'",
                icon=":material/auto_awesome:",
                width="stretch",
                key="btn_clarify_ai_generate",
            ):
                st.session_state.pending_image_clarification = None
                forced_image_action = ("ai_generate", clarify_subject, clarify_style)
        with c_col3:
            if st.button("Dismiss", width="stretch", key="btn_clarify_dismiss"):
                st.session_state.pending_image_clarification = None
                st.rerun()

    user_prompt = st.chat_input(
        "Ask general questions, coding, math, live news, uploaded documents, or images...",
        disabled=not can_send_messages,
        submit_mode="disable",
    )

    if (user_prompt or forced_image_action) and can_send_messages:
        if forced_image_action is not None:
            forced_route, forced_subject, forced_style = forced_image_action
            cleaned_prompt = (
                f"Show me photos of {forced_subject}"
                if forced_route == "online_search"
                else f"Generate an image of {forced_subject}"
            )
        else:
            cleaned_prompt = (user_prompt or "").strip()
            forced_route = ""
            forced_subject = ""
            forced_style = st.session_state.selected_image_style

        if not cleaned_prompt:
            st.warning("Please enter a non-empty message.")
            return

        with st.chat_message("user"):
            st.markdown(cleaned_prompt)

        fresh_conv = store.get_conversation(active_conv.id) or active_conv
        prior_history = [
            rec.to_chat_dict() for rec in store.get_messages(active_conv.id)
        ]

        with st.chat_message("assistant"):
            # 1. Classify query into one of 10 categories with follow-up context awareness
            if forced_image_action is not None:
                route_decision = QueryRouteDecision(
                    category=(
                        "Image Search Requests"
                        if forced_route == "online_search"
                        else "AI Image Generation Requests"
                    ),
                    effective_query=forced_subject,
                    use_image_search=forced_route == "online_search",
                    use_image_generation=forced_route == "ai_generate",
                    image_route=forced_route,
                    image_subject=forced_subject,
                    image_style=forced_style,
                    active_capabilities=[
                        "Online Image Search"
                        if forced_route == "online_search"
                        else "AI Image Generation"
                    ],
                )
            else:
                route_decision = classify_user_query(
                    user_query=cleaned_prompt,
                    chat_history=prior_history,
                    has_documents=rag_engine.has_documents,
                    selected_image_style=st.session_state.selected_image_style,
                )

            st.session_state.last_route_info = route_decision.category
            route_meta_entry = {
                "kind": "route_meta",
                "category": route_decision.category,
                "capabilities": route_decision.active_capabilities,
                "is_followup": route_decision.is_followup,
            }

            if route_decision.image_route == "ambiguous":
                st.markdown(route_decision.image_clarification)
                st.session_state.pending_image_clarification = {
                    "conversation_id": active_conv.id,
                    "subject": route_decision.image_subject,
                    "style": route_decision.image_style,
                }
                store.add_message(active_conv.id, "user", cleaned_prompt)
                store.add_message(
                    active_conv.id,
                    "assistant",
                    route_decision.image_clarification,
                    sources=[route_meta_entry],
                )
                sync_active_conversation(store, base_config)
                st.rerun()

            if route_decision.use_image_search:
                st.session_state.pending_image_clarification = None
                subject = route_decision.image_subject or cleaned_prompt
                with st.status(
                    f"Searching online photos for '{subject}'...",
                    expanded=True,
                ) as img_search_status:
                    img_search_status.write("Searching reliable web sources for real photos...")
                    img_search_resp: OnlineImageSearchResponse = search_online_images(
                        subject_query=subject,
                        api_key=active_config.tavily_api_key,
                        max_images=6,
                        validate_urls=True,
                    )
                    if img_search_resp.status == "success":
                        img_search_status.update(
                            label=f"Found {len(img_search_resp.images)} online photo(s)",
                            state="complete",
                            expanded=False,
                        )
                    else:
                        img_search_status.update(
                            label="Online image search issue",
                            state="error",
                            expanded=True,
                        )

                if img_search_resp.status != "success":
                    st.error(
                        img_search_resp.error
                        or f"Could not find online photos for '{subject}'."
                    )
                    return

                online_image_sources = [route_meta_entry] + [
                    item.to_metadata_dict() for item in img_search_resp.images
                ]
                assistant_reply = (
                    f"Here are real photos found online for **{subject}** "
                    "(with original source attribution links below each image):"
                )
                st.markdown(assistant_reply)
                render_online_image_results_in_message(
                    online_image_sources,
                    len(st.session_state.messages),
                )

                user_rec = store.add_message(active_conv.id, "user", cleaned_prompt)
                assistant_rec = store.add_message(
                    active_conv.id,
                    "assistant",
                    assistant_reply,
                    sources=online_image_sources,
                )
                store.update_conversation_settings(
                    active_conv.id,
                    model=active_config.gemini_model,
                    system_prompt=active_config.system_prompt,
                )
                global_memory_manager.record_interaction(
                    conversation_id=active_conv.id,
                    user_message=cleaned_prompt,
                    assistant_response=assistant_reply,
                    user_message_id=user_rec.id,
                    assistant_message_id=assistant_rec.id,
                    user_id=DEFAULT_USER_ID,
                )
                sync_active_conversation(store, base_config)
                st.rerun()

            if route_decision.use_image_generation:
                st.session_state.pending_image_clarification = None
                if not active_config.is_hf_configured:
                    st.error(
                        "Hugging Face token (`HF_TOKEN`) is not configured in `.env`. "
                        "Add `HF_TOKEN=hf_...` to `.env` and click **Reload .env** to generate images."
                    )
                    return

                subject = route_decision.image_subject or cleaned_prompt
                resolved_style = (
                    st.session_state.selected_image_style
                    if st.session_state.selected_image_style != "auto"
                    else route_decision.image_style
                )

                with st.status("Generating AI image...", expanded=True) as img_status:
                    img_status.write(f"Prompt: **{subject}**")
                    img_status.write(
                        f"Style: `{resolved_style}` · Model: `{active_config.hf_image_model}`"
                    )
                    img_result = generate_ai_image(
                        prompt=subject,
                        hf_token=active_config.hf_token,
                        model=active_config.hf_image_model,
                        style=resolved_style,
                    )
                    if img_result.success:
                        img_status.update(
                            label="AI image generated",
                            state="complete",
                            expanded=False,
                        )
                    else:
                        img_status.update(
                            label="Image generation failed",
                            state="error",
                            expanded=True,
                        )

                if not img_result.success:
                    st.error(
                        img_result.error
                        or "Failed to generate image from Hugging Face."
                    )
                    return

                saved_record = image_history.save_generated_image(
                    conversation_id=active_conv.id,
                    result=img_result,
                )
                image_source_meta = [route_meta_entry, saved_record.to_source_metadata()]

                assistant_reply = (
                    f"Generated an AI image for **{img_result.prompt}** "
                    f"(Style: `{img_result.style}`, Model: `{img_result.model}`)."
                )
                st.markdown(assistant_reply)
                render_generated_images_in_message(
                    image_source_meta,
                    image_history,
                    len(st.session_state.messages),
                )

                user_rec = store.add_message(active_conv.id, "user", cleaned_prompt)
                assistant_rec = store.add_message(
                    active_conv.id,
                    "assistant",
                    assistant_reply,
                    sources=image_source_meta,
                )
                store.update_conversation_settings(
                    active_conv.id,
                    model=active_config.gemini_model,
                    system_prompt=active_config.system_prompt,
                )
                global_memory_manager.record_interaction(
                    conversation_id=active_conv.id,
                    user_message=cleaned_prompt,
                    assistant_response=assistant_reply,
                    user_message_id=user_rec.id,
                    assistant_message_id=assistant_rec.id,
                    user_id=DEFAULT_USER_ID,
                )
                sync_active_conversation(store, base_config)
                st.rerun()

            # 2. Check for explicit URL in prompt or follow-up to a previously read URL
            url_read_response: UrlReadResponse | None = None
            extracted_urls = extract_urls_from_text(cleaned_prompt)
            if extracted_urls:
                target_url = extracted_urls[0]
                with st.status(
                    f"Reading URL: {target_url}...", expanded=True
                ) as url_status:
                    url_status.write("Fetching webpage or document...")
                    url_read_response = read_url_content(target_url)
                    if url_read_response.success:
                        if hasattr(url_memory, "store_url_response"):
                            url_memory.store_url_response(active_conv.id, url_read_response)
                        elif hasattr(url_memory, "add_url_response"):
                            url_memory.add_url_response(active_conv.id, url_read_response)
                        elif hasattr(url_memory, "store_url"):
                            _call_with_supported_kwargs(
                                url_memory.store_url,
                                conversation_id=active_conv.id,
                                url_response=url_read_response,
                                response=url_read_response,
                                url=url_read_response.url,
                                title=url_read_response.title,
                                content=url_read_response.content,
                            )
                        elif hasattr(url_memory, "add_url"):
                            _call_with_supported_kwargs(
                                url_memory.add_url,
                                conversation_id=active_conv.id,
                                url_response=url_read_response,
                                response=url_read_response,
                                url=url_read_response.url,
                                title=url_read_response.title,
                                content=url_read_response.content,
                            )
                        url_status.write(
                            f"Extracted **{url_read_response.title or target_url}**"
                        )
                        url_status.update(
                            label=f"Read webpage: {url_read_response.title or target_url}",
                            state="complete",
                            expanded=False,
                        )
                    else:
                        url_status.update(
                            label="Could not read URL",
                            state="error",
                            expanded=True,
                        )
                        st.warning(
                            url_read_response.error
                            or f"Unable to extract content from {target_url}."
                        )
            else:
                stored_urls = _get_stored_urls_for_chat(url_memory, active_conv.id)
                is_followup = bool(stored_urls) and bool(
                    _call_with_supported_kwargs(
                        is_url_followup_query,
                        query=cleaned_prompt,
                        user_query=cleaned_prompt,
                        user_message=cleaned_prompt,
                        message=cleaned_prompt,
                        prompt=cleaned_prompt,
                        text=cleaned_prompt,
                        stored_urls=stored_urls,
                        urls=stored_urls,
                    )
                )
                if is_followup:
                    remembered_url = None
                    for method_name in (
                        "get_latest_url_response",
                        "get_latest_url",
                        "get_last_url",
                    ):
                        if hasattr(url_memory, method_name):
                            remembered_url = getattr(url_memory, method_name)(active_conv.id)
                            break
                    if remembered_url is None and stored_urls:
                        remembered_url = stored_urls[-1]

                    if remembered_url is not None:
                        if isinstance(remembered_url, UrlReadResponse):
                            url_read_response = remembered_url
                        else:
                            url_read_response = _call_with_supported_kwargs(
                                UrlReadResponse,
                                url=_get_field(remembered_url, "url", default=""),
                                normalized_url=_get_field(
                                    remembered_url, "normalized_url", "url", default=""
                                ),
                                title=_get_field(remembered_url, "title", default=""),
                                content=_get_field(remembered_url, "content", default=""),
                                content_type=_get_field(
                                    remembered_url, "content_type", default="webpage"
                                ),
                                extraction_method=_get_field(
                                    remembered_url, "extraction_method", default="memory"
                                ),
                                headings=_get_field(remembered_url, "headings", default=[]),
                                fetched_at=_get_field(remembered_url, "fetched_at", default=""),
                                success=True,
                                is_from_memory=True,
                            )
                        st.caption(
                            f"Using previously read link in this chat: "
                            f"`{url_read_response.title or url_read_response.url}`"
                        )

            # 3. Live Web Search (triggered ONLY when route_decision.use_web_search is True)
            web_response: WebSearchResponse | None = None
            if url_read_response is None and route_decision.use_web_search:
                search_query = route_decision.effective_query or cleaned_prompt
                with st.status("Searching the live web...", expanded=True) as web_status:
                    web_status.write("Retrieving verified live sources...")
                    web_response = perform_live_web_search(
                        search_query,
                        api_key=active_config.tavily_api_key,
                    )
                    if web_response.status == "success":
                        web_status.update(
                            label=(
                                f"Retrieved {len(web_response.results)} live web source(s) "
                                f"({web_response.search_type})"
                            ),
                            state="complete",
                            expanded=False,
                        )
                    else:
                        web_status.update(
                            label="Live web search issue",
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
                    model=active_config.gemini_model,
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
                    url_read_response=url_read_response,
                    route_decision=route_decision,
                )
            except Exception as exc:
                status_placeholder.empty()
                st.error(f"Failed to prepare Gemini request: {exc}")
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

            st.session_state.last_context_stats = get_context_stats(
                model=active_config.gemini_model,
                context_limit=limit_info.limit,
                context_limit_source=limit_info.source,
                context_limit_is_estimate=limit_info.is_estimate,
                reserved_output_tokens=active_config.reserved_output_tokens,
                safety_margin=active_config.safety_margin,
                trim_result=prepared.trim_result,
                rag_chunks_count=prepared.rag_chunks_used,
            )

            try:
                client = GeminiChatClient(api_key=active_config.gemini_api_key)
                if stream_enabled:
                    stream_gen = client.chat_completion(
                        messages=prepared.final_messages,
                        model=active_config.gemini_model,
                        temperature=active_config.temperature,
                        max_tokens=active_config.max_response_tokens,
                        stream=True,
                    )
                    assistant_reply = str(st.write_stream(stream_gen))
                else:
                    with st.spinner("Waiting for Gemini response..."):
                        assistant_reply = str(
                            client.chat_completion(
                                messages=prepared.final_messages,
                                model=active_config.gemini_model,
                                temperature=active_config.temperature,
                                max_tokens=active_config.max_response_tokens,
                                stream=False,
                            )
                        )
                    st.markdown(assistant_reply)

                sources_meta: list[dict[str, Any]] = [route_meta_entry]
                sources_meta.extend(prepared.retrieval_result.sources)
                sources_meta.extend(build_web_sources_metadata(web_response))
                sources_meta.extend(build_url_sources_metadata(url_read_response))
                render_sources_expander(sources_meta)

                user_rec = store.add_message(active_conv.id, "user", cleaned_prompt)
                assistant_rec = store.add_message(
                    active_conv.id,
                    "assistant",
                    assistant_reply,
                    sources=sources_meta,
                )
                store.update_conversation_settings(
                    active_conv.id,
                    model=active_config.gemini_model,
                    system_prompt=active_config.system_prompt,
                )

                global_memory_manager.record_interaction(
                    conversation_id=active_conv.id,
                    user_message=cleaned_prompt,
                    assistant_response=assistant_reply,
                    user_message_id=user_rec.id,
                    assistant_message_id=assistant_rec.id,
                    user_id=DEFAULT_USER_ID,
                )

                trimmed_count = len(prepared.trimmed_messages)
                if trimmed_count > fresh_conv.summarized_message_count:
                    newly_trimmed = prepared.trimmed_messages[
                        fresh_conv.summarized_message_count :
                    ]
                    updated_summary = summarize_trimmed_turns(
                        trimmed_messages=newly_trimmed,
                        existing_summary=fresh_conv.summary,
                        groq_client=client,
                        model=active_config.gemini_model,
                    )
                    store.update_conversation_summary(
                        active_conv.id,
                        summary=updated_summary,
                        summarized_message_count=trimmed_count,
                    )

                sync_active_conversation(store, base_config)
                st.rerun()

            except GeminiClientError as exc:
                st.error(str(exc))
            except Exception:
                st.error(
                    "An unexpected error occurred while generating the Gemini response. Please try again."
                )


if __name__ == "__main__":
    main()