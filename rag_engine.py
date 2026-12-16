"""End-to-end ChromaDB RAG workflow integrated with query routing and token budgeting."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Callable, Sequence

from config import DEFAULT_CHROMA_COLLECTION, VECTOR_DB_DIR
from context_manager import (
    TrimResult,
    count_total_tokens,
    estimate_tokens,
    trim_conversation,
)
from conversation_memory import (
    GlobalMemoryContext,
    GlobalMemoryManager,
    build_extractive_memory_summary,
    format_conversation_memory_block,
    retrieve_relevant_earlier_messages,
)
from conversation_store import DEFAULT_USER_ID
from document_loader import DocumentLoadError, load_document
from embedding_manager import EmbeddingError, EmbeddingManager
from gemini_client import format_live_web_prompt_section, format_url_prompt_section
from query_router import QueryRouteDecision
from text_chunker import ChunkingError, chunk_documents
from url_reader import UrlReadResponse
from vector_store import ChromaVectorStore, RetrievedChunk, VectorStoreError
from web_search import WebSearchResponse


@dataclass
class IngestionReport:
    """Summary of a document ingestion batch."""

    indexed_files: dict[str, int] = field(default_factory=dict)
    total_chunks_added: int = 0
    total_chunks_in_store: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass
class RetrievalResult:
    """Result of querying the ChromaDB collection for relevant document chunks."""

    has_knowledge_base: bool
    has_relevant_context: bool
    chunks: list[RetrievedChunk]
    formatted_context: str
    sources: list[dict[str, Any]]
    best_score: float | None = None
    rag_skipped: bool = False


@dataclass
class PreparedChatRequest:
    """Budget-verified chat request ready for Gemini plus dashboard telemetry."""

    final_messages: list[dict[str, str]]
    retained_history: list[dict[str, str]]
    trim_result: TrimResult
    retrieval_result: RetrievalResult
    rag_chunks_used: int
    rag_chunks_dropped_for_budget: int
    can_send: bool
    error: str | None = None
    warning: str | None = None
    trimmed_messages: list[dict[str, str]] = field(default_factory=list)
    recalled_earlier_messages: list[dict[str, str]] = field(default_factory=list)
    memory_context_used: bool = False
    global_memory_context: GlobalMemoryContext | None = None
    global_memories_used: int = 0
    historical_turns_used: int = 0
    web_search_used: bool = False
    web_results_count: int = 0


class RAGEngine:
    """Coordinates document ingestion, ChromaDB retrieval, and budget-aware prompting."""

    def __init__(
        self,
        embedding_manager: EmbeddingManager | None = None,
        vector_store: ChromaVectorStore | None = None,
        collection_name: str = DEFAULT_CHROMA_COLLECTION,
        persist_directory: str | Path | None = VECTOR_DB_DIR,
    ) -> None:
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.vector_store = vector_store or ChromaVectorStore(
            collection_name=collection_name,
            persist_directory=persist_directory,
        )

    @property
    def has_documents(self) -> bool:
        """Return True if at least one document chunk is indexed in ChromaDB."""
        return not self.vector_store.is_empty

    def clear_knowledge_base(self) -> None:
        """Clear all indexed documents and vectors from ChromaDB."""
        self.vector_store.clear()

    def get_indexed_documents(self) -> dict[str, int]:
        """Return source filename -> chunk count for currently indexed documents."""
        return self.vector_store.get_document_stats()

    def ingest_files(
        self,
        files: Sequence[str | Path | BinaryIO | tuple[str, bytes]],
        chunk_size: int = 700,
        chunk_overlap: int = 100,
        replace_existing: bool = True,
        status_callback: Callable[[str], None] | None = None,
    ) -> IngestionReport:
        """Extract, chunk, embed, and index uploaded documents into ChromaDB."""
        report = IngestionReport()
        if not files:
            return report

        staged_chunks = []
        staged_file_counts: dict[str, int] = {}

        for item in files:
            try:
                if isinstance(item, tuple) and len(item) == 2:
                    fname, raw = item
                    segments = load_document(raw, filename=fname)
                else:
                    segments = load_document(item)
                chunks = chunk_documents(
                    segments,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                if not chunks:
                    source_name = (
                        segments[0].metadata.get("source", "uploaded_file")
                        if segments
                        else "uploaded_file"
                    )
                    report.errors.append(
                        f"'{source_name}' produced no non-empty text chunks."
                    )
                    continue

                source_name = str(chunks[0].metadata.get("source", "uploaded_file"))
                staged_chunks.extend(chunks)
                staged_file_counts[source_name] = (
                    staged_file_counts.get(source_name, 0) + len(chunks)
                )
            except (DocumentLoadError, ChunkingError) as exc:
                report.errors.append(str(exc))
            except Exception as exc:
                report.errors.append(f"Unexpected error processing document: {exc}")

        if not staged_chunks:
            report.total_chunks_in_store = self.vector_store.total_chunks
            return report

        if status_callback is not None:
            status_callback(
                f"Generating embeddings for {len(staged_chunks)} chunk(s)..."
            )

        try:
            texts = [chunk.text for chunk in staged_chunks]
            embeddings = self.embedding_manager.embed_texts(
                texts,
                status_callback=status_callback,
            )
            if replace_existing:
                self.vector_store.clear()
            added = self.vector_store.add_chunks(staged_chunks, embeddings)
        except (EmbeddingError, VectorStoreError) as exc:
            report.errors.append(str(exc))
            report.total_chunks_in_store = self.vector_store.total_chunks
            return report

        report.indexed_files = staged_file_counts
        report.total_chunks_added = added
        report.total_chunks_in_store = self.vector_store.total_chunks
        return report

    @staticmethod
    def format_chunks(chunks: Sequence[RetrievedChunk]) -> str:
        """Format retrieved chunks with clear source and page labels."""
        blocks: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            source = chunk.metadata.get("source", "Unknown document")
            page = chunk.metadata.get("page")
            page_label = f", Page {page}" if page is not None else ""
            header = (
                f"[Source {idx}: {source}{page_label} | Relevance: {chunk.score:.2f}]"
            )
            blocks.append(f"{header}\n{chunk.text}")
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def build_sources_metadata(chunks: Sequence[RetrievedChunk]) -> list[dict[str, Any]]:
        """Extract clean source metadata records for UI citation display."""
        sources: list[dict[str, Any]] = []
        for chunk in chunks:
            preview = chunk.text[:180].replace("\n", " ").strip()
            if len(chunk.text) > 180:
                preview += "..."
            sources.append(
                {
                    "source": chunk.metadata.get("source", "Unknown document"),
                    "page": chunk.metadata.get("page"),
                    "chunk_index": chunk.metadata.get("chunk_index"),
                    "score": round(float(chunk.score), 4),
                    "preview": preview,
                }
            )
        return sources

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        min_score: float = 0.20,
        status_callback: Callable[[str], None] | None = None,
    ) -> RetrievalResult:
        """Embed the user question and retrieve top-k relevant chunks from ChromaDB."""
        if self.vector_store.is_empty:
            return RetrievalResult(
                has_knowledge_base=False,
                has_relevant_context=False,
                chunks=[],
                formatted_context="",
                sources=[],
                best_score=None,
            )

        query_vec = self.embedding_manager.embed_query(
            query,
            status_callback=status_callback,
        )
        raw_results = self.vector_store.search(
            query_embedding=query_vec,
            top_k=top_k,
            min_score=None,
        )
        best_score = raw_results[0].score if raw_results else None
        relevant = [chunk for chunk in raw_results if chunk.score >= min_score]

        if not relevant:
            return RetrievalResult(
                has_knowledge_base=True,
                has_relevant_context=False,
                chunks=[],
                formatted_context="",
                sources=[],
                best_score=best_score,
            )

        return RetrievalResult(
            has_knowledge_base=True,
            has_relevant_context=True,
            chunks=relevant,
            formatted_context=self.format_chunks(relevant),
            sources=self.build_sources_metadata(relevant),
            best_score=best_score,
        )

    @staticmethod
    def _build_rag_prefix(
        retrieval_result: RetrievalResult,
        selected_chunks: Sequence[RetrievedChunk],
        rag_requested: bool,
        allow_general_fallback: bool = False,
        has_live_web: bool = False,
    ) -> str:
        """Build document grounding context ONLY when RAG was intentionally requested."""
        if not rag_requested or retrieval_result.rag_skipped:
            return ""

        if not retrieval_result.has_knowledge_base:
            return (
                "### Document Grounding Notice\n"
                "The user asked about uploaded documents, but no documents are currently indexed "
                "in ChromaDB. Politely inform the user that no document has been uploaded yet and "
                "invite them to upload a PDF, TXT, or DOCX file in the sidebar.\n\n"
                "### User Question\n"
            )

        if selected_chunks:
            formatted = RAGEngine.format_chunks(selected_chunks)
            return (
                "### Retrieved Document Context (ChromaDB)\n"
                "Answer the user's document question using the retrieved excerpts below. "
                "Cite the document filename and page number where available. "
                "If the excerpts do not contain enough information for part of the question, "
                "state that clearly rather than assuming facts from the document.\n\n"
                f"{formatted}\n\n"
                "### User Question\n"
            )

        if has_live_web or allow_general_fallback:
            return (
                "### Document Grounding Notice\n"
                "The uploaded documents were searched in ChromaDB, and no matching excerpts were found "
                "for that part of the question. State clearly that the uploaded document does not "
                "contain that information, and answer any remaining parts using verified live search "
                "results or clearly labeled general knowledge.\n\n"
                "### User Question\n"
            )

        return (
            "### Document Grounding Notice\n"
            "The uploaded documents were searched in ChromaDB, and no relevant excerpts were found "
            "to answer this question. Clearly inform the user that the requested information is not "
            "available in the uploaded document.\n\n"
            "### User Question\n"
        )

    def prepare_budgeted_request(
        self,
        user_query: str,
        chat_history: Sequence[dict[str, str]],
        system_prompt: str,
        model: str,
        model_context_limit: int,
        reserved_output_tokens: int,
        safety_margin: int,
        top_k: int = 4,
        min_score: float = 0.20,
        allow_general_fallback: bool = False,
        encoder: Any | None = None,
        use_tiktoken: bool = True,
        status_callback: Callable[[str], None] | None = None,
        conversation_summary: str = "",
        summarized_message_count: int = 0,
        memory_top_k: int = 4,
        global_memory_manager: GlobalMemoryManager | None = None,
        active_conversation_id: str = "",
        user_id: str = DEFAULT_USER_ID,
        global_memory_top_k: int = 6,
        global_history_top_k: int = 4,
        web_response: WebSearchResponse | None = None,
        url_read_response: UrlReadResponse | None = None,
        route_decision: QueryRouteDecision | None = None,
    ) -> PreparedChatRequest:
        """Assemble routed context (Memory + selective RAG + Web/URL + Formatting) within token budget."""
        clean_query = (user_query or "").strip()
        rag_requested = True if route_decision is None else bool(route_decision.use_rag)
        retrieval_query = (
            route_decision.effective_query
            if (route_decision is not None and route_decision.effective_query)
            else clean_query
        )

        # Retrieve global user memory only when helpful (skip for pure isolated arithmetic)
        global_ctx: GlobalMemoryContext | None = None
        skip_global_memory = (
            route_decision is not None
            and route_decision.category == "Mathematical Questions"
        )
        if global_memory_manager is not None and not skip_global_memory:
            global_ctx = global_memory_manager.retrieve_global_context(
                query=retrieval_query,
                active_conversation_id=active_conversation_id,
                user_id=user_id,
                memory_top_k=global_memory_top_k,
                history_top_k=global_history_top_k,
                status_callback=status_callback,
            )

        has_global_memory = bool(
            global_ctx and (global_ctx.user_memories or global_ctx.historical_turns)
        )
        has_live_web = bool(web_response is not None)

        # Selective ChromaDB RAG retrieval: only run when route_decision requires RAG
        if rag_requested:
            retrieval = self.retrieve(
                query=retrieval_query,
                top_k=top_k,
                min_score=min_score,
                status_callback=status_callback,
            )
        else:
            retrieval = RetrievalResult(
                has_knowledge_base=self.has_documents,
                has_relevant_context=False,
                chunks=[],
                formatted_context="",
                sources=[],
                best_score=None,
                rag_skipped=True,
            )

        clean_history = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in chat_history
            if str(m.get("role", "")).lower() in {"user", "assistant"}
        ]
        raw_messages = clean_history + [{"role": "user", "content": clean_query}]

        selected_chunks = list(retrieval.chunks)
        initial_chunk_count = len(selected_chunks)
        dropped_for_budget = 0

        rag_prefix = self._build_rag_prefix(
            retrieval_result=retrieval,
            selected_chunks=selected_chunks,
            rag_requested=rag_requested,
            allow_general_fallback=allow_general_fallback,
            has_live_web=has_live_web,
        )

        formatting_block = (
            route_decision.formatting_instruction
            if (route_decision is not None and route_decision.formatting_instruction)
            else ""
        )
        global_mem_text = global_ctx.formatted_global_memory if global_ctx else ""
        global_hist_text = global_ctx.formatted_historical_turns if global_ctx else ""
        web_text = (
            format_live_web_prompt_section(
                web_response,
                max_results_in_prompt=6,
                max_raw_chars_per_source=550,
            )
            if web_response is not None
            else ""
        )
        url_text = (
            format_url_prompt_section(url_read_response, max_chars=12000)
            if url_read_response is not None
            else ""
        )

        def _join_sections(*parts: str) -> str:
            return "\n\n".join(p.strip() for p in parts if p and p.strip())

        effective_system_prompt = _join_sections(
            system_prompt,
            formatting_block,
            global_mem_text,
            global_hist_text,
            web_text,
            url_text,
        )
        used_global_memories = len(global_ctx.user_memories) if global_ctx else 0
        used_historical_turns = len(global_ctx.historical_turns) if global_ctx else 0

        trim_result = trim_conversation(
            messages=raw_messages,
            system_prompt=effective_system_prompt,
            model_context_limit=model_context_limit,
            reserved_output_tokens=reserved_output_tokens,
            safety_margin=safety_margin,
            rag_context=rag_prefix,
            model=model,
            encoder=encoder,
            use_tiktoken=use_tiktoken,
        )

        # Compact web content if needed on smaller manual context windows
        if not trim_result.can_send and web_response is not None:
            for max_res, max_raw, max_tot in ((4, 250, 3500), (3, 0, 2000), (2, 0, 1200)):
                compact_web = format_live_web_prompt_section(
                    web_response,
                    max_results_in_prompt=max_res,
                    max_raw_chars_per_source=max_raw,
                    max_total_chars=max_tot,
                )
                candidate_sys = _join_sections(
                    system_prompt,
                    formatting_block,
                    global_mem_text,
                    global_hist_text,
                    compact_web,
                    url_text,
                )
                candidate_trim = trim_conversation(
                    messages=raw_messages,
                    system_prompt=candidate_sys,
                    model_context_limit=model_context_limit,
                    reserved_output_tokens=reserved_output_tokens,
                    safety_margin=safety_margin,
                    rag_context=rag_prefix,
                    model=model,
                    encoder=encoder,
                    use_tiktoken=use_tiktoken,
                )
                web_text = compact_web
                effective_system_prompt = candidate_sys
                trim_result = candidate_trim
                if trim_result.can_send:
                    break

        # Compact URL content if needed
        if not trim_result.can_send and url_read_response is not None:
            for max_url_chars in (6000, 3000, 1500):
                compact_url = format_url_prompt_section(
                    url_read_response,
                    max_chars=max_url_chars,
                )
                candidate_sys = _join_sections(
                    system_prompt,
                    formatting_block,
                    global_mem_text,
                    global_hist_text,
                    web_text,
                    compact_url,
                )
                candidate_trim = trim_conversation(
                    messages=raw_messages,
                    system_prompt=candidate_sys,
                    model_context_limit=model_context_limit,
                    reserved_output_tokens=reserved_output_tokens,
                    safety_margin=safety_margin,
                    rag_context=rag_prefix,
                    model=model,
                    encoder=encoder,
                    use_tiktoken=use_tiktoken,
                )
                url_text = compact_url
                effective_system_prompt = candidate_sys
                trim_result = candidate_trim
                if trim_result.can_send:
                    break

        # Degrade cross-chat turns / global memories gracefully on tight budgets
        if not trim_result.can_send and global_hist_text:
            candidate_sys = _join_sections(
                system_prompt, formatting_block, global_mem_text, web_text, url_text
            )
            candidate_trim = trim_conversation(
                messages=raw_messages,
                system_prompt=candidate_sys,
                model_context_limit=model_context_limit,
                reserved_output_tokens=reserved_output_tokens,
                safety_margin=safety_margin,
                rag_context=rag_prefix,
                model=model,
                encoder=encoder,
                use_tiktoken=use_tiktoken,
            )
            if candidate_trim.can_send or not selected_chunks:
                effective_system_prompt = candidate_sys
                trim_result = candidate_trim
                used_historical_turns = 0

        if not trim_result.can_send and global_mem_text and not selected_chunks:
            candidate_sys = _join_sections(
                system_prompt, formatting_block, web_text, url_text
            )
            candidate_trim = trim_conversation(
                messages=raw_messages,
                system_prompt=candidate_sys,
                model_context_limit=model_context_limit,
                reserved_output_tokens=reserved_output_tokens,
                safety_margin=safety_margin,
                rag_context=rag_prefix,
                model=model,
                encoder=encoder,
                use_tiktoken=use_tiktoken,
            )
            if candidate_trim.can_send:
                effective_system_prompt = candidate_sys
                trim_result = candidate_trim
                used_global_memories = 0
                used_historical_turns = 0

        # Reduce retrieved ChromaDB chunks if still over budget
        while not trim_result.can_send and selected_chunks:
            if len(selected_chunks) > 1:
                selected_chunks.pop()
                dropped_for_budget += 1
            else:
                last_chunk = selected_chunks[0]
                if len(last_chunk.text) > 200:
                    shortened_len = max(120, len(last_chunk.text) // 2)
                    selected_chunks[0] = RetrievedChunk(
                        text=last_chunk.text[:shortened_len].rstrip() + "...",
                        score=last_chunk.score,
                        metadata=last_chunk.metadata,
                    )
                else:
                    selected_chunks.pop()
                    dropped_for_budget += 1

            rag_prefix = self._build_rag_prefix(
                retrieval_result=retrieval,
                selected_chunks=selected_chunks,
                rag_requested=rag_requested,
                allow_general_fallback=allow_general_fallback,
                has_live_web=has_live_web,
            )
            trim_result = trim_conversation(
                messages=raw_messages,
                system_prompt=effective_system_prompt,
                model_context_limit=model_context_limit,
                reserved_output_tokens=reserved_output_tokens,
                safety_margin=safety_margin,
                rag_context=rag_prefix,
                model=model,
                encoder=encoder,
                use_tiktoken=use_tiktoken,
            )

        if not trim_result.can_send and rag_prefix:
            trim_without_rag = trim_conversation(
                messages=raw_messages,
                system_prompt=effective_system_prompt,
                model_context_limit=model_context_limit,
                reserved_output_tokens=reserved_output_tokens,
                safety_margin=safety_margin,
                rag_context="",
                model=model,
                encoder=encoder,
                use_tiktoken=use_tiktoken,
            )
            if trim_without_rag.can_send:
                rag_prefix = ""
                trim_result = trim_without_rag

        if not trim_result.can_send:
            return PreparedChatRequest(
                final_messages=trim_result.final_messages,
                retained_history=trim_result.retained_history,
                trim_result=trim_result,
                retrieval_result=retrieval,
                rag_chunks_used=0,
                rag_chunks_dropped_for_budget=dropped_for_budget,
                can_send=False,
                error=trim_result.error,
                warning=trim_result.warning,
                global_memory_context=global_ctx,
                global_memories_used=used_global_memories,
                historical_turns_used=used_historical_turns,
            )

        # Long-conversation memory: recall relevant trimmed turns + summary within budget
        trimmed_messages: list[dict[str, str]] = []
        recalled_earlier: list[dict[str, str]] = []
        memory_context_used = has_global_memory

        if trim_result.removed_messages_count > 0 and clean_history:
            trimmed_messages = clean_history[: trim_result.removed_messages_count]
            recalled_earlier = retrieve_relevant_earlier_messages(
                query=retrieval_query,
                trimmed_messages=trimmed_messages,
                top_k=memory_top_k,
            )
            unsummarized_slice = (
                trimmed_messages[summarized_message_count:]
                if summarized_message_count < len(trimmed_messages)
                else []
            )
            effective_summary = (
                build_extractive_memory_summary(
                    unsummarized_slice,
                    existing_summary=conversation_summary,
                )
                if unsummarized_slice
                else conversation_summary
            )

            candidate_blocks = [
                (
                    format_conversation_memory_block(
                        summary=effective_summary,
                        recalled_messages=recalled_earlier,
                    ),
                    recalled_earlier,
                ),
                (
                    format_conversation_memory_block(
                        summary=effective_summary,
                        recalled_messages=(),
                    ),
                    [],
                ),
            ]

            for mem_block, mem_recalled in candidate_blocks:
                if not mem_block:
                    continue
                enriched_system = _join_sections(effective_system_prompt, mem_block)
                mem_trim = trim_conversation(
                    messages=raw_messages,
                    system_prompt=enriched_system,
                    model_context_limit=model_context_limit,
                    reserved_output_tokens=reserved_output_tokens,
                    safety_margin=safety_margin,
                    rag_context=rag_prefix,
                    model=model,
                    encoder=encoder,
                    use_tiktoken=use_tiktoken,
                )
                if mem_trim.can_send:
                    trim_result = mem_trim
                    trimmed_messages = clean_history[: trim_result.removed_messages_count]
                    recalled_earlier = mem_recalled
                    memory_context_used = True
                    break

        final_messages = [dict(m) for m in trim_result.final_messages]
        grounded_content = f"{rag_prefix}{clean_query}" if rag_prefix else clean_query
        if final_messages and final_messages[-1]["role"] == "user":
            final_messages[-1]["content"] = grounded_content

        non_system_final = [m for m in final_messages if m["role"] != "system"]
        exact_check = count_total_tokens(
            messages=non_system_final,
            system_prompt=trim_result.system_prompt,
            rag_context="",
            model=model,
            encoder=encoder,
            use_tiktoken=use_tiktoken,
        )
        if exact_check.total_tokens > trim_result.available_input_budget:
            error_msg = (
                f"Prepared request ({exact_check.total_tokens} est. tokens) exceeds "
                f"available input budget ({trim_result.available_input_budget} tokens)."
            )
            trim_result.can_send = False
            trim_result.error = error_msg
            return PreparedChatRequest(
                final_messages=final_messages,
                retained_history=trim_result.retained_history,
                trim_result=trim_result,
                retrieval_result=retrieval,
                rag_chunks_used=len(selected_chunks),
                rag_chunks_dropped_for_budget=dropped_for_budget,
                can_send=False,
                error=error_msg,
                warning=trim_result.warning,
            )

        trim_result.estimated_tokens_after = exact_check.total_tokens
        trim_result.remaining_input_budget = (
            trim_result.available_input_budget - exact_check.total_tokens
        )
        if rag_prefix:
            trim_result.rag_tokens = estimate_tokens(
                rag_prefix,
                model=model,
                encoder=encoder,
                use_tiktoken=use_tiktoken,
            )

        adjusted_retrieval = RetrievalResult(
            has_knowledge_base=retrieval.has_knowledge_base,
            has_relevant_context=bool(selected_chunks),
            chunks=selected_chunks,
            formatted_context=self.format_chunks(selected_chunks)
            if selected_chunks
            else "",
            sources=self.build_sources_metadata(selected_chunks)
            if selected_chunks
            else [],
            best_score=retrieval.best_score,
            rag_skipped=retrieval.rag_skipped,
        )

        extra_warnings = []
        if trim_result.warning:
            extra_warnings.append(trim_result.warning)
        if dropped_for_budget > 0:
            extra_warnings.append(
                f"Reduced retrieved RAG context from {initial_chunk_count} to "
                f"{len(selected_chunks)} chunk(s) to stay within the input token budget."
            )

        combined_warning = " ".join(extra_warnings) if extra_warnings else None
        trim_result.warning = combined_warning

        return PreparedChatRequest(
            final_messages=final_messages,
            retained_history=trim_result.retained_history,
            trim_result=trim_result,
            retrieval_result=adjusted_retrieval,
            rag_chunks_used=len(selected_chunks),
            rag_chunks_dropped_for_budget=dropped_for_budget,
            can_send=True,
            error=None,
            warning=combined_warning,
            trimmed_messages=trimmed_messages,
            recalled_earlier_messages=recalled_earlier,
            memory_context_used=memory_context_used,
            global_memory_context=global_ctx,
            global_memories_used=used_global_memories,
            historical_turns_used=used_historical_turns,
            web_search_used=bool(web_response and web_response.search_used),
            web_results_count=len(web_response.results) if web_response else 0,
        )