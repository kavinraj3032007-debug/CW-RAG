"""Global cross-conversation memory extraction, semantic retrieval, and summarization."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from conversation_store import (
    DEFAULT_USER_ID,
    ConversationStore,
    ConversationTurnEmbeddingRecord,
    UserMemoryRecord,
)
from embedding_manager import EmbeddingError, EmbeddingManager
from text_chunker import TextChunk
from vector_store import FaissVectorStore

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "how", "i", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or",
    "our", "please", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "to", "us", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "you", "your",
}

RECALL_CUE_TERMS = {
    "earlier", "previous", "before", "discuss", "discussed", "mention",
    "mentioned", "remember", "project", "topic", "continue", "left",
    "summarize", "summary", "recap", "said", "told", "name", "college",
    "university", "course", "studying", "study", "skills", "languages",
    "know", "developing", "building", "framework", "backend", "who",
}

PERSONAL_QUERY_PHRASES = (
    "my name", "who am i", "what am i studying", "which course", "my course",
    "my degree", "my college", "which college", "my university", "my school",
    "my project", "which project", "what project", "am i developing",
    "am i building", "am i working on", "do i know", "my skills",
    "programming languages", "tech stack", "framework did i", "did i mention",
    "did we discuss", "what did i say", "about me", "remember me",
    "where do i live", "where do i work", "my preference", "do i prefer",
)

DOCUMENT_QUERY_TERMS = {
    "document", "documents", "pdf", "file", "files", "uploaded", "page",
    "section", "docx", "txt", "excerpt", "attachment",
}

DECLARATIVE_CUE_PHRASES = (
    "i am ", "i'm ", "we are ", "my project", "my name", "my college",
    "using ", "built with", "stack", "framework", "backend", "frontend",
    "database", "requirement", "goal", "decided", "prefer", "working on",
    "developing", "studying", "i know ",
)

CORRECTION_CUES = (
    "actually", "correction", "corrected", "changed to", "change my",
    "updated", "update my", "instead", "no longer", "switched to",
    "moved to", "not anymore", "now my", "now i",
)

APPEND_CUES = ("also", "additionally", "besides", "plus", "as well")

NON_NAME_PREFIXES = (
    "studying", "developing", "building", "working", "using", "learning",
    "looking", "trying", "making", "creating", "planning", "testing",
    "writing", "doing", "pursuing", "interested", "happy", "glad", "sorry",
    "confused", "asking", "from", "at", "in", "on", "a ", "an ", "the ",
)

INTENT_CATEGORY_HINTS: dict[str, set[str]] = {
    "identity": {"name", "who", "called", "identity"},
    "education": {
        "course", "studying", "study", "degree", "major", "branch",
        "college", "university", "school", "institute", "education",
    },
    "project": {
        "project", "developing", "building", "app", "application", "system",
        "backend", "framework", "stack",
    },
    "skills": {
        "skill", "skills", "language", "languages", "programming", "tech",
        "technology", "technologies", "stack", "tools", "know",
    },
    "work": {"work", "job", "company", "role", "intern", "internship"},
    "location": {"live", "living", "city", "location", "from", "stay"},
    "preference": {"prefer", "preference", "favorite", "favourite", "like"},
}


@dataclass(frozen=True)
class ExtractedMemoryFact:
    """Structured fact extracted from a user message."""

    memory_key: str
    memory_category: str
    extracted_memory: str
    is_correction: bool = False
    merge_mode: str = "replace"  # "replace" or "append"


@dataclass(frozen=True)
class RetrievedHistoricalTurn:
    """A relevant historical turn retrieved across conversations."""

    conversation_id: str
    user_message: str
    assistant_response: str
    score: float
    created_at: str


@dataclass(frozen=True)
class GlobalMemoryContext:
    """Combined global user memories and cross-conversation historical turns."""

    intent: str
    user_memories: list[UserMemoryRecord] = field(default_factory=list)
    historical_turns: list[RetrievedHistoricalTurn] = field(default_factory=list)
    formatted_global_memory: str = ""
    formatted_historical_turns: str = ""


def _tokenize_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9_+#.-]+", (text or "").lower())
    return {t for t in tokens if len(t) > 1 and t not in STOPWORDS}


def _is_recall_query(query: str) -> bool:
    raw_tokens = set(re.findall(r"[a-zA-Z0-9_]+", (query or "").lower()))
    return bool(raw_tokens & RECALL_CUE_TERMS)


def identify_user_intent(query: str) -> str:
    """Classify the user's question intent before memory and RAG retrieval."""
    low = " ".join((query or "").lower().split())
    if any(phrase in low for phrase in PERSONAL_QUERY_PHRASES) or _is_recall_query(low):
        # If explicitly asking about uploaded documents without personal cues, tag document_rag.
        tokens = set(re.findall(r"[a-zA-Z0-9_]+", low))
        if (tokens & DOCUMENT_QUERY_TERMS) and not any(
            p in low for p in PERSONAL_QUERY_PHRASES
        ):
            return "document_rag"
        return "memory_recall"

    tokens = set(re.findall(r"[a-zA-Z0-9_]+", low))
    if tokens & DOCUMENT_QUERY_TERMS:
        return "document_rag"
    return "general_or_hybrid"


def _clean_extracted_phrase(raw: str) -> str:
    cleaned = " ".join((raw or "").strip().split())
    cleaned = cleaned.strip(" .,;:!?\"'")
    return cleaned


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", (text or "").strip())
    return [p.strip() for p in parts if p and p.strip()]


def _has_correction_cue(text: str) -> bool:
    low = text.lower()
    return any(cue in low for cue in CORRECTION_CUES)


def _has_append_cue(text: str) -> bool:
    low = text.lower()
    return any(re.search(rf"\b{re.escape(cue)}\b", low) for cue in APPEND_CUES)


def extract_user_memories(user_message: str) -> list[ExtractedMemoryFact]:
    """Extract structured, deduplicated user facts from a user message.

    Handles identity, education/course, college/university, project, skills,
    backend/tech stack, location, work, and preferences, including updates/corrections.
    """
    text = (user_message or "").strip()
    if not text:
        return []

    # Do not extract memories from pure questions.
    facts_by_key: dict[str, ExtractedMemoryFact] = {}

    for sentence in _split_sentences(text):
        stripped = sentence.strip()
        if stripped.endswith("?"):
            continue

        is_corr = _has_correction_cue(stripped)
        is_append = _has_append_cue(stripped) and not is_corr

        # 1. Name extraction
        name_match = re.search(
            r"\b(?:my\s+name\s+is|call\s+me|i\s+am|i'm)\s+([A-Za-z][A-Za-z .'-]{1,40})",
            stripped,
            flags=re.IGNORECASE,
        )
        if name_match:
            candidate = _clean_extracted_phrase(name_match.group(1))
            low_cand = candidate.lower()
            if (
                candidate
                and not any(low_cand.startswith(prefix) for prefix in NON_NAME_PREFIXES)
                and len(candidate.split()) <= 4
                and not any(
                    word in low_cand.split()
                    for word in ("student", "developer", "engineer", "from", "using")
                )
            ):
                facts_by_key["user_name"] = ExtractedMemoryFact(
                    memory_key="user_name",
                    memory_category="identity",
                    extracted_memory=f"User's name is {candidate}.",
                    is_correction=is_corr,
                    merge_mode="replace",
                )

        # 2. Course + optional "at <College>" extraction
        study_match = re.search(
            r"\b(?:i\s+am|i'm)\s+(?:currently\s+)?(?:studying|pursuing|doing)\s+(.+)",
            stripped,
            flags=re.IGNORECASE,
        )
        if study_match:
            rest = _clean_extracted_phrase(study_match.group(1))
            at_split = re.split(r"\s+\bat\b\s+", rest, maxsplit=1, flags=re.IGNORECASE)
            course_part = _clean_extracted_phrase(at_split[0])
            if course_part:
                facts_by_key["education_course"] = ExtractedMemoryFact(
                    memory_key="education_course",
                    memory_category="education",
                    extracted_memory=f"User is studying {course_part}.",
                    is_correction=is_corr,
                    merge_mode="replace",
                )
            if len(at_split) == 2:
                college_part = _clean_extracted_phrase(at_split[1])
                if college_part:
                    facts_by_key["college_name"] = ExtractedMemoryFact(
                        memory_key="college_name",
                        memory_category="education",
                        extracted_memory=f"User's college is {college_part}.",
                        is_correction=is_corr,
                        merge_mode="replace",
                    )

        course_explicit = re.search(
            r"\b(?:my\s+(?:course|degree|branch|major)\s+(?:is|changed\s+to))\s+(.+)",
            stripped,
            flags=re.IGNORECASE,
        )
        if course_explicit:
            course_val = _clean_extracted_phrase(course_explicit.group(1))
            if course_val:
                facts_by_key["education_course"] = ExtractedMemoryFact(
                    memory_key="education_course",
                    memory_category="education",
                    extracted_memory=f"User is studying {course_val}.",
                    is_correction=is_corr,
                    merge_mode="replace",
                )

        # 3. College / University extraction
        college_match = re.search(
            r"\b(?:my\s+(?:college|university|institute|school)(?:\s+name)?\s+(?:is|was\s+changed\s+to|changed\s+to)|i\s+study\s+at)\s+(.+)",
            stripped,
            flags=re.IGNORECASE,
        )
        if college_match:
            college_val = _clean_extracted_phrase(college_match.group(1))
            if college_val:
                facts_by_key["college_name"] = ExtractedMemoryFact(
                    memory_key="college_name",
                    memory_category="education",
                    extracted_memory=f"User's college is {college_val}.",
                    is_correction=is_corr,
                    merge_mode="replace",
                )

        # 4. Project extraction
        project_match = re.search(
            r"\b(?:my\s+(?:final\s+year\s+)?project(?:\s+name)?\s+(?:is|changed\s+to)|(?:i\s+am|i'm)\s+(?:currently\s+)?(?:developing|building|working\s+on|creating)\s+(?:a|an|the)?)\s*(.+)",
            stripped,
            flags=re.IGNORECASE,
        )
        if project_match:
            proj_val = _clean_extracted_phrase(project_match.group(1))
            # Avoid matching generic non-project verbs like "working on improving..."
            if proj_val and len(proj_val) >= 3:
                facts_by_key["current_project"] = ExtractedMemoryFact(
                    memory_key="current_project",
                    memory_category="project",
                    extracted_memory=f"User is developing {proj_val}.",
                    is_correction=is_corr,
                    merge_mode="replace",
                )

        # 5. Skills / Programming languages extraction
        skills_match = re.search(
            r"\b(?:i\s+(?:also\s+)?know|my\s+skills\s+(?:are|include)|(?:i\s+am|i'm)\s+(?:skilled|experienced|proficient)\s+in)\s+(.+)",
            stripped,
            flags=re.IGNORECASE,
        )
        if skills_match:
            skills_val = _clean_extracted_phrase(skills_match.group(1))
            if skills_val:
                facts_by_key["programming_skills"] = ExtractedMemoryFact(
                    memory_key="programming_skills",
                    memory_category="skills",
                    extracted_memory=f"User knows {skills_val}.",
                    is_correction=is_corr,
                    merge_mode="append" if is_append else "replace",
                )

        # 6. Backend / Tech stack preference
        backend_match = re.search(
            r"\b(?:i\s+am\s+using|i'm\s+using|i\s+use|my\s+backend(?:\s+framework)?\s+is)\s+(.+)",
            stripped,
            flags=re.IGNORECASE,
        )
        if backend_match:
            tech_val = _clean_extracted_phrase(backend_match.group(1))
            if tech_val:
                key = "backend_framework" if "backend" in stripped.lower() else "preferred_tech"
                cat = "project" if "backend" in stripped.lower() else "skills"
                facts_by_key[key] = ExtractedMemoryFact(
                    memory_key=key,
                    memory_category=cat,
                    extracted_memory=f"User uses {tech_val}.",
                    is_correction=is_corr,
                    merge_mode="replace",
                )

        # 7. Work / Role
        work_match = re.search(
            r"\b(?:i\s+work\s+(?:at|for|as)|my\s+(?:job|role)\s+is)\s+(.+)",
            stripped,
            flags=re.IGNORECASE,
        )
        if work_match:
            work_val = _clean_extracted_phrase(work_match.group(1))
            if work_val:
                facts_by_key["work_info"] = ExtractedMemoryFact(
                    memory_key="work_info",
                    memory_category="work",
                    extracted_memory=f"User works {work_val}.",
                    is_correction=is_corr,
                    merge_mode="replace",
                )

        # 8. Location
        loc_match = re.search(
            r"\b(?:i\s+live\s+in|i'm\s+from|i\s+am\s+from|i\s+moved\s+to)\s+(.+)",
            stripped,
            flags=re.IGNORECASE,
        )
        if loc_match:
            loc_val = _clean_extracted_phrase(loc_match.group(1))
            if loc_val:
                facts_by_key["user_location"] = ExtractedMemoryFact(
                    memory_key="user_location",
                    memory_category="location",
                    extracted_memory=f"User is located in {loc_val}.",
                    is_correction=is_corr,
                    merge_mode="replace",
                )

        # 9. Explicit Preferences
        pref_match = re.search(
            r"\b(?:i\s+prefer|my\s+favou?rite\s+\w+\s+is)\s+(.+)",
            stripped,
            flags=re.IGNORECASE,
        )
        if pref_match:
            pref_val = _clean_extracted_phrase(pref_match.group(1))
            if pref_val:
                facts_by_key["user_preference"] = ExtractedMemoryFact(
                    memory_key="user_preference",
                    memory_category="preference",
                    extracted_memory=f"User preference: {stripped}",
                    is_correction=is_corr,
                    merge_mode="replace",
                )

    return list(facts_by_key.values())


def _merge_memory_fact(
    existing: UserMemoryRecord | None,
    new_fact: ExtractedMemoryFact,
) -> str:
    """Merge an appended fact or return the replacement text."""
    if (
        existing is None
        or new_fact.is_correction
        or new_fact.merge_mode != "append"
    ):
        return new_fact.extracted_memory

    old_body = existing.extracted_memory.rstrip(".")
    new_body = re.sub(
        r"^User knows\s+",
        "",
        new_fact.extracted_memory.rstrip("."),
        flags=re.IGNORECASE,
    ).strip()
    if new_body.lower() in old_body.lower():
        return existing.extracted_memory
    return f"{old_body}, {new_body}."


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class GlobalMemoryManager:
    """Manages persistent global user memory and semantic cross-chat retrieval."""

    def __init__(
        self,
        store: ConversationStore,
        embedding_manager: EmbeddingManager | None = None,
        enable_embeddings: bool = True,
    ) -> None:
        self.store = store
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.enable_embeddings = enable_embeddings
        self._turn_index_cache: dict[str, tuple[int, FaissVectorStore]] = {}
        self._memory_cache: dict[str, list[UserMemoryRecord]] = {}

    def invalidate_cache(self, user_id: str = DEFAULT_USER_ID) -> None:
        """Invalidate cached memory/index entries for a user after writes."""
        self._turn_index_cache.pop(user_id, None)
        self._memory_cache.pop(user_id, None)

    def _safe_embed_texts(
        self,
        texts: Sequence[str],
        status_callback: Callable[[str], None] | None = None,
    ) -> list[list[float]]:
        if not self.enable_embeddings or not texts:
            return [[] for _ in texts]
        try:
            matrix = self.embedding_manager.embed_texts(
                texts,
                status_callback=status_callback,
            )
            return [[float(v) for v in row] for row in matrix]
        except EmbeddingError:
            return [[] for _ in texts]
        except Exception:
            return [[] for _ in texts]

    def _safe_embed_query(
        self,
        query: str,
        status_callback: Callable[[str], None] | None = None,
    ) -> list[float]:
        if not self.enable_embeddings or not (query or "").strip():
            return []
        try:
            vec = self.embedding_manager.embed_query(
                query,
                status_callback=status_callback,
            )
            return [float(v) for v in vec]
        except EmbeddingError:
            return []
        except Exception:
            return []

    def record_interaction(
        self,
        conversation_id: str,
        user_message: str,
        assistant_response: str,
        user_message_id: int | None = None,
        assistant_message_id: int | None = None,
        user_id: str = DEFAULT_USER_ID,
        status_callback: Callable[[str], None] | None = None,
    ) -> list[UserMemoryRecord]:
        """Extract global user facts and index the turn for cross-chat semantic search."""
        saved_memories: list[UserMemoryRecord] = []
        facts = extract_user_memories(user_message)

        if facts:
            merged_texts: list[str] = []
            for fact in facts:
                existing = self.store.get_user_memory_by_key(
                    fact.memory_key, user_id=user_id
                )
                merged_texts.append(_merge_memory_fact(existing, fact))

            fact_vectors = self._safe_embed_texts(
                merged_texts, status_callback=status_callback
            )
            for fact, merged_text, vec in zip(facts, merged_texts, fact_vectors):
                rec = self.store.upsert_user_memory(
                    memory_key=fact.memory_key,
                    memory_category=fact.memory_category,
                    extracted_memory=merged_text,
                    source_conversation_id=conversation_id,
                    source_message_id=user_message_id,
                    embedding_vector=vec,
                    user_id=user_id,
                )
                saved_memories.append(rec)

        combined_turn = f"User: {user_message.strip()}\nAssistant: {assistant_response.strip()}".strip()
        turn_vecs = self._safe_embed_texts(
            [combined_turn], status_callback=status_callback
        )
        turn_vec = turn_vecs[0] if turn_vecs else []
        self.store.add_conversation_turn_embedding(
            conversation_id=conversation_id,
            user_message=user_message,
            assistant_response=assistant_response,
            user_message_id=user_message_id,
            assistant_message_id=assistant_message_id,
            embedding_vector=turn_vec,
            user_id=user_id,
        )

        self.invalidate_cache(user_id=user_id)
        return saved_memories

    def _get_cached_memories(self, user_id: str) -> list[UserMemoryRecord]:
        if user_id not in self._memory_cache:
            self._memory_cache[user_id] = self.store.list_user_memories(user_id=user_id)
        return self._memory_cache[user_id]

    def _get_or_build_turn_faiss(
        self,
        user_id: str,
        turns: Sequence[ConversationTurnEmbeddingRecord],
    ) -> tuple[FaissVectorStore, list[ConversationTurnEmbeddingRecord]]:
        """Build or reuse a FAISS index over historical conversation turns."""
        valid_turns = [t for t in turns if t.embedding_vector]
        signature = len(valid_turns)
        cached = self._turn_index_cache.get(user_id)
        if cached is not None and cached[0] == signature:
            return cached[1], valid_turns

        vs = FaissVectorStore()
        if valid_turns:
            dim = len(valid_turns[0].embedding_vector)
            aligned = [t for t in valid_turns if len(t.embedding_vector) == dim]
            if aligned:
                chunks = [
                    TextChunk(
                        text=t.combined_text,
                        metadata={
                            "turn_id": t.id,
                            "conversation_id": t.conversation_id,
                            "user_message": t.user_message,
                            "assistant_response": t.assistant_response,
                            "created_at": t.created_at,
                        },
                    )
                    for t in aligned
                ]
                matrix = np.asarray(
                    [t.embedding_vector for t in aligned], dtype=np.float32
                )
                matrix = EmbeddingManager.normalize_vectors(matrix)
                vs.add_chunks(chunks, matrix)
                valid_turns = aligned

        self._turn_index_cache[user_id] = (len(valid_turns), vs)
        return vs, valid_turns

    def search_user_memories(
        self,
        query: str,
        query_embedding: Sequence[float],
        intent: str,
        user_id: str = DEFAULT_USER_ID,
        top_k: int = 6,
    ) -> list[UserMemoryRecord]:
        """Retrieve the most relevant global user memory records for a query."""
        memories = self._get_cached_memories(user_id)
        if not memories:
            return []

        low_query = (query or "").lower()
        query_terms = _tokenize_keywords(query)

        # Broad self-introduction / recap queries benefit from seeing all core profile facts.
        is_broad_recall = any(
            phrase in low_query
            for phrase in ("about me", "who am i", "what do you know", "remember", "everything")
        )
        if is_broad_recall:
            return memories[: max(top_k, 8)]

        scored: list[tuple[float, int, UserMemoryRecord]] = []
        for idx, mem in enumerate(memories):
            mem_terms = _tokenize_keywords(mem.extracted_memory)
            overlap = len(query_terms & mem_terms)
            sem_score = _cosine_similarity(query_embedding, mem.embedding_vector)

            cat_bonus = 0.0
            hints = INTENT_CATEGORY_HINTS.get(mem.memory_category, set())
            if query_terms & hints:
                cat_bonus += 2.0
            if mem.memory_key == "college_name" and any(
                w in low_query for w in ("college", "university", "institute", "school")
            ):
                cat_bonus += 2.5
            if mem.memory_key == "education_course" and any(
                w in low_query for w in ("course", "studying", "study", "degree", "branch")
            ):
                cat_bonus += 2.5
            if mem.memory_key == "user_name" and "name" in low_query:
                cat_bonus += 2.5
            if mem.memory_key == "current_project" and any(
                w in low_query for w in ("project", "developing", "building")
            ):
                cat_bonus += 2.5
            if mem.memory_key in {"programming_skills", "backend_framework", "preferred_tech"} and any(
                w in low_query
                for w in ("language", "languages", "programming", "skill", "skills", "framework", "backend", "stack", "know")
            ):
                cat_bonus += 2.5

            total_score = (sem_score * 2.5) + (overlap * 1.5) + cat_bonus

            if intent == "memory_recall":
                if total_score > 0.25:
                    scored.append((total_score, idx, mem))
            else:
                if total_score >= 0.8 or sem_score >= 0.35:
                    scored.append((total_score, idx, mem))

        if not scored and intent == "memory_recall":
            # For explicit personal recall questions with no keyword match, return recent profile facts.
            return memories[:top_k]

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:top_k]]

    def search_historical_conversations(
        self,
        query: str,
        query_embedding: Sequence[float],
        active_conversation_id: str,
        intent: str,
        user_id: str = DEFAULT_USER_ID,
        top_k: int = 4,
        min_score: float = 0.22,
    ) -> list[RetrievedHistoricalTurn]:
        """Semantically search across ALL other conversations using FAISS + lexical boost."""
        all_turns = self.store.list_conversation_turn_embeddings(
            user_id=user_id,
            exclude_conversation_id=active_conversation_id,
        )
        if not all_turns:
            return []

        query_terms = _tokenize_keywords(query)
        sem_scores_by_turn_id: dict[int, float] = {}

        if query_embedding:
            vs, indexed_turns = self._get_or_build_turn_faiss(user_id, all_turns)
            if not vs.is_empty:
                q_arr = EmbeddingManager.normalize_vectors(
                    np.asarray(query_embedding, dtype=np.float32)
                )
                faiss_hits = vs.search(q_arr[0], top_k=min(max(top_k * 3, 10), len(indexed_turns)))
                for hit in faiss_hits:
                    tid = int(hit.metadata.get("turn_id", -1))
                    sem_scores_by_turn_id[tid] = max(0.0, float(hit.score))

        # Backfill vector similarity if embedding wasn't stored when turn was created
        ranked: list[tuple[float, int, RetrievedHistoricalTurn]] = []
        for idx, turn in enumerate(all_turns):
            turn_terms = _tokenize_keywords(turn.combined_text)
            overlap = len(query_terms & turn_terms)
            lex_score = (
                overlap / max(1, len(query_terms))
                if query_terms
                else 0.0
            )
            sem_score = sem_scores_by_turn_id.get(turn.id, 0.0)
            if sem_score == 0.0 and query_embedding and turn.embedding_vector:
                sem_score = max(0.0, _cosine_similarity(query_embedding, turn.embedding_vector))

            # Hybrid relevance score: semantic FAISS similarity + lexical term precision
            combined_score = max(sem_score, lex_score * 0.85) + (0.15 * lex_score if sem_score > 0 else 0.0)
            # Slight recency tie-breaker so corrected statements rank ahead of older ones
            recency_tiebreak = (len(all_turns) - idx) * 1e-4

            threshold = min_score if intent == "memory_recall" else max(min_score, 0.28)
            if combined_score >= threshold:
                ranked.append(
                    (
                        combined_score + recency_tiebreak,
                        idx,
                        RetrievedHistoricalTurn(
                            conversation_id=turn.conversation_id,
                            user_message=turn.user_message,
                            assistant_response=turn.assistant_response,
                            score=round(combined_score, 4),
                            created_at=turn.created_at,
                        ),
                    )
                )

        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in ranked[:top_k]]

    def retrieve_global_context(
        self,
        query: str,
        active_conversation_id: str,
        user_id: str = DEFAULT_USER_ID,
        memory_top_k: int = 6,
        history_top_k: int = 4,
        min_history_score: float = 0.22,
        status_callback: Callable[[str], None] | None = None,
    ) -> GlobalMemoryContext:
        """Execute intent detection, global user memory search, and cross-chat search."""
        intent = identify_user_intent(query)

        memories_exist = bool(self._get_cached_memories(user_id))
        turns_exist = bool(
            self.store.list_conversation_turn_embeddings(
                user_id=user_id,
                exclude_conversation_id=active_conversation_id,
            )
        )
        if not memories_exist and not turns_exist:
            return GlobalMemoryContext(intent=intent)

        # Only compute query embedding when there are persisted records to search against.
        q_vec = self._safe_embed_query(query, status_callback=status_callback)

        matched_memories = self.search_user_memories(
            query=query,
            query_embedding=q_vec,
            intent=intent,
            user_id=user_id,
            top_k=memory_top_k,
        )
        matched_turns = self.search_historical_conversations(
            query=query,
            query_embedding=q_vec,
            active_conversation_id=active_conversation_id,
            intent=intent,
            user_id=user_id,
            top_k=history_top_k,
            min_score=min_history_score,
        )

        formatted_mem = format_global_user_memory(matched_memories)
        formatted_hist = format_historical_turns_block(matched_turns)

        return GlobalMemoryContext(
            intent=intent,
            user_memories=matched_memories,
            historical_turns=matched_turns,
            formatted_global_memory=formatted_mem,
            formatted_historical_turns=formatted_hist,
        )


def format_global_user_memory(memories: Sequence[UserMemoryRecord]) -> str:
    """Format global user facts into a structured prompt section."""
    if not memories:
        return ""
    lines = [
        f"- [{mem.memory_category}] {mem.extracted_memory}"
        for mem in memories
    ]
    return (
        "### Global User Memory (Persisted Across All Conversations - Most Up-to-Date Facts)\n"
        + "\n".join(lines)
    )


def format_historical_turns_block(
    turns: Sequence[RetrievedHistoricalTurn],
) -> str:
    """Format cross-conversation retrieved messages into a bounded prompt section."""
    if not turns:
        return ""
    blocks = []
    for idx, turn in enumerate(turns, start=1):
        u_txt = " ".join(turn.user_message.split())
        a_txt = " ".join(turn.assistant_response.split())
        if len(u_txt) > 260:
            u_txt = u_txt[:257].rstrip() + "..."
        if len(a_txt) > 260:
            a_txt = a_txt[:257].rstrip() + "..."
        blocks.append(
            f"[Past Chat {idx} | conv={turn.conversation_id[:8]} | relevance={turn.score:.2f}]\n"
            f"User: {u_txt}\nAssistant: {a_txt}"
        )
    return (
        "### Relevant Historical Conversations (From Other Chat Sessions)\n"
        + "\n\n".join(blocks)
    )


def _is_recall_query_local(query: str) -> bool:
    return _is_recall_query(query)


def build_extractive_memory_summary(
    messages: Sequence[Mapping[str, Any]],
    existing_summary: str = "",
    max_chars: int = 1200,
) -> str:
    """Create a compact deterministic summary preserving key user facts and decisions."""
    existing_lines = [
        line.strip()
        for line in (existing_summary or "").splitlines()
        if line.strip()
    ]
    seen = {line.lower() for line in existing_lines}
    lines = list(existing_lines)

    for msg in messages:
        role = str(msg.get("role", "")).lower()
        content = " ".join(str(msg.get("content", "")).strip().split())
        if not content:
            continue

        snippet = content if len(content) <= 220 else content[:217].rstrip() + "..."
        prefix = "User" if role == "user" else "Assistant"
        candidate = f"- {prefix}: {snippet}"
        if candidate.lower() in seen:
            continue

        if role == "user" or len(lines) < 10:
            lines.append(candidate)
            seen.add(candidate.lower())

    joined = "\n".join(lines)
    if len(joined) <= max_chars:
        return joined

    kept_head: list[str] = []
    kept_tail: list[str] = []
    head_budget = max_chars // 2
    tail_budget = max_chars - head_budget - 20

    used = 0
    for line in lines:
        if used + len(line) + 1 > head_budget:
            break
        kept_head.append(line)
        used += len(line) + 1

    remaining_lines = lines[len(kept_head) :]
    tail_used = 0
    for line in reversed(remaining_lines):
        if tail_used + len(line) + 1 > tail_budget:
            break
        kept_tail.insert(0, line)
        tail_used += len(line) + 1

    if kept_head and kept_tail:
        return "\n".join(kept_head + ["- ..."] + kept_tail)
    return "\n".join(kept_head or kept_tail)[:max_chars]


def summarize_trimmed_turns(
    trimmed_messages: Sequence[Mapping[str, Any]],
    existing_summary: str = "",
    groq_client: Any | None = None,
    model: str | None = None,
    max_chars: int = 1200,
) -> str:
    """Update conversation memory summary using Groq when available, else extractively."""
    if not trimmed_messages:
        return existing_summary.strip()

    if groq_client is not None and model:
        transcript = "\n".join(
            f"{str(m.get('role', '')).upper()}: {str(m.get('content', '')).strip()}"
            for m in trimmed_messages
        )
        prompt = (
            "Update the factual conversation memory summary below by incorporating the "
            "trimmed messages. Preserve project names, technologies, frameworks, user "
            "requirements, decisions, names, and open tasks concisely in bullet points "
            "(max 180 words).\n\n"
            f"Existing summary:\n{existing_summary or '(none)'}\n\n"
            f"Newly trimmed messages:\n{transcript}"
        )
        try:
            summary_text = groq_client.chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": "You produce concise, accurate conversation memory summaries.",
                    },
                    {"role": "user", "content": prompt},
                ],
                model=model,
                temperature=0.1,
                max_tokens=300,
                stream=False,
            )
            cleaned = str(summary_text or "").strip()
            if cleaned:
                return cleaned[:max_chars]
        except Exception:
            pass

    return build_extractive_memory_summary(
        messages=trimmed_messages,
        existing_summary=existing_summary,
        max_chars=max_chars,
    )


def retrieve_relevant_earlier_messages(
    query: str,
    trimmed_messages: Sequence[Mapping[str, Any]],
    top_k: int = 4,
) -> list[dict[str, str]]:
    """Retrieve the most relevant older messages trimmed out of the recent window."""
    if not trimmed_messages or top_k <= 0:
        return []

    query_terms = _tokenize_keywords(query)
    recall_mode = _is_recall_query(query)
    total = len(trimmed_messages)
    scored: list[tuple[float, int, dict[str, str]]] = []

    for idx, msg in enumerate(trimmed_messages):
        role = str(msg.get("role", "")).lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue

        msg_terms = _tokenize_keywords(content)
        overlap = len(query_terms & msg_terms)
        low = content.lower()

        score = float(overlap) * 3.0
        if role == "user":
            score += 0.6
        if any(cue in low for cue in DECLARATIVE_CUE_PHRASES):
            score += 1.2
        if recall_mode and role == "user":
            early_bonus = 1.0 if idx < 4 else 0.0
            recency_bonus = (idx + 1) / max(1, total)
            score += early_bonus + recency_bonus

        if overlap > 0 or recall_mode:
            scored.append((score, idx, {"role": role, "content": content}))

    if not scored:
        return []

    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen = sorted(scored[:top_k], key=lambda item: item[1])
    return [item[2] for item in chosen]


def format_conversation_memory_block(
    summary: str = "",
    recalled_messages: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Format persisted summary and recalled earlier turns into a bounded memory section."""
    sections: list[str] = []
    clean_summary = (summary or "").strip()
    if clean_summary:
        sections.append(f"Conversation summary:\n{clean_summary}")

    if recalled_messages:
        excerpt_lines = []
        for msg in recalled_messages:
            role_label = "User" if str(msg.get("role", "")).lower() == "user" else "Assistant"
            text = " ".join(str(msg.get("content", "")).strip().split())
            if len(text) > 280:
                text = text[:277].rstrip() + "..."
            excerpt_lines.append(f"- {role_label}: {text}")
        sections.append("Relevant earlier turns from this chat:\n" + "\n".join(excerpt_lines))

    if not sections:
        return ""
    return (
        "### Earlier Conversation Memory (Same Chat Session)\n"
        "Use this persisted memory from earlier in the current conversation so you remember "
        "prior project details, requirements, and context seamlessly.\n\n"
        + "\n\n".join(sections)
    )
