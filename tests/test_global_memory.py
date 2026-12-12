"""Automated tests for global cross-conversation memory (Tests 1 through 7)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

import config
from conversation_memory import GlobalMemoryManager, extract_user_memories
from conversation_store import ConversationStore
from embedding_manager import EmbeddingManager
from rag_engine import RAGEngine


def _semantic_stub_embed(texts: list[str]) -> np.ndarray:
    """Offline deterministic semantic embedding stub covering personal & topic cues."""
    vectors = []
    for text in texts:
        low = text.lower()
        vec = np.array(
            [
                float("kavinraj" in low or "name" in low or "identity" in low) + 0.05,
                float(
                    "college" in low
                    or "kathir" in low
                    or "aiml" in low
                    or "studying" in low
                    or "course" in low
                )
                + 0.05,
                float(
                    "project" in low
                    or "resume" in low
                    or "analyzer" in low
                    or "developing" in low
                )
                + 0.05,
                float(
                    "python" in low
                    or "java" in low
                    or "machine learning" in low
                    or "programming" in low
                    or "language" in low
                    or "skill" in low
                )
                + 0.05,
                float(
                    "sourdough" in low
                    or "bread" in low
                    or "yeast" in low
                    or "oven" in low
                    or "baking" in low
                )
                + 0.05,
                float(
                    "kubernetes" in low
                    or "helm" in low
                    or "pods" in low
                    or "docker" in low
                )
                + 0.05,
            ],
            dtype=np.float32,
        )
        vectors.append(vec)
    return np.vstack(vectors)


def _setup_managers(tmp_path):
    store = ConversationStore(db_path=tmp_path / "global_mem.db")
    embedder = EmbeddingManager(embed_fn=_semantic_stub_embed)
    mem_mgr = GlobalMemoryManager(store=store, embedding_manager=embedder)
    rag_engine = RAGEngine(embedding_manager=embedder)
    return store, mem_mgr, rag_engine


def _seed_chat1_profile(store: ConversationStore, mem_mgr: GlobalMemoryManager) -> str:
    chat1 = store.create_conversation(title="Intro Chat")
    turns = [
        ("My name is Kavinraj.", "Nice to meet you, Kavinraj!"),
        ("I am studying BE CSE AIML.", "BE CSE AIML is a great specialization."),
        (
            "My college is Kathir College of Engineering.",
            "Kathir College of Engineering sounds great.",
        ),
        (
            "I am developing an AI Resume Analyzer project.",
            "That's a strong practical AI project.",
        ),
        (
            "I know Python, Java and Machine Learning.",
            "Great technical stack!",
        ),
    ]
    for u_txt, a_txt in turns:
        u_rec = store.add_message(chat1.id, "user", u_txt)
        a_rec = store.add_message(chat1.id, "assistant", a_txt)
        mem_mgr.record_interaction(
            conversation_id=chat1.id,
            user_message=u_txt,
            assistant_response=a_txt,
            user_message_id=u_rec.id,
            assistant_message_id=a_rec.id,
        )
    return chat1.id


def test_1_name_remembered_across_chats_even_with_documents_loaded(tmp_path):
    store, mem_mgr, rag_engine = _setup_managers(tmp_path)
    _seed_chat1_profile(store, mem_mgr)

    # Also upload an unrelated document to verify we do NOT answer "documents lack your name".
    rag_engine.ingest_files(
        files=[("notes.txt", b"Photosynthesis occurs in plant chloroplasts.")],
        chunk_size=200,
        chunk_overlap=20,
    )

    chat2 = store.create_conversation(title="Chat 2")
    prepared = rag_engine.prepare_budgeted_request(
        user_query="What is my name?",
        chat_history=[],
        system_prompt=config.DEFAULT_SYSTEM_PROMPT,
        model="llama-3.3-70b-versatile",
        model_context_limit=8192,
        reserved_output_tokens=1024,
        safety_margin=256,
        min_score=0.60,
        use_tiktoken=False,
        global_memory_manager=mem_mgr,
        active_conversation_id=chat2.id,
    )
    assert prepared.can_send is True
    assert prepared.global_memories_used >= 1
    full_prompt = "\n".join(m["content"] for m in prepared.final_messages)
    assert "Kavinraj" in full_prompt
    assert "Use the Global User Memory" in full_prompt


def test_2_course_and_college_remembered_in_chat2(tmp_path):
    store, mem_mgr, rag_engine = _setup_managers(tmp_path)
    _seed_chat1_profile(store, mem_mgr)
    chat2 = store.create_conversation(title="Chat 2")

    prep_course = rag_engine.prepare_budgeted_request(
        user_query="Which course am I studying?",
        chat_history=[],
        system_prompt=config.DEFAULT_SYSTEM_PROMPT,
        model="llama-3.3-70b-versatile",
        model_context_limit=8192,
        reserved_output_tokens=1024,
        safety_margin=256,
        use_tiktoken=False,
        global_memory_manager=mem_mgr,
        active_conversation_id=chat2.id,
    )
    assert "BE CSE AIML" in "\n".join(m["content"] for m in prep_course.final_messages)

    prep_college = rag_engine.prepare_budgeted_request(
        user_query="What is my college name?",
        chat_history=[],
        system_prompt=config.DEFAULT_SYSTEM_PROMPT,
        model="llama-3.3-70b-versatile",
        model_context_limit=8192,
        reserved_output_tokens=1024,
        safety_margin=256,
        use_tiktoken=False,
        global_memory_manager=mem_mgr,
        active_conversation_id=chat2.id,
    )
    assert "Kathir College of Engineering" in "\n".join(
        m["content"] for m in prep_college.final_messages
    )


def test_3_project_remembered_in_chat3(tmp_path):
    store, mem_mgr, rag_engine = _setup_managers(tmp_path)
    _seed_chat1_profile(store, mem_mgr)
    store.create_conversation(title="Chat 2")
    chat3 = store.create_conversation(title="Chat 3")

    prepared = rag_engine.prepare_budgeted_request(
        user_query="Which project am I developing?",
        chat_history=[],
        system_prompt=config.DEFAULT_SYSTEM_PROMPT,
        model="llama-3.3-70b-versatile",
        model_context_limit=8192,
        reserved_output_tokens=1024,
        safety_margin=256,
        use_tiktoken=False,
        global_memory_manager=mem_mgr,
        active_conversation_id=chat3.id,
    )
    assert "AI Resume Analyzer" in "\n".join(
        m["content"] for m in prepared.final_messages
    )


def test_4_programming_skills_remembered_in_new_conversation(tmp_path):
    store, mem_mgr, rag_engine = _setup_managers(tmp_path)
    _seed_chat1_profile(store, mem_mgr)
    new_chat = store.create_conversation(title="Skills Inquiry")

    prepared = rag_engine.prepare_budgeted_request(
        user_query="What programming languages do I know?",
        chat_history=[],
        system_prompt=config.DEFAULT_SYSTEM_PROMPT,
        model="llama-3.3-70b-versatile",
        model_context_limit=8192,
        reserved_output_tokens=1024,
        safety_margin=256,
        use_tiktoken=False,
        global_memory_manager=mem_mgr,
        active_conversation_id=new_chat.id,
    )
    payload = "\n".join(m["content"] for m in prepared.final_messages)
    assert "Python" in payload
    assert "Java" in payload
    assert "Machine Learning" in payload


def test_5_close_and_restart_streamlit_open_chat2_recalls_chat1(monkeypatch, tmp_path):
    db_file = tmp_path / "restart_global.db"
    monkeypatch.setattr(config, "CHAT_DB_PATH", db_file)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mocked_test_key_456")

    captured_prompts: list[list[dict[str, str]]] = []

    class FakeGroqClient:
        def __init__(self, api_key: str, **kwargs) -> None:
            self.api_key = api_key

        def chat_completion(
            self, messages, model, temperature=0.3, max_tokens=1024, stream=False
        ):
            captured_prompts.append(list(messages))
            joined = "\n".join(m["content"] for m in messages)
            if "Kavinraj" in joined and "What is my name?" in joined:
                reply = "Your name is Kavinraj."
            else:
                reply = "Nice to meet you!"
            return iter([reply]) if stream else reply

    import groq_client

    monkeypatch.setattr(groq_client, "GroqChatClient", FakeGroqClient)
    monkeypatch.setattr(
        EmbeddingManager,
        "_ensure_loaded",
        lambda self, status_callback=None: setattr(
            self, "_embed_fn", _semantic_stub_embed
        ),
    )
    app_path = Path(__file__).resolve().parent.parent / "app.py"

    # First Streamlit session: Chat 1 records user name, then opens Chat 2
    at1 = AppTest.from_file(app_path)
    at1.run(timeout=30)
    at1.chat_input[0].set_value("My name is Kavinraj.").run(timeout=30)

    new_chat_btn = next(
        b for b in at1.sidebar.button if b.key == "sidebar_new_chat"
    )
    new_chat_btn.click().run(timeout=30)
    chat2_id = at1.query_params["chat_id"]

    # Simulate closing and restarting Streamlit (brand new AppTest instance, same SQLite DB)
    at2 = AppTest.from_file(app_path)
    at2.query_params["chat_id"] = chat2_id
    at2.run(timeout=30)

    at2.chat_input[0].set_value("What is my name?").run(timeout=30)
    assert len(at2.exception) == 0

    last_prompt = "\n".join(m["content"] for m in captured_prompts[-1])
    assert "Kavinraj" in last_prompt
    store = ConversationStore(db_path=db_file)
    chat2_msgs = store.get_messages(chat2_id)
    assert chat2_msgs[-1].content == "Your name is Kavinraj."


def test_6_multiple_unrelated_chats_do_not_mix_and_users_isolated(tmp_path):
    store, mem_mgr, rag_engine = _setup_managers(tmp_path)
    _seed_chat1_profile(store, mem_mgr)

    chat_baking = store.create_conversation(title="Sourdough Baking")
    u_b = store.add_message(
        chat_baking.id, "user", "How do I bake sourdough bread in an oven?"
    )
    a_b = store.add_message(
        chat_baking.id,
        "assistant",
        "Bake sourdough bread with active yeast starter at 450F.",
    )
    mem_mgr.record_interaction(
        chat_baking.id, u_b.content, a_b.content, u_b.id, a_b.id
    )

    chat_k8s = store.create_conversation(title="Kubernetes")
    u_k = store.add_message(
        chat_k8s.id, "user", "How do Kubernetes pods scale with Helm?"
    )
    a_k = store.add_message(
        chat_k8s.id,
        "assistant",
        "Use HorizontalPodAutoscaler templates inside your Helm chart.",
    )
    mem_mgr.record_interaction(chat_k8s.id, u_k.content, a_k.content, u_k.id, a_k.id)

    # Also test user isolation: another user's memory must never leak into default user.
    other_conv = store.create_conversation(title="Other User", user_id="bob")
    u_other = store.add_message(other_conv.id, "user", "My name is Bob.")
    a_other = store.add_message(other_conv.id, "assistant", "Hi Bob.")
    mem_mgr.record_interaction(
        other_conv.id, u_other.content, a_other.content, u_other.id, a_other.id, user_id="bob"
    )

    chat_new = store.create_conversation(title="K8s Followup")
    prepared = rag_engine.prepare_budgeted_request(
        user_query="How do Kubernetes pods work with Helm charts?",
        chat_history=[],
        system_prompt=config.DEFAULT_SYSTEM_PROMPT,
        model="llama-3.3-70b-versatile",
        model_context_limit=8192,
        reserved_output_tokens=1024,
        safety_margin=256,
        use_tiktoken=False,
        global_memory_manager=mem_mgr,
        active_conversation_id=chat_new.id,
    )
    payload = "\n".join(m["content"] for m in prepared.final_messages)
    assert "HorizontalPodAutoscaler" in payload
    assert "sourdough" not in payload.lower()
    assert "Bob" not in payload


def test_7_corrected_user_information_overwrites_outdated_fact(tmp_path):
    store, mem_mgr, rag_engine = _setup_managers(tmp_path)

    chat1 = store.create_conversation(title="Initial Info")
    u1 = store.add_message(chat1.id, "user", "My college is Old Tech Institute.")
    a1 = store.add_message(chat1.id, "assistant", "Got it!")
    mem_mgr.record_interaction(chat1.id, u1.content, a1.content, u1.id, a1.id)

    # User corrects college in a different chat
    chat2 = store.create_conversation(title="Correction Chat")
    u2 = store.add_message(
        chat2.id,
        "user",
        "Actually, my college changed to Kathir College of Engineering.",
    )
    a2 = store.add_message(chat2.id, "assistant", "Updated!")
    mem_mgr.record_interaction(chat2.id, u2.content, a2.content, u2.id, a2.id)

    # Verify deduplicated update in DB (single college_name record, new value)
    memories = store.list_user_memories()
    college_memories = [m for m in memories if m.memory_key == "college_name"]
    assert len(college_memories) == 1
    assert "Kathir College of Engineering" in college_memories[0].extracted_memory
    assert "Old Tech Institute" not in college_memories[0].extracted_memory

    # Verify Chat 3 receives the updated college in Global User Memory
    chat3 = store.create_conversation(title="Chat 3")
    prepared = rag_engine.prepare_budgeted_request(
        user_query="What is my college name?",
        chat_history=[],
        system_prompt=config.DEFAULT_SYSTEM_PROMPT,
        model="llama-3.3-70b-versatile",
        model_context_limit=8192,
        reserved_output_tokens=1024,
        safety_margin=256,
        use_tiktoken=False,
        global_memory_manager=mem_mgr,
        active_conversation_id=chat3.id,
    )
    assert prepared.global_memory_context is not None
    assert any(
        "Kathir College of Engineering" in m.extracted_memory
        for m in prepared.global_memory_context.user_memories
    )
    assert all(
        "Old Tech Institute" not in m.extracted_memory
        for m in prepared.global_memory_context.user_memories
    )


def test_combined_course_and_college_sentence_extraction():
    facts = extract_user_memories(
        "I am studying BE CSE AIML at Kathir College of Engineering."
    )
    by_key = {f.memory_key: f.extracted_memory for f in facts}
    assert "BE CSE AIML" in by_key["education_course"]
    assert "Kathir College of Engineering" in by_key["college_name"]
