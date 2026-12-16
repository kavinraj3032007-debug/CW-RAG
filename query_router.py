"""Intelligent 10-category query classifier, follow-up resolver, and capability router."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal, Sequence

from image_generator import classify_image_intent
from web_search import should_use_web_search

QuestionCategory = Literal[
    "General Knowledge Questions",
    "Technical Questions",
    "Programming and Coding Questions",
    "Current Affairs and Latest Information",
    "Personal Opinion and Advice Questions",
    "Uploaded Document Questions",
    "Mathematical Questions",
    "Image Search Requests",
    "AI Image Generation Requests",
    "Mixed Questions",
]

FOLLOWUP_PREFIXES = (
    "what about ",
    "how about ",
    "and what ",
    "and how ",
    "why is that",
    "why does it",
    "why is it",
    "explain more",
    "tell me more",
    "elaborate",
    "can you elaborate",
    "give me an example",
    "give an example",
    "for example",
    "show an example",
    "what are its ",
    "what are the advantages",
    "what are the disadvantages",
    "what are its advantages",
    "what are its disadvantages",
    "pros and cons",
    "how does it work",
    "how do they work",
    "summarize it",
    "summarize that",
    "compare them",
    "continue",
)

FOLLOWUP_PRONOUNS = {
    "it",
    "its",
    "they",
    "them",
    "their",
    "this",
    "that",
    "these",
    "those",
    "above",
    "previous",
}

DOCUMENT_EXPLICIT_TERMS = (
    "uploaded document",
    "uploaded documents",
    "uploaded file",
    "uploaded files",
    "uploaded pdf",
    "the document",
    "this document",
    "my document",
    "the pdf",
    "this pdf",
    "my pdf",
    "the file",
    "this file",
    "my file",
    "the docx",
    "this docx",
    "my notes",
    "the notes",
    "my resume",
    "the resume",
    "the report",
    "this report",
    "the paper",
    "this paper",
    "according to the document",
    "according to the pdf",
    "from the document",
    "from the pdf",
    "in the document",
    "in the pdf",
    "based on the document",
    "based on the pdf",
    "summarize the document",
    "summarize the pdf",
    "summarize this file",
)

DOCUMENT_SECTION_TERMS = (
    "page ",
    "section ",
    "chapter ",
    "clause ",
    "paragraph ",
    "excerpt",
    "attachment",
)

CODING_KEYWORDS = (
    "python",
    "javascript",
    "typescript",
    "java",
    "c++",
    "c#",
    "golang",
    "rust",
    "sql",
    "html",
    "css",
    "react",
    "fastapi",
    "django",
    "flask",
    "streamlit",
    "pandas",
    "numpy",
    "pytorch",
    "tensorflow",
    "write a program",
    "write code",
    "write a function",
    "write a script",
    "code for",
    "snippet",
    "algorithm",
    "data structure",
    "binary search",
    "sorting",
    "recursion",
    "regex",
    "regular expression",
    "debug",
    "traceback",
    "syntax error",
    "runtime error",
    "exception",
    "compile",
    "api endpoint",
    "json parse",
    "git ",
    "docker",
    "kubernetes",
    "bash",
    "shell script",
)

MATH_KEYWORDS = (
    "calculate",
    "compute",
    "solve",
    "equation",
    "integral",
    "integrate",
    "differentiate",
    "derivative",
    "matrix",
    "determinant",
    "eigenvalue",
    "probability",
    "permutation",
    "combination",
    "standard deviation",
    "variance",
    "mean and median",
    "logarithm",
    "trigonometry",
    "sin(",
    "cos(",
    "tan(",
    "quadratic",
    "polynomial",
    "factorial",
    "prime number",
    "lcm",
    "gcd",
    "percentage",
    "compound interest",
    "simple interest",
    "proof that",
    "theorem",
)

OPINION_ADVICE_CUES = (
    "should i",
    "would you recommend",
    "recommend me",
    "suggest me",
    "your opinion",
    "what do you think",
    "advise",
    "advice",
    "which is better for me",
    "how should i",
    "best way for me",
    "career path",
    "study plan",
    "roadmap for",
    "my project",
    "my skills",
    "my name",
    "who am i",
    "remember me",
    "did i mention",
)

TECHNICAL_CUES = (
    "machine learning",
    "deep learning",
    "neural network",
    "transformer",
    "rag",
    "retrieval augmented",
    "vector database",
    "chromadb",
    "embeddings",
    "cloud computing",
    "distributed system",
    "operating system",
    "database",
    "dbms",
    "normalization",
    "acid properties",
    "networking",
    "tcp/ip",
    "http",
    "https",
    "dns",
    "encryption",
    "cryptography",
    "blockchain",
    "docker",
    "microservices",
    "rest api",
    "graphql",
    "compiler",
    "cpu",
    "gpu",
    "quantum computing",
    "how does ",
    "how do ",
    "architecture of",
    "mechanism of",
    "difference between",
    "compare ",
    "vs ",
    "versus ",
)

CONCEPTUAL_NON_IMAGE_PREFIXES = (
    "what is ",
    "what are ",
    "who is ",
    "who invented ",
    "explain ",
    "define ",
    "how does ",
    "how do ",
    "why is ",
    "why does ",
    "difference between ",
    "write a ",
    "write code",
    "solve ",
    "calculate ",
)

CATEGORY_FORMATTING_INSTRUCTIONS: dict[str, str] = {
    "General Knowledge Questions": (
        "Response Style (General Knowledge): Answer directly in the first sentence using clear, "
        "simple language. Keep the explanation concise, accurate, and easy to understand, adding "
        "one brief relatable example only if it improves clarity. Do not mention uploaded documents "
        "or web search unless relevant."
    ),
    "Technical Questions": (
        "Response Style (Technical Explanation): Start with a crisp, accurate definition, then "
        "organize key concepts with clear headings or bullet points, include a concrete technical "
        "example, and use a compact comparison table if comparing two technologies or concepts."
    ),
    "Programming and Coding Questions": (
        "Response Style (Programming & Coding): Provide complete, runnable, clean, well-commented "
        "code first (or right after a one-sentence summary), followed by a concise explanation of "
        "how the code works, time/space complexity where relevant, and important edge cases."
    ),
    "Current Affairs and Latest Information": (
        "Response Style (Current Affairs / Live Information): Lead directly with the verified, "
        "up-to-date answer grounded in the Live Internet Search Results. Mention relevant dates "
        "and cite source names with clickable markdown links [Title](URL). Never present stale "
        "training facts as current."
    ),
    "Personal Opinion and Advice Questions": (
        "Response Style (Advice & Perspective): Give practical, balanced, well-reasoned guidance "
        "tailored to the user's context and stored personal memory (if applicable). Highlight key "
        "trade-offs and actionable next steps clearly."
    ),
    "Uploaded Document Questions": (
        "Response Style (Document-Grounded RAG): Answer strictly from the retrieved document "
        "excerpts, citing the source filename and page number where available. If the uploaded "
        "document does not contain the answer, state that honestly without inventing facts."
    ),
    "Mathematical Questions": (
        "Response Style (Mathematics): Show a clear, step-by-step derivation or calculation with "
        "well-formatted equations, verify intermediate arithmetic carefully, and highlight the "
        "final answer clearly at the end."
    ),
    "Mixed Questions": (
        "Response Style (Multi-Source Synthesis): Combine only the retrieved capabilities needed "
        "for each part of the user's request (such as document excerpts, live web sources, or "
        "code). Keep each source clearly attributed and avoid mixing unrelated context."
    ),
}


@dataclass(frozen=True)
class QueryRouteDecision:
    """Routing decision and capability flags for a user message."""

    category: QuestionCategory
    effective_query: str
    is_followup: bool = False
    followup_context_topic: str = ""
    use_web_search: bool = False
    use_rag: bool = False
    use_image_search: bool = False
    use_image_generation: bool = False
    image_route: str = "none"  # "none" | "online_search" | "ai_generate" | "ambiguous"
    image_subject: str = ""
    image_style: str = "auto"
    image_clarification: str = ""
    formatting_instruction: str = ""
    active_capabilities: list[str] = field(default_factory=list)


def _extract_recent_topic(chat_history: Sequence[dict[str, str]]) -> tuple[str, str]:
    """Return (last_user_message, last_assistant_snippet) from recent conversation history."""
    last_user = ""
    last_assistant = ""
    for msg in reversed(chat_history):
        role = str(msg.get("role", "")).lower()
        content = " ".join(str(msg.get("content", "")).strip().split())
        if not content:
            continue
        if role == "assistant" and not last_assistant:
            last_assistant = content[:240]
        elif role == "user" and not last_user:
            last_user = content[:240]
        if last_user and last_assistant:
            break
    return last_user, last_assistant


def _detect_followup(
    query: str,
    chat_history: Sequence[dict[str, str]],
) -> tuple[bool, str, str]:
    """Detect whether the query depends on prior turns and build a resolved query."""
    if not chat_history:
        return False, query, ""

    clean = " ".join((query or "").strip().split())
    low = clean.lower()
    words = re.findall(r"[a-zA-Z0-9_]+", low)

    has_prefix = any(low.startswith(prefix) for prefix in FOLLOWUP_PREFIXES)
    has_pronoun = bool(set(words) & FOLLOWUP_PRONOUNS)
    is_short_ambiguous = len(words) <= 6 and (has_pronoun or low.endswith("?"))

    if not (has_prefix or (has_pronoun and len(words) <= 14) or is_short_ambiguous):
        return False, clean, ""

    last_user, _ = _extract_recent_topic(chat_history)
    if not last_user:
        return False, clean, ""

    # Avoid wrapping if the user already repeated the main subject noun.
    last_terms = {
        w
        for w in re.findall(r"[a-zA-Z0-9_]+", last_user.lower())
        if len(w) > 3 and w not in FOLLOWUP_PRONOUNS
    }
    curr_terms = {
        w
        for w in words
        if len(w) > 3 and w not in FOLLOWUP_PRONOUNS
    }
    if last_terms and (last_terms & curr_terms):
        return True, clean, last_user

    resolved = f"{clean} (Context from previous question: {last_user})"
    return True, resolved, last_user


def _looks_like_math_expression(query: str) -> bool:
    low = (query or "").lower()
    if any(kw in low for kw in MATH_KEYWORDS):
        return True
    # Detect explicit arithmetic expressions like "24 * 17" or "(15 + 5) / 4"
    return bool(re.search(r"\b\d+(?:\.\d+)?\s*[\+\-\*\/\^%]\s*\d+(?:\.\d+)?", low))


def _references_uploaded_document(
    query: str,
    has_documents: bool,
    followup_topic: str = "",
) -> bool:
    low = (query or "").lower()
    if any(phrase in low for phrase in DOCUMENT_EXPLICIT_TERMS):
        return True
    if has_documents and any(term in low for term in DOCUMENT_SECTION_TERMS):
        return True
    if has_documents and followup_topic:
        topic_low = followup_topic.lower()
        if any(phrase in topic_low for phrase in DOCUMENT_EXPLICIT_TERMS) or any(
            term in topic_low for term in DOCUMENT_SECTION_TERMS
        ):
            return True
    return False


def classify_user_query(
    user_query: str,
    chat_history: Sequence[dict[str, str]] = (),
    has_documents: bool = False,
    selected_image_style: str = "auto",
) -> QueryRouteDecision:
    """Classify the user's question into one of 10 categories and select required tools."""
    raw_query = " ".join((user_query or "").strip().split())
    low = raw_query.lower()

    is_followup, resolved_query, followup_topic = _detect_followup(raw_query, chat_history)

    # 1. Image Search & AI Image Generation Requests (skip if clearly conceptual/coding)
    is_conceptual_or_code = any(
        low.startswith(prefix) for prefix in CONCEPTUAL_NON_IMAGE_PREFIXES
    ) or any(kw in low for kw in CODING_KEYWORDS)

    if not is_conceptual_or_code:
        img_routing = classify_image_intent(
            user_message=raw_query,
            selected_style=selected_image_style,
        )
        if img_routing.route == "online_search":
            return QueryRouteDecision(
                category="Image Search Requests",
                effective_query=img_routing.cleaned_prompt or raw_query,
                is_followup=is_followup,
                followup_context_topic=followup_topic,
                use_image_search=True,
                image_route="online_search",
                image_subject=img_routing.cleaned_prompt,
                image_style=img_routing.detected_style,
                active_capabilities=["Online Image Search"],
            )
        if img_routing.route == "ai_generate":
            return QueryRouteDecision(
                category="AI Image Generation Requests",
                effective_query=img_routing.cleaned_prompt or raw_query,
                is_followup=is_followup,
                followup_context_topic=followup_topic,
                use_image_generation=True,
                image_route="ai_generate",
                image_subject=img_routing.cleaned_prompt,
                image_style=img_routing.detected_style,
                active_capabilities=["AI Image Generation"],
            )
        if img_routing.route == "ambiguous":
            return QueryRouteDecision(
                category="Image Search Requests",
                effective_query=img_routing.cleaned_prompt or raw_query,
                is_followup=is_followup,
                followup_context_topic=followup_topic,
                image_route="ambiguous",
                image_subject=img_routing.cleaned_prompt,
                image_style=img_routing.detected_style,
                image_clarification=img_routing.clarification_question,
                active_capabilities=["Image Intent Clarification"],
            )

    # 2. Detect independent capability signals
    needs_rag = _references_uploaded_document(
        raw_query,
        has_documents=has_documents,
        followup_topic=followup_topic,
    )
    needs_web = should_use_web_search(raw_query) or (
        is_followup and bool(followup_topic) and should_use_web_search(followup_topic)
    )
    is_coding = any(kw in low for kw in CODING_KEYWORDS) or (
        is_followup and bool(followup_topic) and any(kw in followup_topic.lower() for kw in CODING_KEYWORDS)
    )
    is_math = _looks_like_math_expression(raw_query)
    is_advice = any(cue in low for cue in OPINION_ADVICE_CUES)
    is_technical = any(cue in low for cue in TECHNICAL_CUES) or (
        is_followup and bool(followup_topic) and any(cue in followup_topic.lower() for cue in TECHNICAL_CUES)
    )

    # 3. Check for Mixed Questions (2+ distinct capabilities combined)
    signal_count = sum(
        1
        for flag in (needs_rag, needs_web, is_coding, is_math)
        if flag
    )
    if signal_count >= 2:
        caps: list[str] = ["Gemini Direct"]
        if needs_rag:
            caps.append("ChromaDB RAG")
        if needs_web:
            caps.append("Live Web Search")
        if is_coding:
            caps.append("Code Generation")
        if is_math:
            caps.append("Step-by-Step Math")

        return QueryRouteDecision(
            category="Mixed Questions",
            effective_query=resolved_query,
            is_followup=is_followup,
            followup_context_topic=followup_topic,
            use_web_search=needs_web,
            use_rag=needs_rag,
            formatting_instruction=CATEGORY_FORMATTING_INSTRUCTIONS["Mixed Questions"],
            active_capabilities=caps,
        )

    # 4. Single-capability specialized routes
    if needs_rag:
        return QueryRouteDecision(
            category="Uploaded Document Questions",
            effective_query=resolved_query,
            is_followup=is_followup,
            followup_context_topic=followup_topic,
            use_rag=True,
            formatting_instruction=CATEGORY_FORMATTING_INSTRUCTIONS[
                "Uploaded Document Questions"
            ],
            active_capabilities=["ChromaDB RAG", "Gemini"],
        )

    if needs_web:
        return QueryRouteDecision(
            category="Current Affairs and Latest Information",
            effective_query=resolved_query,
            is_followup=is_followup,
            followup_context_topic=followup_topic,
            use_web_search=True,
            formatting_instruction=CATEGORY_FORMATTING_INSTRUCTIONS[
                "Current Affairs and Latest Information"
            ],
            active_capabilities=["Live Web Search", "Gemini"],
        )

    if is_coding:
        return QueryRouteDecision(
            category="Programming and Coding Questions",
            effective_query=resolved_query,
            is_followup=is_followup,
            followup_context_topic=followup_topic,
            formatting_instruction=CATEGORY_FORMATTING_INSTRUCTIONS[
                "Programming and Coding Questions"
            ],
            active_capabilities=["Gemini Direct (Coding)"],
        )

    if is_math:
        return QueryRouteDecision(
            category="Mathematical Questions",
            effective_query=resolved_query,
            is_followup=is_followup,
            followup_context_topic=followup_topic,
            formatting_instruction=CATEGORY_FORMATTING_INSTRUCTIONS[
                "Mathematical Questions"
            ],
            active_capabilities=["Gemini Direct (Math)"],
        )

    if is_advice:
        return QueryRouteDecision(
            category="Personal Opinion and Advice Questions",
            effective_query=resolved_query,
            is_followup=is_followup,
            followup_context_topic=followup_topic,
            formatting_instruction=CATEGORY_FORMATTING_INSTRUCTIONS[
                "Personal Opinion and Advice Questions"
            ],
            active_capabilities=["Gemini Direct + Memory"],
        )

    if is_technical:
        return QueryRouteDecision(
            category="Technical Questions",
            effective_query=resolved_query,
            is_followup=is_followup,
            followup_context_topic=followup_topic,
            formatting_instruction=CATEGORY_FORMATTING_INSTRUCTIONS[
                "Technical Questions"
            ],
            active_capabilities=["Gemini Direct (Technical)"],
        )

    # 5. Default: General Knowledge Questions (direct Gemini response, no forced RAG/Web)
    return QueryRouteDecision(
        category="General Knowledge Questions",
        effective_query=resolved_query,
        is_followup=is_followup,
        followup_context_topic=followup_topic,
        formatting_instruction=CATEGORY_FORMATTING_INSTRUCTIONS[
            "General Knowledge Questions"
        ],
        active_capabilities=["Gemini Direct"],
    )