"""Glue: validate -> rewrite follow-ups -> retrieve."""
from __future__ import annotations

import config
from rag.llm import rewrite_query
from rag.retrieval import Hit, Retriever


def validate_question(question: str) -> str | None:
    q = question.strip()
    if not q:
        return "Please type a question."
    if len(q) > config.MAX_QUESTION_CHARS:
        return f"Please keep questions under {config.MAX_QUESTION_CHARS} characters."
    return None


def retrieve_for_question(retriever: Retriever, question: str, history: list[dict]) -> tuple[str, list[Hit]]:
    query = rewrite_query(question, history)
    hits = retriever.search(
        query,
        mode="hybrid",
        rerank=True,
        k=config.TOP_K,
        candidates=config.CANDIDATES,
        threshold=config.RERANK_THRESHOLD,
    )
    return query, hits
