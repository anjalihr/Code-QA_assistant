"""Groq calls: streaming answers and follow-up query rewriting. The SDK retries 429/5xx itself (max_retries)."""
from __future__ import annotations

import os
from typing import Iterator

import config
from rag.prompt import REWRITE_SYSTEM, build_messages

_client = None


def _get_client():
    global _client
    if _client is None:
        from groq import Groq

        _client = Groq(api_key=os.getenv("GROQ_API_KEY"), max_retries=3)
    return _client


def rewrite_query(question: str, history: list[dict]) -> str:
    """Turn 'what about while?' into a standalone query. Falls back to the raw question on any failure."""
    if not history:
        return question
    convo = "\n".join(f"{m['role'].title()}: {m['content'][:500]}" for m in history[-6:])
    try:
        resp = _get_client().chat.completions.create(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": REWRITE_SYSTEM},
                {"role": "user", "content": f"Conversation:\n{convo}\n\nFollow-up: {question}\n\nStandalone question:"},
            ],
            temperature=0,
            max_tokens=400,
            reasoning_effort="low",
        )
        return (resp.choices[0].message.content or "").strip() or question
    except Exception:
        return question


def stream_answer(question: str, hits, history: list[dict]) -> Iterator[str]:
    try:
        stream = _get_client().chat.completions.create(
            model=config.LLM_MODEL,
            messages=build_messages(question, hits, history),
            temperature=0.2,
            max_tokens=2048,
            reasoning_effort="low",
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    except Exception as exc:  # rate limit, network, missing key...
        yield f"\n\n⚠️ The language model request failed ({type(exc).__name__}). Check GROQ_API_KEY or try again shortly."
