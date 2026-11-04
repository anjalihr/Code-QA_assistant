"""Streamlit UI: streaming answers, [n] citations, source snippets, short conversation memory."""
import re
import time

import streamlit as st

import config
from rag.llm import stream_answer
from rag.pipeline import retrieve_for_question, validate_question
from rag.prompt import NO_ANSWER_MESSAGE

st.set_page_config(page_title="JS Code Assistant")


@st.cache_resource(show_spinner="Loading models and index (first run takes a moment)...")
def load_retriever():
    from rag.retrieval import Retriever

    retriever = Retriever()
    retriever.warm_up()
    return retriever

def plain_preview(text: str, n: int = 300) -> str:
    """Flatten MDN markdown to safe plain text for a short preview."""
    body = text.split("\n\n", 1)[-1]                       # drop the "title > heading" prefix
    body = re.sub(r"```\w*", "", body)                     # code fences
    body = re.sub(r"^#+\s*", "", body, flags=re.M)         # heading markers
    body = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", body)   # [text](url) -> text
    body = " ".join(body.replace("`", "").split())         # inline code ticks, collapse whitespace
    body = body[:n].rstrip() + ("…" if len(body) > n else "")
    return re.sub(r"([\\*_\[\]#$~<>|])", r"\\\1", body)    # escape so caption shows it literally

def render_sources(hits, answer: str) -> None:
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}

    def show(i, h):
        st.markdown(f"**[{i}]** [{h.title} › {h.heading}]({h.url})")
        st.caption(plain_preview(h.text))

    cited_hits = [(i, h) for i, h in enumerate(hits, 1) if i in cited]
    other_hits = [(i, h) for i, h in enumerate(hits, 1) if i not in cited]
    if cited_hits:
        st.markdown("**Sources**")
        for i, h in cited_hits:
            show(i, h)
    if other_hits:
        with st.expander("Other retrieved passages"):
            for i, h in other_hits:
                show(i, h)


def llm_history() -> list[dict]:
    msgs = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    return msgs[-config.HISTORY_TURNS * 2 :]


# ── state ──
st.session_state.setdefault("messages", [])
st.session_state.setdefault("count", 0)
st.session_state.setdefault("last_ts", 0.0)

# ── sidebar ──
with st.sidebar:
    st.header("About")
    st.write(
        "Answers JavaScript questions from the MDN docs using hybrid search "
        "(BM25 + embeddings), a cross-encoder reranker, and OpenAI's gpt-oss-120b on Groq."
    )
    st.caption("Docs: MDN Web Docs, CC-BY-SA 2.5.")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

st.title("📚 JavaScript Code Assistant")

try:
    retriever = load_retriever()
except Exception as exc:
    st.error(f"Couldn't load the search index: {exc}")
    st.stop()

# ── history ──
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("hits"):
            render_sources(m["hits"], m["content"])

# ── new question ──
question = st.chat_input("Ask a JavaScript question...")
if question:
    error = validate_question(question)
    if error:
        st.warning(error)
        st.stop()
    if st.session_state.count >= config.MAX_QUESTIONS_PER_SESSION:
        st.warning("Session question limit reached. Refresh the page to start over.")
        st.stop()
    if time.time() - st.session_state.last_ts < config.COOLDOWN_SECONDS:
        st.warning("Slow down a little and try again.")
        st.stop()
    st.session_state.last_ts = time.time()
    st.session_state.count += 1

    history = llm_history()
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the docs..."):
            query, hits = retrieve_for_question(retriever, question, history)
        if query != question:
            st.caption(f"🔎 Searched for: *{query}*")

        if not hits:
            answer = NO_ANSWER_MESSAGE
            st.markdown(answer)
        else:
            answer = st.write_stream(stream_answer(question, hits, history))
            render_sources(hits, answer)

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": answer, "hits": hits})
