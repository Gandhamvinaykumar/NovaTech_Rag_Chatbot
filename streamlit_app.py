"""Streamlit chat UI. The retrieval and generation logic is in rag.py."""
import streamlit as st
from dotenv import load_dotenv

import rag

load_dotenv()

EXAMPLE_QUESTIONS = [
    "Can I work from home during probation?",
    "What is the Business plan price per user?",
    "How do I report a phishing email?",
    "What is the minimum test coverage for new code?",
]

st.set_page_config(page_title="NovaTech Assistant", layout="centered")
st.title("NovaTech Internal Assistant")
st.caption("Ask anything about company policies, engineering standards, onboarding, or the CloudDesk Pro product.")

api_key = rag.get_api_key()
if not api_key:
    st.error("GROQ_API_KEY is not set. Copy `.env.example` to `.env` and add your key.")
    st.stop()


# Sidebar

with st.sidebar:
    st.header("Settings")
    retriever_kind = st.radio(
        "Retriever",
        ["tfidf", "embeddings"],
        format_func={"tfidf": "Keyword (TF-IDF)", "embeddings": "Semantic (embeddings)"}.get,
        help="TF-IDF is light and fast. Embeddings need more memory and download a model on first use.",
    )
    top_k = st.slider("Chunks retrieved (k)", 1, 6, 3)
    st.divider()
    st.subheader("Try asking")
    for example in EXAMPLE_QUESTIONS:
        if st.button(example, use_container_width=True):
            st.session_state.pending_question = example
    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# Index and client, cached across reruns

@st.cache_resource
def load_chunks():
    return rag.load_chunks()


@st.cache_resource
def load_retriever(kind: str):
    return rag.build_retriever(kind, load_chunks())


@st.cache_resource
def load_client(key: str):
    return rag.get_client(key)


try:
    with st.spinner("Loading and indexing company documents..."):
        chunks = load_chunks()
        retriever = load_retriever(retriever_kind)
except Exception as exc:
    st.error(f"Could not build the search index: {exc}")
    st.stop()

client = load_client(api_key)
st.success(f"Ready: {len(chunks)} chunks indexed from {len({c.source for c in chunks})} documents.")
st.divider()


# Chat

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_sources(sources, hits):
    st.caption(f"Sources: {', '.join(sources)}")
    with st.expander("View retrieved document chunks"):
        for i, (text, source, section, score) in enumerate(hits, 1):
            st.markdown(f"**Chunk {i}: `{source}`, {section}** (similarity {score:.2f})")
            st.info(text)


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            render_sources(msg["sources"], msg["hits"])

question = st.chat_input("Ask a question about NovaTech policies or products...")
question = question or st.session_state.pop("pending_question", None)

if question:
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents and generating answer..."):
                result = rag.answer_question(client, retriever, question, k=top_k)
        except Exception as exc:
            st.error(f"The language model request failed: {exc}")
            st.stop()

        hits = [(h.chunk.text, h.chunk.source, h.chunk.section, h.score) for h in result["hits"]]
        st.markdown(result["answer"])
        render_sources(result["sources"], hits)

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "hits": hits,
    })