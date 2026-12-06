import os
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
import chromadb

# ──────────────────────────────────────
# CONFIG
# ──────────────────────────────────────

load_dotenv()
GROQ_API_KEY = os.getenv("groq_api_key")


DATA_FOLDER = os.path.join(os.path.dirname(__file__), "_data")

# ──────────────────────────────────────
# PAGE SETUP
# ──────────────────────────────────────

# st.set_page_config() must be the FIRST Streamlit call in the script.
# It sets the browser tab title, favicon, and layout mode.
st.set_page_config(
    page_title="NovaTech Assistant",
    page_icon="💬",
    layout="centered"   
)

st.title("NovaTech Internal Assistant")
st.caption("Ask anything about company policies, products, or procedures.")
st.divider()   

# ──────────────────────────────────────
# RAG SETUP
# ──────────────────────────────────────

@st.cache_resource
def load_rag():
    
    if not os.path.exists(DATA_FOLDER):
        st.error(f"_data/ folder not found at: {DATA_FOLDER}")
        st.stop()   # halt the app — nothing works without documents


    client = OpenAI(
        api_key=GROQ_API_KEY,
        base_url="https://api.groq.com/openai/v1"
    )

    chroma = chromadb.EphemeralClient()

    # Clean slate — delete existing collection if app was reloaded
    try:
        chroma.delete_collection("docs")
    except Exception:
        pass

    collection = chroma.create_collection("docs")

    all_chunks    = []
    all_ids       = []
    all_metadatas = []
    chunk_id      = 0

    for filename in sorted(os.listdir(DATA_FOLDER)):
        if not filename.endswith(".txt"):
            continue

        with open(os.path.join(DATA_FOLDER, filename), "r") as f:
            text = f.read()

    
        for para in text.strip().split("\n\n"):
            para = para.strip()

            # Skip fragments too short to be meaningful (headers, single lines)
            if len(para) < 50:
                continue

            # Skip visual dividers like "==============================="
            if para.startswith("===="):
                continue

            all_chunks.append(para)
            all_ids.append(f"chunk_{chunk_id}")
            all_metadatas.append({"source": filename, "text": para})
            chunk_id += 1

    # Add all chunks in one batch — ChromaDB embeds them all here
    collection.add(
        documents=all_chunks,
        ids=all_ids,
        metadatas=all_metadatas
    )

    return collection, client, chunk_id


# Run load_rag() with a visible spinner.
# The spinner shows "Loading and indexing..." while ChromaDB downloads
# its model and processes the documents.
with st.spinner("Loading and indexing company documents..."):
    collection, groq_client, total_chunks = load_rag()

st.success(f"Ready — {total_chunks} document chunks indexed.", icon="✅")
st.divider()

# ──────────────────────────────────────
# CHAT HISTORY
# ──────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

# ──────────────────────────────────────
# RAG FUNCTION
# ──────────────────────────────────────

def ask_rag(question: str) -> dict:

    # Retrieve top 3 most semantically relevant chunks
    results = collection.query(query_texts=[question], n_results=3)

    chunks  = results["documents"][0]                           # type: ignore # list of 3 strings
    sources = [m["source"] for m in results["metadatas"][0]]   # type: ignore # list of 3 filenames

    # Build the augmented prompt
    context = "\n\n---\n\n".join(chunks)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful NovaTech company assistant. "
                "Answer questions using ONLY the provided context. "
                "If the context does not contain enough information, "
                "say 'I don't have enough information to answer this.' "
                "Be concise and direct."
            )
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}"
        }
    ]

    # Call Groq LLM
    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages, # type: ignore
        temperature=0.2
    )

    answer = response.choices[0].message.content

    return {
        "answer":  answer,
        "sources": list(set(sources)),        
        "chunks":  list(zip(chunks, sources)) 
    }

# ──────────────────────────────────────
# RENDER CHAT HISTORY
# ──────────────────────────────────────

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        
        if msg["role"] == "assistant" and msg.get("sources"):

            st.caption(f"Sources: {', '.join(msg['sources'])}")

            with st.expander("View retrieved document chunks"):
                for i, (chunk_text, source_file) in enumerate(msg["chunks"], 1):
                    st.markdown(f"**Chunk {i} — `{source_file}`**")
                    st.info(chunk_text)   # st.info() renders a blue info box

# ──────────────────────────────────────
# CHAT INPUT
# ──────────────────────────────────────

question = st.chat_input("Ask a question about NovaTech policies or products...")

if question:

    with st.chat_message("user"):
        st.markdown(question)

    st.session_state.messages.append({"role": "user", "content": question})

    # Render the assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            result = ask_rag(question)

        st.markdown(result["answer"])
        st.caption(f"Sources: {', '.join(result['sources'])}")

        with st.expander("View retrieved document chunks"):
            for i, (chunk_text, source_file) in enumerate(result["chunks"], 1):
                st.markdown(f"**Chunk {i} — `{source_file}`**")
                st.info(chunk_text)

    # Persist the assistant response (including sources and chunks for re-render)
    st.session_state.messages.append({
        "role":    "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "chunks":  result["chunks"]
    })