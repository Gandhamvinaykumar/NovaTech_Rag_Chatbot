"""Core RAG logic: chunking, retrieval, and answer generation.

Kept free of any Streamlit code so it can be tested and evaluated on its own.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

DATA_FOLDER = Path(__file__).parent / "_data"
DEFAULT_MODEL = "openai/gpt-oss-120b"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

MIN_CHUNK_CHARS = 50          # skip fragments too short to be meaningful
_SECTION_RE = re.compile(r"^SECTION\s+\d+\s*:\s*.+$", re.IGNORECASE | re.MULTILINE)

SYSTEM_PROMPT = (
    "You are a helpful NovaTech company assistant. "
    "Answer questions using ONLY the provided context. "
    "If the context does not contain enough information, "
    "say 'I don't have enough information to answer this.' "
    "Be concise and direct."
)


# ──────────────────────────────────────
# DATA MODEL
# ──────────────────────────────────────

@dataclass(frozen=True)
class Chunk:
    source: str      # file name, e.g. "security_policy.txt"
    doc_title: str   # first line of the file
    section: str     # e.g. "SECTION 2: DATA CLASSIFICATION AND HANDLING"
    text: str        # the paragraph itself

    @property
    def index_text(self) -> str:
        """Text used for retrieval: the paragraph plus its document/section context."""
        return f"{self.doc_title} - {self.section}\n{self.text}"


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float     # similarity in [0, 1]; higher is better


# ──────────────────────────────────────
# CHUNKING
# ──────────────────────────────────────

def chunk_text(text: str, source: str) -> list[Chunk]:
    """Split one document into paragraph chunks, tagging each with its section."""
    text = text.replace("\r\n", "\n").strip()
    doc_title = text.split("\n", 1)[0].strip()
    section = "Introduction"
    chunks: list[Chunk] = []

    for para in text.split("\n\n"):
        para = para.strip()

        # "=====\nSECTION 1: TITLE\n=====" blocks only set the current section
        if para.startswith("===="):
            match = _SECTION_RE.search(para)
            if match:
                section = match.group(0).strip()
            continue

        if len(para) < MIN_CHUNK_CHARS:
            continue
        # the title line + version line at the top of a file
        if para.startswith(doc_title):
            continue

        chunks.append(Chunk(source=source, doc_title=doc_title, section=section, text=para))
    return chunks


def load_chunks(data_folder: Path | str = DATA_FOLDER) -> list[Chunk]:
    data_folder = Path(data_folder)
    if not data_folder.exists():
        raise FileNotFoundError(f"_data/ folder not found at: {data_folder}")
    chunks: list[Chunk] = []
    for path in sorted(data_folder.glob("*.txt")):
        chunks.extend(chunk_text(path.read_text(encoding="utf-8"), path.name))
    if not chunks:
        raise ValueError(f"No .txt documents with usable content in {data_folder}")
    return chunks


# ──────────────────────────────────────
# RETRIEVERS
# ──────────────────────────────────────

class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 3) -> list[Hit]: ...


class TfidfRetriever:
    """Lexical baseline: TF-IDF vectors + cosine similarity (scikit-learn)."""

    name = "tfidf"

    def __init__(self, chunks: list[Chunk]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform([c.index_text for c in chunks])

    def search(self, query: str, k: int = 3) -> list[Hit]:
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        top = scores.argsort()[::-1][:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in top]


class EmbeddingRetriever:
    """Semantic retrieval: ChromaDB with its default sentence-embedding model."""

    name = "embeddings"

    def __init__(self, chunks: list[Chunk], embedding_function=None):
        import chromadb

        self.chunks = chunks
        client = chromadb.EphemeralClient()
        try:  # clean slate if the app was reloaded
            client.delete_collection("docs")
        except Exception:
            pass
        extra = {"embedding_function": embedding_function} if embedding_function else {}
        self.collection = client.create_collection(
            "docs", configuration={"hnsw": {"space": "cosine"}}, **extra
        )
        self.collection.add(
            ids=[f"chunk_{i}" for i in range(len(chunks))],
            documents=[c.index_text for c in chunks],
        )

    def search(self, query: str, k: int = 3) -> list[Hit]:
        res = self.collection.query(query_texts=[query], n_results=k)
        ids = res["ids"][0]
        distances = res["distances"][0]  # type: ignore[index]
        hits = []
        for chunk_id, dist in zip(ids, distances):
            chunk = self.chunks[int(chunk_id.split("_")[1])]
            hits.append(Hit(chunk, max(0.0, 1.0 - float(dist))))  # cosine distance -> similarity
        return hits


def build_retriever(kind: str, chunks: list[Chunk]) -> Retriever:
    if kind == "tfidf":
        return TfidfRetriever(chunks)
    if kind == "embeddings":
        return EmbeddingRetriever(chunks)
    raise ValueError(f"Unknown retriever: {kind!r} (use 'embeddings' or 'tfidf')")


# ──────────────────────────────────────
# GENERATION
# ──────────────────────────────────────

def get_api_key() -> str | None:
    # Prefer GROQ_API_KEY; fall back to the old lowercase name
    return os.getenv("GROQ_API_KEY") or os.getenv("groq_api_key")


def get_client(api_key: str):
    from openai import OpenAI

    return OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    context = "\n\n---\n\n".join(
        f"[{h.chunk.source} | {h.chunk.section}]\n{h.chunk.text}" for h in hits
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]


def answer_question(client, retriever: Retriever, question: str,
                    k: int = 3, model: str | None = None) -> dict:
    hits = retriever.search(question, k=k)
    response = client.chat.completions.create(
        model=model or os.getenv("GROQ_MODEL", DEFAULT_MODEL),
        messages=build_messages(question, hits),
        temperature=0.2,
    )
    return {
        "answer": response.choices[0].message.content,
        "sources": sorted({h.chunk.source for h in hits}),
        "hits": hits,
    }
