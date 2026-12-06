# NovaTech RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers employee and support questions from company documents. It retrieves the most relevant passages, asks an LLM to answer **only from that context**, and shows exactly which documents and sections the answer came from.

The project also includes an **evaluation harness** that measures retrieval quality and compares semantic (embedding) search against a TF-IDF keyword baseline, so design changes can be judged with numbers.

**Stack:** Python · Streamlit · ChromaDB (sentence embeddings) · scikit-learn (TF-IDF) · Groq API (`openai/gpt-oss-120b` via the OpenAI-compatible client) · Docker · GitHub Actions

<!-- Add a screenshot or GIF here once the app is running: ![demo](docs/demo.gif) -->

## Features

- **Grounded answers**: the model is instructed to use only the retrieved context, and to say it doesn't know otherwise.
- **Transparent sources**: every answer lists its source files, with an expandable view of the retrieved chunks, their sections, and similarity scores.
- **Section-aware chunking**: documents are split by paragraph and each chunk is tagged with its document title and section, which improves retrieval.
- **Two retrievers, switchable in the UI**: semantic search (ChromaDB embeddings) and a TF-IDF baseline.
- **Adjustable top-k**, example questions, and chat history.
- **Retrieval evaluation** (`evaluate.py`): Hit@1, Hit@k, section-level Hit@k, and MRR over a labelled question set.
- **Offline tests and CI** for chunking, retrieval, and the evaluation set.

## Architecture

```mermaid
flowchart LR
    A[Question] --> B[Retriever<br/>embeddings or TF-IDF]
    D[(_data/*.txt<br/>section-tagged chunks)] --> B
    B -->|top-k chunks| C[Prompt: context + question]
    C --> E[Groq LLM]
    E --> F[Answer + sources + retrieved chunks]
```

1. At startup each `.txt` file in `_data/` is split into paragraph chunks (short fragments and divider lines are dropped). Each chunk keeps its file, document title, and section.
2. Chunks are indexed in memory: embedded by ChromaDB, or vectorised with TF-IDF. The index is rebuilt on every start.
3. For each question the top-k chunks are retrieved by cosine similarity.
4. The chunks are sent to the LLM with an instruction to answer only from them.
5. The UI shows the answer, its sources, and the chunks used.

## Project structure

```
├── streamlit_app.py      # Chat UI
├── rag.py                # Chunking, retrievers, prompt, generation (no UI code)
├── evaluate.py           # Retrieval evaluation (Hit@k, MRR), no API key needed
├── eval/questions.json   # 26 labelled questions (expected file + section)
├── tests/test_rag.py     # Offline unit tests
├── _data/                # Sample company documents (fictional company)
├── Dockerfile
├── requirements.txt / requirements-dev.txt
└── .github/workflows/ci.yml
```

## Run locally

Requires Python 3.11+ and a free [Groq API key](https://console.groq.com).

```bash
git clone https://github.com/Gandhamvinaykumar/NovaTech_Rag_chatbot.git
cd NovaTech_Rag_chatbot
```

#### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Add your Groq API key to `.env`.

#### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python -m streamlit run streamlit_app.py
```

Add your Groq API key to `.env`.

Open http://localhost:8501. The first start with the embedding retriever downloads a small sentence-embedding model; the TF-IDF retriever needs no download.

## Run with Docker

```bash
docker build -t novatech-rag .
docker run -p 8501:8501 -e GROQ_API_KEY=your_key novatech-rag
```

The container honours the `PORT` environment variable, so it also runs on hosts like Render. Set `GROQ_API_KEY` in the host's environment settings. Never commit keys.

## Evaluate retrieval

`evaluate.py` checks, for 26 labelled questions, whether the chunk containing the answer is retrieved. It does not call the LLM, so it needs no API key.

```bash
pip install -r requirements-dev.txt
python evaluate.py                      # compare TF-IDF and embeddings (k=3)
python evaluate.py --retriever tfidf    # one retriever
python evaluate.py -k 5 --show-misses   # see which questions failed
pytest                                  # unit tests
```

| Metric | Meaning |
|---|---|
| Hit@1 / Hit@k | Right **file** is the top result / among the top k |
| Sec@k | Right file **and section** among the top k |
| MRR | Mean reciprocal rank of the right file |

Baseline (TF-IDF, k=3, 26 questions): Hit@1 0.92, Hit@3 1.00, Sec@3 0.96, MRR 0.96.

Run `python evaluate.py` to compare against the embedding retriever on your machine.

## Limitations and next steps

- The sample corpus is small (4 documents), so retrieval scores are high and differences between retrievers are small. A larger, messier corpus would be a harder test.
- Chunking is paragraph-based with no overlap and retrieval is a fixed top-k with no reranking.
- The evaluation measures retrieval only. Next: measure answer faithfulness and correct "I don't know" behaviour on unanswerable questions.
- No conversation memory: each question is answered independently.
- The index is rebuilt on every start (fine here, not for large corpora).

## Troubleshooting

| Problem | Fix |
|---|---|
| "GROQ_API_KEY is not set" | Create `.env` from `.env.example` and add your key |
| "Could not build the search index" | The embedding model couldn't download; check your connection or switch to TF-IDF in the sidebar |
| "The language model request failed" | Check your API key, network, and Groq rate limits |

## Author

Built by [Gandhamvinaykumar](https://github.com/Gandhamvinaykumar) as part of an AI/ML portfolio.

## License

MIT, see [LICENSE](LICENSE).
