# NovaTech RAG Chatbot

A chatbot that answers questions about internal company documents: engineering standards, an onboarding guide, a security policy and a product knowledge base. It finds the most relevant passages, has an LLM answer using only those passages, and shows which files and sections the answer came from.

Built with Python, Streamlit, ChromaDB, scikit-learn and the Groq API (`openai/gpt-oss-120b`).

## How it works

1. Each `.txt` file in `_data/` is split into paragraphs. Every paragraph keeps the document title and the section it sits in. This matters because the same kind of rule can appear in two documents (both the security policy and the product knowledge base state a 12 character password minimum), and the section name tells them apart.
2. The chunks are indexed in memory, either as TF-IDF vectors (the default, light enough for a small server) or as sentence embeddings in ChromaDB. The sidebar switches between the two so their results can be compared on the same question.
3. A question retrieves the top k chunks by cosine similarity (k is adjustable, default 3).
4. The chunks go to the LLM with an instruction to answer only from them and to say so when the answer isn't there.
5. The app shows the answer, the source files, and the retrieved chunks with their similarity scores.

## Evaluation

`evaluate.py` runs 26 questions from `eval/questions.json`. Each one is labelled with the file and section that contain the answer, and the script checks whether a retriever finds them. It does not call the LLM, so it runs without an API key.

- Hit@1 / Hit@k: the right file is the top result / among the top k
- Sec@k: the right file and section are among the top k
- MRR: mean reciprocal rank of the right file

```bash
python evaluate.py                      # both retrievers, k=3
python evaluate.py --retriever tfidf
python evaluate.py -k 5 --show-misses   # list failed questions
```

With TF-IDF and k=3, the right file is retrieved for all 26 questions (Hit@3 1.00), the right section for 25 (Sec@3 0.96), and the right file is the first result for 24 (Hit@1 0.92).

The document set is small, so scores are high for both approaches and the gap between them is narrow. A larger collection would separate them better. Retrieval is also the only thing measured; answer quality is not scored.

## Project layout

```
streamlit_app.py     chat interface
rag.py               chunking, retrievers, prompt, LLM call
evaluate.py          retrieval evaluation
eval/questions.json  labelled questions
tests/test_rag.py    unit tests
_data/               the documents
Dockerfile
```

## Run locally

You need Python 3.11 or newer and a free API key from [console.groq.com](https://console.groq.com).

```bash
git clone https://github.com/Gandhamvinaykumar/NovaTech_Rag_chatbot.git
cd NovaTech_Rag_chatbot
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Add your Groq API key to `.env`.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python -m streamlit run streamlit_app.py
```

Add your Groq API key to `.env`.

The app opens at http://localhost:8501. It starts with the TF-IDF retriever. Selecting the embedding retriever the first time downloads a small embedding model.

Tests: `pip install pytest` then `pytest`.

## Docker and Render

```bash
docker build -t novatech-rag .
docker run -p 8501:8501 -e GROQ_API_KEY=your_key novatech-rag
```

On Render, create a Web Service from this repository, choose the Docker runtime, and add `GROQ_API_KEY` as an environment variable. The Dockerfile uses the `PORT` variable Render provides. The app starts with TF-IDF, which needs little memory. The embedding retriever needs more RAM than Render's free instance has to spare, so use it locally or on a larger instance. Free instances go to sleep when idle, so the first request after a pause is slow.