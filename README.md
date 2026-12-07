# NovaTech RAG Chatbot

A chatbot that answers questions about internal company documents such as engineering standards, an onboarding guide, a security policy and a product knowledge base. It finds the most relevant passages, has an LLM answer using only those passages, and shows which files and sections the answer came from.

Built with Python, Streamlit, ChromaDB, scikit-learn and the Groq API (`openai/gpt-oss-120b`).

[![CI](https://github.com/Gandhamvinaykumar/NovaTech_Rag_chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/Gandhamvinaykumar/NovaTech_Rag_chatbot/actions)

Live demo: https://rag-chatbot-deployement-3sxo.onrender.com/ (hosted on Render's free tier, so the first load after a pause can take a minute)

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

Results on the current 115 chunks, k=3:

| Retriever | Hit@1 | Hit@3 | Sec@3 | MRR |
|---|---|---|---|---|
| TF-IDF | 0.85 | 0.96 | 0.92 | 0.90 |
| Embeddings | 0.96 | 0.96 | 0.92 | 0.96 |

Both retrievers find the right file in the top three for 25 of 26 questions and the right section for 24, so recall is the same. The difference is ranking: embeddings put the right file first for 25 questions and TF-IDF for 22. That is why the deployed app can use TF-IDF by default and still return sensible sources, while the embedding retriever is the better choice when the top result matters most.

The evaluation set is small, so a single question moves a score by about 4 points. Retrieval is also the only thing measured; answer quality is not scored.

## Experiment tracking

`python evaluate.py --mlflow` logs each run (retriever, k, number of chunks, metrics and the questions that missed) to a local MLflow store, so different settings can be compared side by side.

```bash
pip install mlflow "starlette<1.4"      # the pin avoids a version clash with Streamlit
python evaluate.py --mlflow -k 1
python evaluate.py --mlflow -k 3
python evaluate.py --mlflow -k 5
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://localhost:5000 to compare the runs. GitHub Actions runs the tests and the TF-IDF evaluation on every push.

## Project layout

```
streamlit_app.py     chat interface
rag.py               chunking, retrievers, prompt, LLM call
evaluate.py          retrieval evaluation
eval/questions.json  labelled questions
tests/test_rag.py    unit tests
.github/workflows/   CI: tests and evaluation on every push
_data/               the documents
Dockerfile
```

## Run locally

You need Python 3.11 or newer and a free API key from [console.groq.com](https://console.groq.com).

```bash
git clone https://github.com/Gandhamvinaykumar/NovaTech_Rag_chatbot.git
cd NovaTech_Rag_chatbot
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
```

Put your key in `.env`, then:

```bash
streamlit run streamlit_app.py
```

The app opens at http://localhost:8501. It starts with the TF-IDF retriever. Selecting the embedding retriever the first time downloads a small embedding model.

Tests: `pip install pytest` then `pytest`.

## Docker

```bash
docker build -t novatech-rag .
docker run -p 8501:8501 -e GROQ_API_KEY=your_key novatech-rag
```

The live demo runs this image on Render's free tier with TF-IDF as the default retriever. The embedding retriever needs more memory than a free instance has to spare, so use it locally.
