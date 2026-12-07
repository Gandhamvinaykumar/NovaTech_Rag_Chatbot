"""Retrieval evaluation. No API key needed.

Each question in eval/questions.json is labelled with the file and section that
hold the answer. For each retriever we check whether that chunk comes back.

    python evaluate.py                      compare both retrievers, k=3
    python evaluate.py --retriever tfidf    one retriever
    python evaluate.py -k 5 --show-misses   list the questions that failed
    python evaluate.py --mlflow             also log each run to MLflow (see README)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag import build_retriever, load_chunks

QUESTIONS_FILE = Path(__file__).parent / "eval" / "questions.json"
RETRIEVERS = ["tfidf", "embeddings"]


def evaluate(retriever, questions: list[dict], k: int = 3) -> dict:
    """Hit@1, Hit@k (file), section hit@k (file and section) and MRR (file)."""
    hit1 = hitk = section_hitk = 0
    reciprocal_ranks = []
    misses = []

    for item in questions:
        hits = retriever.search(item["question"], k=k)
        sources = [h.chunk.source for h in hits]
        expected = item["expected_source"]

        rank = sources.index(expected) + 1 if expected in sources else None
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        hit1 += rank == 1
        hitk += rank is not None

        section_ok = any(
            h.chunk.source == expected
            and item["expected_section"].lower() in h.chunk.section.lower()
            for h in hits
        )
        section_hitk += section_ok
        if not section_ok:
            misses.append({
                "question": item["question"],
                "expected": f'{expected} / {item["expected_section"]}',
                "got": [f"{h.chunk.source} / {h.chunk.section}" for h in hits],
            })

    n = len(questions)
    return {
        "n": n,
        "k": k,
        "hit@1": hit1 / n,
        f"hit@{k}": hitk / n,
        f"section_hit@{k}": section_hitk / n,
        "mrr": sum(reciprocal_ranks) / n,
        "misses": misses,
    }


def log_to_mlflow(kind: str, result: dict, n_chunks: int, tracking_uri: str = "sqlite:///mlflow.db") -> None:
    """Record one evaluation run so runs with different settings can be compared in the MLflow UI."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("novatech-rag-retrieval")
    k = result["k"]
    with mlflow.start_run(run_name=f"{kind}-k{k}"):
        mlflow.log_params({"retriever": kind, "k": k, "questions": result["n"], "chunks": n_chunks})
        mlflow.log_metrics({
            "hit_at_1": result["hit@1"],
            "hit_at_k": result[f"hit@{k}"],
            "section_hit_at_k": result[f"section_hit@{k}"],
            "mrr": result["mrr"],
        })
        mlflow.log_dict({"misses": result["misses"]}, "section_misses.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--retriever", choices=[*RETRIEVERS, "all"], default="all")
    parser.add_argument("-k", type=int, default=3, help="number of chunks retrieved (default 3)")
    parser.add_argument("--show-misses", action="store_true", help="print questions whose section was not retrieved")
    parser.add_argument("--json", action="store_true", help="print results as JSON")
    parser.add_argument("--mlflow", action="store_true", help="log each run to MLflow (local mlflow.db)")
    args = parser.parse_args()

    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    chunks = load_chunks()
    kinds = RETRIEVERS if args.retriever == "all" else [args.retriever]

    results = {}
    for kind in kinds:
        results[kind] = evaluate(build_retriever(kind, chunks), questions, k=args.k)

    if args.mlflow:
        for kind, r in results.items():
            log_to_mlflow(kind, r, len(chunks))

    if args.json:
        print(json.dumps(results, indent=2))
        return

    k = args.k
    print(f"{len(questions)} questions, {len(chunks)} chunks, k={k}\n")
    print(f"{'retriever':<12}{'Hit@1':>8}{f'Hit@{k}':>8}{f'Sec@{k}':>8}{'MRR':>8}")
    for kind, r in results.items():
        print(f"{kind:<12}{r['hit@1']:>8.2f}{r[f'hit@{k}']:>8.2f}{r[f'section_hit@{k}']:>8.2f}{r['mrr']:>8.2f}")
    print("\nHit: right file retrieved. Sec: right file and section retrieved. MRR: mean reciprocal rank of the file.")

    if args.show_misses:
        for kind, r in results.items():
            print(f"\n--- {kind}: {len(r['misses'])} section misses ---")
            for m in r["misses"]:
                print(f"Q: {m['question']}\n   expected: {m['expected']}")
                for g in m["got"]:
                    print(f"   got:      {g}")


if __name__ == "__main__":
    main()
