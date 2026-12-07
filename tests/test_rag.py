"""Offline tests: no API key, no model download."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

import evaluate
import rag

SAMPLE = """Acme Corp - Handbook
Version 1.0

============================================================
SECTION 1: LEAVE
============================================================

Annual Leave:
Employees get 20 days of paid annual leave every year.

Short.

============================================================
SECTION 2: EXPENSES
============================================================

Claims:
Expense claims must be submitted within 30 days with receipts attached.
"""


def test_chunk_text_tracks_sections_and_skips_noise():
    chunks = rag.chunk_text(SAMPLE, "handbook.txt")
    assert [c.section for c in chunks] == ["SECTION 1: LEAVE", "SECTION 2: EXPENSES"]
    assert all(c.source == "handbook.txt" for c in chunks)
    assert all(len(c.text) >= rag.MIN_CHUNK_CHARS for c in chunks)
    assert not any("====" in c.text for c in chunks)


def test_chunk_text_handles_windows_line_endings():
    chunks = rag.chunk_text(SAMPLE.replace("\n", "\r\n"), "handbook.txt")
    assert len(chunks) == 2


def test_load_chunks_reads_every_document():
    chunks = rag.load_chunks()
    sources = {c.source for c in chunks}
    assert sources == {p.name for p in rag.DATA_FOLDER.glob("*.txt")}
    assert len(chunks) > 50


def test_load_chunks_missing_folder():
    with pytest.raises(FileNotFoundError):
        rag.load_chunks("does-not-exist")


def test_tfidf_retrieves_relevant_chunk():
    retriever = rag.build_retriever("tfidf", rag.load_chunks())
    hits = retriever.search("How long do API access tokens last?", k=3)
    assert hits[0].chunk.source == "engineering_standards.txt"
    assert hits[0].score >= hits[-1].score


def test_unknown_retriever_rejected():
    with pytest.raises(ValueError):
        rag.build_retriever("magic", rag.load_chunks())


def test_build_messages_includes_context_and_question():
    chunks = rag.chunk_text(SAMPLE, "handbook.txt")
    messages = rag.build_messages("How many leave days?", [rag.Hit(chunks[0], 0.9)])
    assert messages[0]["role"] == "system"
    assert "20 days" in messages[1]["content"]
    assert "handbook.txt" in messages[1]["content"]
    assert "How many leave days?" in messages[1]["content"]


def test_eval_questions_reference_real_files_and_sections():
    questions = json.loads(evaluate.QUESTIONS_FILE.read_text(encoding="utf-8"))
    chunks = rag.load_chunks()
    for q in questions:
        assert any(
            c.source == q["expected_source"] and q["expected_section"].lower() in c.section.lower()
            for c in chunks
        ), q


def test_tfidf_baseline_meets_floor():
    questions = json.loads(evaluate.QUESTIONS_FILE.read_text(encoding="utf-8"))
    retriever = rag.build_retriever("tfidf", rag.load_chunks())
    assert evaluate.evaluate(retriever, questions, k=3)["hit@3"] >= 0.85


def test_mlflow_logging_records_metrics(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    questions = json.loads(evaluate.QUESTIONS_FILE.read_text(encoding="utf-8"))
    chunks = rag.load_chunks()
    result = evaluate.evaluate(rag.build_retriever("tfidf", chunks), questions, k=3)

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    evaluate.log_to_mlflow("tfidf", result, len(chunks), tracking_uri=uri)

    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["novatech-rag-retrieval"])
    assert len(runs) == 1
    assert runs.iloc[0]["metrics.mrr"] == pytest.approx(result["mrr"])
    assert runs.iloc[0]["params.retriever"] == "tfidf"
