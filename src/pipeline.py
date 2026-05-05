import os
import time
from dotenv import load_dotenv
from src.m1_extraction import (
    extract_triples_openai, extract_triples_rule_based,
    save_triples, get_token_usage, reset_token_usage,
)
from src.m2_graph import build_graph, save_graph_image
from src.m3_query import query_graph_multihop, graph_answer_openai, graph_answer_rule_based, textualize_triples
from src.m4_eval import run_evaluation

# --- Timing info shared across modules ---
_timing = {}


def get_timing():
    return _timing.copy()


def load_corpus(path="data/raw_corpus.txt"):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def run_indexing(corpus_path="data/raw_corpus.txt", use_openai=None):
    load_dotenv()
    reset_token_usage()

    corpus = load_corpus(corpus_path)

    if use_openai is None:
        use_openai = os.getenv("USE_OPENAI", "false").lower() == "true"

    # --- Extraction timing ---
    t0 = time.perf_counter()
    triples = extract_triples_openai(corpus) if use_openai else extract_triples_rule_based(corpus)
    _timing["extraction_seconds"] = round(time.perf_counter() - t0, 4)

    save_triples(triples)

    # --- Graph construction timing ---
    t0 = time.perf_counter()
    G = build_graph(triples)
    save_graph_image(G)
    _timing["graph_build_seconds"] = round(time.perf_counter() - t0, 4)

    _timing["total_indexing_seconds"] = round(
        _timing["extraction_seconds"] + _timing["graph_build_seconds"], 4
    )
    _timing["use_openai"] = use_openai

    return G, triples, corpus


def ask_question(G, question, use_openai_answer=True):
    triples = query_graph_multihop(G, question, depth=2)
    context = textualize_triples(triples)
    answer = graph_answer_openai(question, triples) if use_openai_answer else graph_answer_rule_based(question, triples)
    return {"question": question, "context": context, "answer": answer}


def run_full_pipeline():
    G, triples, corpus = run_indexing()
    print("========== TRIPLES ==========")
    for t in triples:
        print(t)
    print("\nSaved graph: outputs/graph.png")
    report = run_evaluation(G, corpus)
    print("Saved report: outputs/report.json")
    print("Flat RAG Accuracy:", report["flat_rag_accuracy"])
    print("GraphRAG Accuracy:", report["graph_rag_accuracy"])
