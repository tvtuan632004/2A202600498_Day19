"""Benchmark evaluation: Flat RAG vs GraphRAG — 20 questions + cost analysis."""

import json
import os
import time
from src.m3_query import query_graph_multihop, graph_answer_rule_based
from src.m4_flat_rag import FlatRAGIndex
from src.m1_extraction import get_token_usage

BENCHMARK_QUESTIONS = [
    # --- Original 13 ---
    {"question": "OpenAI được thành lập khi nào?", "ground_truth": ["2015"]},
    {"question": "Ai là người sáng lập OpenAI?", "ground_truth": ["Sam Altman"]},
    {"question": "Google thuộc công ty nào?", "ground_truth": ["Alphabet"]},
    {"question": "Tesla được lãnh đạo bởi ai?", "ground_truth": ["Elon Musk"]},
    {"question": "Elon Musk là CEO của công ty nào?", "ground_truth": ["SpaceX"]},
    {"question": "Microsoft đầu tư vào công ty nào?", "ground_truth": ["OpenAI"]},
    {"question": "OpenAI phát triển sản phẩm nào?", "ground_truth": ["ChatGPT"]},
    {"question": "ChatGPT là gì?", "ground_truth": ["AI hội thoại"]},
    {"question": "Neo4j là gì?", "ground_truth": ["Graph Database", "cơ sở dữ liệu đồ thị"]},
    {"question": "NetworkX là gì?", "ground_truth": ["Python Graph Library", "thư viện Python"]},
    {"question": "GraphRAG dùng gì để truy vấn nhiều bước?", "ground_truth": ["Knowledge Graph", "đồ thị tri thức"]},
    {"question": "Flat RAG sử dụng kỹ thuật gì?", "ground_truth": ["Vector Search", "tìm kiếm vector"]},
    {"question": "NodeRAG được xây dựng trên thư viện nào?", "ground_truth": ["NetworkX"]},
    # --- 7 câu bổ sung (multi-hop & coverage) ---
    {"question": "Ai là người sáng lập Google?", "ground_truth": ["Larry Page"]},
    {"question": "NodeRAG hỗ trợ hệ thống nào?", "ground_truth": ["GraphRAG"]},
    {"question": "Sergey Brin đồng sáng lập công ty nào?", "ground_truth": ["Google"]},
    {"question": "Công ty nào đầu tư vào OpenAI?", "ground_truth": ["Microsoft"]},
    {"question": "Elon Musk đồng sáng lập công ty nào?", "ground_truth": ["OpenAI"]},
    {"question": "GraphRAG hỗ trợ loại truy vấn nào?", "ground_truth": ["Multi-hop Querying", "truy vấn thông tin nhiều bước", "nhiều bước"]},
    {"question": "Sản phẩm ChatGPT do công ty nào phát triển?", "ground_truth": ["OpenAI"]},
]


def contains_answer(answer, ground_truths):
    """Kiểm tra answer có chứa BẤT KỲ ground truth alias nào (EN hoặc VI)."""
    answer_lower = answer.lower()
    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]
    return any(gt.lower() in answer_lower for gt in ground_truths)


def run_evaluation(G, corpus):
    os.makedirs("outputs", exist_ok=True)

    # Build FAISS index once for all queries
    flat_index = FlatRAGIndex(corpus)

    results = []
    flat_correct = 0
    graph_correct = 0
    graph_total_ms = 0.0
    flat_total_ms = 0.0

    for item in BENCHMARK_QUESTIONS:
        q, gt = item["question"], item["ground_truth"]

        # --- Time GraphRAG ---
        t0 = time.perf_counter()
        graph_triples = query_graph_multihop(G, q)
        g_answer = graph_answer_rule_based(q, graph_triples)
        g_ms = (time.perf_counter() - t0) * 1000
        graph_total_ms += g_ms

        # --- Time Flat RAG ---
        t0 = time.perf_counter()
        f_answer = flat_index.search(q)
        f_ms = (time.perf_counter() - t0) * 1000
        flat_total_ms += f_ms

        g_ok = contains_answer(g_answer, gt)
        f_ok = contains_answer(f_answer, gt)
        graph_correct += int(g_ok)
        flat_correct += int(f_ok)

        results.append({
            "question": q,
            "ground_truth": gt,
            "flat_rag_answer": f_answer,
            "graph_rag_answer": g_answer,
            "flat_correct": f_ok,
            "graph_correct": g_ok,
            "graph_rag_time_ms": round(g_ms, 3),
            "flat_rag_time_ms": round(f_ms, 3),
        })

    n = len(BENCHMARK_QUESTIONS)

    # --- Cost / timing analysis ---
    from src.pipeline import get_timing
    timing = get_timing()
    token_usage = get_token_usage()

    cost_analysis = {
        "indexing": {
            "extraction_seconds": timing.get("extraction_seconds", 0),
            "graph_build_seconds": timing.get("graph_build_seconds", 0),
            "total_indexing_seconds": timing.get("total_indexing_seconds", 0),
            "used_openai_for_extraction": timing.get("use_openai", False),
        },
        "token_usage_openai": token_usage,
        "query_performance": {
            "graph_rag_total_ms": round(graph_total_ms, 2),
            "graph_rag_avg_ms": round(graph_total_ms / n, 2),
            "flat_rag_total_ms": round(flat_total_ms, 2),
            "flat_rag_avg_ms": round(flat_total_ms / n, 2),
        },
    }

    report = {
        "total_questions": n,
        "flat_rag_accuracy": round(flat_correct / n, 4),
        "graph_rag_accuracy": round(graph_correct / n, 4),
        "cost_analysis": cost_analysis,
        "results": results,
    }
    with open("outputs/report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report
