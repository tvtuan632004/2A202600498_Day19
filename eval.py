import json
from src.pipeline import run_indexing
from src.m4_eval import run_evaluation

G, triples, corpus = run_indexing()
report = run_evaluation(G, corpus)

# Print summary (safe for Windows console)
print("=" * 50)
print("EVALUATION COMPLETE")
print("=" * 50)
print(f"Total questions: {report['total_questions']}")
print(f"Flat RAG Accuracy:  {report['flat_rag_accuracy']:.2%}")
print(f"GraphRAG Accuracy:  {report['graph_rag_accuracy']:.2%}")

cost = report["cost_analysis"]
print(f"\n--- Cost Analysis ---")
print(f"Extraction time:    {cost['indexing']['extraction_seconds']}s")
print(f"Graph build time:   {cost['indexing']['graph_build_seconds']}s")
print(f"Total indexing:     {cost['indexing']['total_indexing_seconds']}s")
print(f"OpenAI tokens used: {cost['token_usage_openai']['total_tokens']}")
print(f"GraphRAG avg query: {cost['query_performance']['graph_rag_avg_ms']:.2f}ms")
print(f"Flat RAG avg query: {cost['query_performance']['flat_rag_avg_ms']:.2f}ms")
print(f"\nFull report saved: outputs/report.json")
