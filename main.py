from src.pipeline import run_indexing, ask_question


def main():
    G, triples, corpus = run_indexing()
    print("======================================")
    print("DAY 19 - GRAPH RAG SYSTEM")
    print("======================================")
    print(f"Loaded triples: {len(triples)}")
    print("Graph image saved at: outputs/graph.png")
    print("Gõ exit để thoát.")
    while True:
        question = input("\nNhập câu hỏi: ").strip()
        if question.lower() in ["exit", "quit", "q"]:
            break
        result = ask_question(G, question, use_openai_answer=True)
        print("\n--- Graph Context ---")
        print(result["context"])
        print("\n--- Answer ---")
        print(result["answer"])


if __name__ == "__main__":
    main()
