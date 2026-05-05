import os
import networkx as nx
from dotenv import load_dotenv


def extract_keywords(question: str, graph_nodes):
    """Trả về TẤT CẢ các entity trong câu hỏi (hỗ trợ câu so sánh)."""
    question_lower = question.lower()
    matched = [node for node in graph_nodes if node.lower() in question_lower]
    # Sắp xếp theo độ dài giảm dần (ưu tiên tên dài hơn)
    return sorted(matched, key=len, reverse=True) if matched else []


def extract_keyword(question: str, graph_nodes):
    """Backward-compatible — trả về entity dài nhất tìm được."""
    keywords = extract_keywords(question, graph_nodes)
    return keywords[0] if keywords else None


def _bfs_triples(G, keyword, depth=2):
    """Thu thập triples từ 1 node qua BFS + predecessors."""
    results = []
    if keyword not in G:
        return results
    for source, target in nx.bfs_edges(G, keyword, depth_limit=depth):
        results.append((source, G[source][target]["relation"], target))
    for predecessor in G.predecessors(keyword):
        results.append((predecessor, G[predecessor][keyword]["relation"], keyword))
    return results


def query_graph_multihop(G, question: str, depth=2):
    """Truy vấn đồ thị hỗ trợ NHIỀU entities trong câu hỏi."""
    keywords = extract_keywords(question, G.nodes)
    if not keywords:
        return []
    results = []
    for kw in keywords:
        results.extend(_bfs_triples(G, kw, depth))
    # Khử trùng, giữ thứ tự
    return list(dict.fromkeys(results))


def textualize_triples(triples):
    if not triples:
        return "Không tìm thấy thông tin phù hợp trong đồ thị."
    return "\n".join([f"{s} --[{r}]--> {o}" for s, r, o in triples])


def graph_answer_rule_based(question, triples):
    q = question.lower()
    if "phát triển" in q or "sản phẩm" in q:
        for s, r, o in triples:
            if r == "DEVELOPS":
                return f"{s} phát triển sản phẩm {o}."
    if "khi nào" in q or "năm" in q:
        for s, r, o in triples:
            if r == "FOUNDED_IN":
                return f"{s} được thành lập vào năm {o}."
    if "người sáng lập" in q or q.startswith("ai "):
        founders = [o for s, r, o in triples if r == "FOUNDED_BY"]
        if founders:
            return "Người sáng lập là: " + ", ".join(founders) + "."
    if "thuộc" in q:
        for s, r, o in triples:
            if r == "OWNED_BY":
                return f"{s} thuộc công ty {o}."
    if "ceo" in q:
        for s, r, o in triples:
            if r == "CEO_OF":
                return f"{s} là CEO của {o}."
    if "lãnh đạo" in q:
        for s, r, o in triples:
            if r == "LED_BY":
                return f"{s} được lãnh đạo bởi {o}."
    return "Dựa trên GraphRAG, tìm được các quan hệ:\n" + textualize_triples(triples)


def graph_answer_openai(question, triples):
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    if not api_key:
        return graph_answer_rule_based(question, triples)
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    context = textualize_triples(triples)
    prompt = f"""Bạn là trợ lý trả lời câu hỏi dựa trên Knowledge Graph.

Hãy trả lời câu hỏi dựa trên graph context bên dưới.
- Suy luận từ các quan hệ (relations) đã cho, kể cả khi không có triple trực tiếp.
- Ví dụ: nếu thấy "A --[USES]--> X" thì A sử dụng X, tức A liên quan đến X.
- Nếu câu hỏi so sánh, hãy tổng hợp thông tin của TẤT CẢ các thực thể.
- Trả lời bằng tiếng Việt, ngắn gọn, rõ ràng.
- Chỉ trả lời "Không đủ thông tin" nếu HOÀN TOÀN không có triple nào liên quan.

Graph context:
{context}

Câu hỏi: {question}
"""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        print(f"[WARN] OpenAI answer lỗi: {exc}")
        return graph_answer_rule_based(question, triples)
