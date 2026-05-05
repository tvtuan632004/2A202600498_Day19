import json
import os
import re
from typing import List, Tuple

from dotenv import load_dotenv

Triple = Tuple[str, str, str]

# --- Token usage tracking ---
_token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def get_token_usage():
    return _token_usage.copy()


def reset_token_usage():
    global _token_usage
    _token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def extract_triples_rule_based(text: str) -> List[Triple]:
    triples: List[Triple] = []
    rules = [
        (r"OpenAI được thành lập bởi Sam Altman và Elon Musk vào năm 2015", [("OpenAI", "FOUNDED_BY", "Sam Altman"), ("OpenAI", "FOUNDED_BY", "Elon Musk"), ("OpenAI", "FOUNDED_IN", "2015")]),
        (r"OpenAI phát triển ChatGPT", [("OpenAI", "DEVELOPS", "ChatGPT")]),
        (r"ChatGPT là một sản phẩm AI hội thoại", [("ChatGPT", "IS_A", "AI hội thoại")]),
        (r"Google được thành lập bởi Larry Page và Sergey Brin", [("Google", "FOUNDED_BY", "Larry Page"), ("Google", "FOUNDED_BY", "Sergey Brin")]),
        (r"Google thuộc công ty Alphabet", [("Google", "OWNED_BY", "Alphabet")]),
        (r"Tesla được lãnh đạo bởi Elon Musk", [("Tesla", "LED_BY", "Elon Musk")]),
        (r"Elon Musk cũng là CEO của SpaceX", [("Elon Musk", "CEO_OF", "SpaceX")]),
        (r"Microsoft đầu tư vào OpenAI", [("Microsoft", "INVESTS_IN", "OpenAI")]),
        (r"Neo4j là cơ sở dữ liệu đồ thị", [("Neo4j", "IS_A", "Graph Database")]),
        (r"NetworkX là thư viện Python dùng để xử lý đồ thị", [("NetworkX", "IS_A", "Python Graph Library")]),
        (r"GraphRAG sử dụng đồ thị tri thức để truy vấn thông tin nhiều bước", [("GraphRAG", "USES", "Knowledge Graph"), ("GraphRAG", "SUPPORTS", "Multi-hop Querying")]),
        (r"Flat RAG sử dụng tìm kiếm vector trên văn bản", [("Flat RAG", "USES", "Vector Search")]),
        (r"NodeRAG là framework mã nguồn mở giúp xây dựng GraphRAG bằng NetworkX", [("NodeRAG", "IS_A", "Open Source Framework"), ("NodeRAG", "BUILT_ON", "NetworkX"), ("NodeRAG", "SUPPORTS", "GraphRAG")]),
    ]
    for pattern, extracted in rules:
        if re.search(pattern, text, re.IGNORECASE):
            triples.extend(extracted)
    return deduplicate_triples(triples)


def extract_triples_openai(text: str) -> List[Triple]:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    if not api_key:
        print("[WARN] Không thấy OPENAI_API_KEY, chuyển sang rule-based extraction.")
        return extract_triples_rule_based(text)

    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    prompt = f"""
Bạn là hệ thống Entity/Relation Extraction.
Hãy trích xuất knowledge graph triples từ văn bản dưới đây.
Chỉ trả về JSON array, không markdown.
Mỗi phần tử có dạng: {{"subject":"...", "relation":"...", "object":"..."}}
Relation viết IN_UPPER_SNAKE_CASE, ví dụ FOUNDED_BY, FOUNDED_IN, OWNED_BY.

Văn bản:
{text}
"""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        content = response.choices[0].message.content.strip()
        # Track token usage for cost analysis
        if response.usage:
            _token_usage["prompt_tokens"] += response.usage.prompt_tokens
            _token_usage["completion_tokens"] += response.usage.completion_tokens
            _token_usage["total_tokens"] += response.usage.total_tokens
        data = json.loads(content)
        triples = [(x["subject"], x["relation"], x["object"]) for x in data]
        return deduplicate_triples(triples)
    except Exception as exc:
        print(f"[WARN] OpenAI extraction lỗi: {exc}")
        print("[WARN] Chuyển sang rule-based extraction.")
        return extract_triples_rule_based(text)


def deduplicate_triples(triples: List[Triple]) -> List[Triple]:
    seen = set()
    result = []
    for s, r, o in triples:
        item = (str(s).strip(), str(r).strip(), str(o).strip())
        if item not in seen and all(item):
            seen.add(item)
            result.append(item)
    return result


def save_triples(triples: List[Triple], path="data/triples.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(triples, f, ensure_ascii=False, indent=2)


def load_triples(path="data/triples.json") -> List[Triple]:
    with open(path, "r", encoding="utf-8") as f:
        return [tuple(x) for x in json.load(f)]
