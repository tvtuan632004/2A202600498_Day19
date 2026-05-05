# Day19 GraphRAG với Tech Company Corpus

## 1. Cài đặt
```bash
pip install -r requirements.txt
```

## 2. Cấu hình OpenAI API
Copy `.env.example` thành `.env`:
```bash
copy .env.example .env
```
Sau đó sửa file `.env`:
```env
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4o-mini
USE_OPENAI=true
```

Nếu không có API key, project vẫn chạy fallback bằng rule-based.

## 3. Chạy hỏi đáp
```bash
python main.py
```

Câu hỏi mẫu:
- OpenAI được thành lập khi nào?
- Ai là người sáng lập OpenAI?
- Google thuộc công ty nào?
- Tesla được lãnh đạo bởi ai?
- Elon Musk là CEO của công ty nào?

## 4. Chạy đánh giá Flat RAG vs GraphRAG
```bash
python eval.py
```

Output:
- `outputs/graph.png`
- `outputs/report.json`
- `data/triples.json`

## 5. Pipeline
Raw Corpus -> Entity/Relation Extraction -> Triples -> Knowledge Graph -> Multi-hop Query -> Answer
