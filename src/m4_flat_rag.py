"""Flat RAG baseline sử dụng FAISS + TF-IDF vector search."""

import numpy as np
import faiss
from sklearn.feature_extraction.text import TfidfVectorizer


class FlatRAGIndex:
    """Xây dựng FAISS index từ corpus để tìm kiếm vector."""

    def __init__(self, corpus: str):
        self.sentences = [s.strip() + "." for s in corpus.split(".") if s.strip()]
        self.vectorizer = TfidfVectorizer()
        tfidf_matrix = self.vectorizer.fit_transform(self.sentences).toarray().astype("float32")
        faiss.normalize_L2(tfidf_matrix)
        dim = tfidf_matrix.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # Inner Product ~ cosine similarity
        self.index.add(tfidf_matrix)

    def search(self, question: str, top_k: int = 1) -> str:
        q_vec = self.vectorizer.transform([question]).toarray().astype("float32")
        faiss.normalize_L2(q_vec)
        D, I = self.index.search(q_vec, top_k)
        if len(I[0]) > 0 and D[0][0] > 0:
            return self.sentences[I[0][0]]
        return "Flat RAG không tìm thấy thông tin phù hợp."


def flat_rag_search(question: str, corpus: str) -> str:
    """Backward-compatible wrapper — builds index on each call."""
    idx = FlatRAGIndex(corpus)
    return idx.search(question)
