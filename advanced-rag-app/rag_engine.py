import json
import faiss
import numpy as np
from openai import OpenAI
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer


class AdvancedRAG:
    def __init__(
        self,
        embed_model: str = "all-MiniLM-L6-v2",
        rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        # 1. Bi-Encoder for fast Vector Search
        self.embedder = SentenceTransformer(embed_model)
        # 2. Cross-Encoder for accurate Re-Ranking
        self.reranker = CrossEncoder(rerank_model)

        self.chunks = []
        self.faiss_index = None
        self.bm25 = None

    def extract_text(self, uploaded_file) -> str:
        if uploaded_file.name.endswith(".pdf"):
            reader = PdfReader(uploaded_file)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        return uploaded_file.read().decode("utf-8")

    def chunk_text(self, text: str, chunk_size: int = 600, overlap: int = 120) -> list[str]:
        """Word-boundary aware sliding window chunking."""
        words = text.split()
        chunks = []
        step = max(1, (chunk_size - overlap) // 5)
        window = max(10, chunk_size // 5)

        for i in range(0, len(words), step):
            chunk = " ".join(words[i : i + window])
            if chunk:
                chunks.append(chunk)
            if i + window >= len(words):
                break
        self.chunks = chunks
        return chunks

    def build_indexes(self):
        """Dual Index: Dense Vector Index (FAISS) + Sparse Keyword Index (BM25)."""
        if not self.chunks:
            raise ValueError("No chunks to index.")

        # Dense Vector Index
        embeddings = self.embedder.encode(self.chunks, convert_to_numpy=True)
        faiss.normalize_L2(embeddings)
        self.faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
        self.faiss_index.add(embeddings)

        # Sparse Keyword Index (BM25)
        tokenized_chunks = [doc.lower().split() for doc in self.chunks]
        self.bm25 = BM25Okapi(tokenized_chunks)

    def expand_query(self, query: str, api_key: str, model: str) -> list[str]:
        """PRE-RETRIEVAL: Generate 2 alternative search queries."""
        client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key)
        prompt = (
            "Generate 2 short alternative search queries for the user question to improve document retrieval. "
            'Return ONLY a JSON list of strings, e.g. ["query 1", "query 2"].\n\n'
            f"Original Question: {query}"
        )
        try:
            res = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            content = res.choices[0].message.content.strip()
            start, end = content.find("["), content.rfind("]") + 1
            variations = json.loads(content[start:end])
            return [query] + variations[:2]
        except Exception:
            return [query]

    def hybrid_retrieve(self, queries: list[str], candidate_k: int = 8) -> list[int]:
        """RETRIEVAL: Combine FAISS (Semantic) + BM25 (Keyword) via Reciprocal Rank Fusion."""
        rrf_scores = {}
        k_constant = 60

        for q in queries:
            # 1. Vector Search
            q_vec = self.embedder.encode([q], convert_to_numpy=True)
            faiss.normalize_L2(q_vec)
            _, vec_indices = self.faiss_index.search(q_vec, min(candidate_k, len(self.chunks)))

            for rank, idx in enumerate(vec_indices[0]):
                if idx != -1:
                    rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k_constant + rank + 1)

            # 2. BM25 Keyword Search
            bm25_scores = self.bm25.get_scores(q.lower().split())
            bm25_top = np.argsort(bm25_scores)[::-1][:candidate_k]

            for rank, idx in enumerate(bm25_top):
                if bm25_scores[idx] > 0:
                    rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k_constant + rank + 1)

        sorted_indices = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        return sorted_indices[:candidate_k]

    def rerank(self, query: str, candidate_indices: list[int], final_top_k: int = 3) -> list[dict]:
        """POST-RETRIEVAL: Cross-Encoder scores (query, chunk) pairs for high precision."""
        if not candidate_indices:
            return []

        pairs = [(query, self.chunks[idx]) for idx in candidate_indices]
        rerank_scores = self.reranker.predict(pairs)

        scored_results = [
            {
                "chunk_id": int(idx) + 1,
                "rerank_score": float(score),
                "text": self.chunks[idx],
            }
            for idx, score in zip(candidate_indices, rerank_scores)
        ]

        scored_results.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored_results[:final_top_k]

    def generate_answer(
        self, query: str, reranked_chunks: list[dict], api_key: str, model: str
    ) -> tuple[str, str]:
        """Grounded Generation with Citations."""
        context_block = "\n\n".join(
            [
                f"[Chunk {item['chunk_id']} | Relevance: {item['rerank_score']:.2f}]:\n{item['text']}"
                for item in reranked_chunks
            ]
        )

        system_prompt = (
            "You are an Advanced RAG assistant. Answer the user's question strictly using the re-ranked context below. "
            "Always cite sources like [Chunk 1]. If the answer is missing from the context, "
            "say 'Mujhy is document mein iska jawab nahi mila.'"
        )
        user_prompt = f"Context:\n{context_block}\n\nQuestion: {query}"

        client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content, user_prompt