import faiss
import numpy as np
from openai import OpenAI
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


class NaiveRAG:

    def __init__(self, embed_model_name: str = "all-MiniLM-L6-v2"):
        # Local embedding model (downloads once, runs offline on your PC)
        self.embedder = SentenceTransformer(embed_model_name)
        self.chunks = []
        self.index = None

    def extract_text(self, uploaded_file) -> str:
        """Extract raw text from PDF or TXT/MD file."""
        if uploaded_file.name.endswith(".pdf"):
            reader = PdfReader(uploaded_file)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        return uploaded_file.read().decode("utf-8")

    def chunk_text(
        self, text: str, chunk_size: int = 500, overlap: int = 100
    ) -> list[str]:
        """Step 1: Fixed-size sliding window chunking."""
        text = " ".join(text.split())  # Normalize extra spaces/newlines
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start += chunk_size - overlap
        self.chunks = chunks
        return chunks

    def build_vector_index(self):
        """Step 2: Generate normalized embeddings and store in FAISS."""
        if not self.chunks:
            raise ValueError("No chunks available to index.")

        embeddings = self.embedder.encode(self.chunks, convert_to_numpy=True)
        # Normalize vectors so Inner Product (IndexFlatIP) equals Cosine Similarity
        faiss.normalize_L2(embeddings)

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Step 3: Embed query and retrieve Top-K most similar chunks."""
        if self.index is None:
            raise ValueError("Vector index is not built yet.")

        query_vec = self.embedder.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_vec)

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx != -1:
                results.append({
                    "rank": rank + 1,
                    "chunk_id": int(idx) + 1,
                    "score": float(score),
                    "text": self.chunks[idx],
                })
        return results

    def generate_answer(
        self,
        query: str,
        retrieved_chunks: list[dict],
        api_key: str,
        model: str = "llama-3.3-70b-versatile",
    ) -> tuple[str, str]:
        """Step 4: Augment prompt with retrieved context and call Groq LLM."""
        context_block = "\n\n".join([
            f"[Chunk {item['chunk_id']} | Score: {item['score']:.3f}]:\n{item['text']}"
            for item in retrieved_chunks
        ])

        system_prompt = (
            "You are a precise RAG assistant. Answer the user's question ONLY using the provided context. "
            "Cite chunk numbers like [Chunk 1]. If the answer is not in the context, "
            "say 'Mujhy is document mein iska jawab nahi mila.'"
        )

        user_prompt = f"Context:\n{context_block}\n\nQuestion: {query}"

        # Connects to Groq's fast OpenAI-compatible endpoint
        client = OpenAI(
            base_url="https://api.groq.com/openai/v1", api_key=api_key.strip()
        )
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content, user_prompt