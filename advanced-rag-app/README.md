# Advanced RAG Studio

A production-oriented Advanced Retrieval-Augmented Generation (RAG) web application featuring Multi-Query Expansion, Hybrid Search (Dense + Sparse), and Cross-Encoder Re-Ranking.

## Architecture Overview

This system upgrades standard Naive RAG across all three retrieval stages:
1. Pre-Retrieval (Multi-Query Expansion): Uses an LLM to generate alternative query formulations, improving recall on ambiguous or short user questions.
2. Retrieval (Hybrid Search with Reciprocal Rank Fusion): Combines dense semantic vector search (FAISS) with sparse lexical keyword search (BM25) using Reciprocal Rank Fusion (RRF) to capture both conceptual meaning and exact terms.
3. Post-Retrieval (Cross-Encoder Re-Ranking): Scores candidate query-document pairs jointly using a Cross-Encoder model to pass only the highest-precision chunks to the LLM.
4. Grounded Generation with Traceability: Generates cited answers and exposes the full execution trace (expanded queries, re-rank scores, and augmented prompts) in the UI.

## Tech Stack

- User Interface: Streamlit
- LLM Provider: Groq API (OpenAI-compatible client)
- Bi-Encoder Embeddings: Sentence-Transformers (all-MiniLM-L6-v2)
- Cross-Encoder Re-Ranker: Sentence-Transformers (cross-encoder/ms-marco-MiniLM-L-6-v2)
- Hybrid Search Engines: FAISS and Rank-BM25
- Document Parsing: pypdf

## Project Structure

- app.py: Streamlit web interface with pipeline toggles, chunk inspection, and execution trace viewer
- rag_engine.py: Core backend implementing query expansion, FAISS + BM25 hybrid fusion, Cross-Encoder re-ranking, and generation
- .env: Environment file for API credentials (excluded via .gitignore)
- .gitignore: Prevents sensitive keys and virtual environments from being committed

## Installation and Setup

1. Clone the repository:
   git clone https://github.com/YOUR-USERNAME/advanced-rag-studio.git
   cd advanced-rag-studio

2. Create and activate a virtual environment:
   python -m venv venv
   venv\Scripts\activate

3. Install required packages:
   pip install streamlit sentence-transformers faiss-cpu rank_bm25 pypdf openai python-dotenv numpy

4. Configure environment variables:
   Create a .env file in the project root and add your Groq API key:
   GROQ_API_KEY=your_groq_api_key_here

5. Launch the application:
   streamlit run app.py