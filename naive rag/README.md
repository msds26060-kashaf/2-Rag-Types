# Naive RAG Studio

A clean, end-to-end Naive Retrieval-Augmented Generation (RAG) web application built with Python, Streamlit, FAISS, Sentence-Transformers, and Groq LLM API.

## Architecture Overview

This application implements the standard Naive RAG pipeline:
1. Document Ingestion: Extracts raw text from uploaded PDF, TXT, or Markdown files.
2. Fixed-Size Chunking: Splits text into overlapping sliding-window segments to preserve boundary context.
3. Dense Vector Indexing: Encodes text chunks into L2-normalized embeddings using Sentence-Transformers and stores them in a FAISS inner-product index.
4. Top-K Semantic Retrieval: Embeds user queries and retrieves the top-K most similar chunks via cosine similarity.
5. Grounded Generation: Augments the system prompt with retrieved context and generates cited answers via Groq LLM.

## Tech Stack

- User Interface: Streamlit
- LLM Provider: Groq API (OpenAI-compatible client)
- Embedding Model: Sentence-Transformers (all-MiniLM-L6-v2)
- Vector Database: FAISS (faiss-cpu)
- Document Parsing: pypdf

## Project Structure

- app.py: Streamlit web interface for document upload, parameter tuning, chunk inspection, and chat
- rag_engine.py: Backend engine for text extraction, chunking, vector indexing, retrieval, and LLM generation
- .env: Environment file for API credentials (excluded via .gitignore)
- .gitignore: Prevents sensitive keys and virtual environments from being committed

## Installation and Setup

1. Clone the repository:
   git clone https://github.com/YOUR-USERNAME/naive-rag-studio.git
   cd naive-rag-studio

2. Create and activate a virtual environment:
   python -m venv venv
   venv\Scripts\activate

3. Install required packages:
   pip install streamlit sentence-transformers faiss-cpu pypdf openai python-dotenv numpy

4. Configure environment variables:
   Create a .env file in the project root and add your Groq API key:
   GROQ_API_KEY=your_groq_api_key_here

5. Launch the application:
   streamlit run app.py