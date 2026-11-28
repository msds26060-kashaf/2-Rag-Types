import os
from dotenv import load_dotenv
from openai import OpenAI
from rag_engine import AdvancedRAG
import streamlit as st

load_dotenv()

st.set_page_config(page_title="Advanced RAG Studio", layout="wide")

st.title("Advanced RAG Studio")
st.caption("Multi-Query Expansion | FAISS + BM25 Hybrid Search | Cross-Encoder Re-Ranking | Groq LLM")

if "rag" not in st.session_state:
    st.session_state.rag = AdvancedRAG()
if "indexed" not in st.session_state:
    st.session_state.indexed = False
if "messages" not in st.session_state:
    st.session_state.messages = []


@st.cache_data(ttl=300)
def get_groq_models(key: str) -> list[str]:
    client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=key)
    models = client.models.list()
    ignore = ("whisper", "guard", "tts", "safeguard")
    return sorted([m.id for m in models.data if not any(w in m.id.lower() for w in ignore)])


# --- SIDEBAR ---
with st.sidebar:
    st.header("1. Groq Configuration")
    env_key = os.getenv("GROQ_API_KEY", "")
    api_key = st.text_input("Groq API Key", value=env_key, type="password").strip()

    if api_key:
        try:
            available_models = get_groq_models(api_key)
            default_idx = next((i for i, m in enumerate(available_models) if "llama" in m.lower()), 0)
            model_name = st.selectbox("Groq LLM Model", available_models, index=default_idx)
        except Exception as e:
            st.error(f"Authentication or Network Error: {e}")
            model_name = None
    else:
        st.info("Configure GROQ_API_KEY in your .env file or enter it above.")
        model_name = None

    st.divider()
    st.header("2. Retrieval Pipeline")
    use_query_expansion = st.toggle("Enable Multi-Query Expansion", value=True)
    candidate_k = st.slider("Hybrid Search Candidates (FAISS + BM25)", 4, 15, 8)
    final_top_k = st.slider("Final Re-Ranked Chunks to LLM", 1, 6, 3)

    st.divider()
    st.header("3. Document Ingestion")
    uploaded_file = st.file_uploader("Upload Document (PDF, TXT, MD)", type=["pdf", "txt", "md"])
    chunk_size = st.slider("Chunk Size (characters)", 300, 1500, 600, step=50)
    overlap = st.slider("Chunk Overlap (characters)", 50, 400, 120, step=25)

    if st.button("Build Hybrid Indexes", type="primary", use_container_width=True):
        if not uploaded_file:
            st.error("Please upload a valid document before building indexes.")
        else:
            with st.spinner("Generating FAISS vector and BM25 lexical indexes..."):
                raw_text = st.session_state.rag.extract_text(uploaded_file)
                st.session_state.rag.chunk_text(raw_text, chunk_size=chunk_size, overlap=overlap)
                st.session_state.rag.build_indexes()
                st.session_state.indexed = True
                st.session_state.messages = []
            st.success(f"Indexing complete. {len(st.session_state.rag.chunks)} chunks indexed.")


# --- MAIN AREA ---
tab_chat, tab_chunks = st.tabs(["Query Assistant", "Indexed Chunks"])

with tab_chunks:
    if not st.session_state.indexed:
        st.info("Upload a document and click 'Build Hybrid Indexes' in the sidebar to inspect chunks.")
    else:
        st.subheader(f"Total Indexed Chunks: {len(st.session_state.rag.chunks)}")
        for idx, chunk in enumerate(st.session_state.rag.chunks):
            with st.expander(f"Chunk #{idx + 1} ({len(chunk)} characters)"):
                st.write(chunk)

with tab_chat:
    if not st.session_state.indexed:
        st.info("Upload and index a document from the left sidebar to begin querying.")
    else:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if "trace" in msg:
                    with st.expander("Pipeline Execution Trace"):
                        st.subheader("1. Search Queries Executed")
                        for q in msg["trace"]["queries"]:
                            st.code(q, language="text")
                        st.subheader("2. Cross-Encoder Re-Ranked Chunks")
                        for r in msg["trace"]["reranked"]:
                            st.text(f"[Chunk {r['chunk_id']}] — Relevance Score: {r['rerank_score']:.3f}")
                            st.caption(r["text"])

        if query := st.chat_input("Enter your question regarding the indexed document..."):
            if not api_key or not model_name:
                st.warning("Please verify your Groq API key and select a valid LLM model.")
                st.stop()

            st.session_state.messages.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):
                try:
                    with st.spinner("Executing query expansion, hybrid retrieval, and cross-encoder re-ranking..."):
                        queries = (
                            st.session_state.rag.expand_query(query, api_key, model_name)
                            if use_query_expansion
                            else [query]
                        )
                        candidates = st.session_state.rag.hybrid_retrieve(queries, candidate_k=candidate_k)
                        reranked = st.session_state.rag.rerank(query, candidates, final_top_k=final_top_k)
                        answer, full_prompt = st.session_state.rag.generate_answer(
                            query, reranked, api_key=api_key, model=model_name
                        )

                    st.markdown(answer)
                    trace_data = {"queries": queries, "reranked": reranked}

                    with st.expander("Pipeline Execution Trace"):
                        st.subheader("1. Search Queries Executed")
                        for q in queries:
                            st.code(q, language="text")
                        st.subheader("2. Cross-Encoder Re-Ranked Chunks")
                        for r in reranked:
                            st.text(f"[Chunk {r['chunk_id']}] — Relevance Score: {r['rerank_score']:.3f}")
                            st.caption(r["text"])
                        st.divider()
                        st.subheader("3. Augmented System and User Prompt")
                        st.code(full_prompt, language="text")

                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "trace": trace_data}
                    )
                except Exception as e:
                    st.error(f"Pipeline Execution Error: {e}")