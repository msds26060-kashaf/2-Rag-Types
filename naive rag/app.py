import os
from dotenv import load_dotenv
from openai import OpenAI
from rag_engine import NaiveRAG
import streamlit as st

load_dotenv()

st.set_page_config(page_title="Naive RAG Studio", layout="wide")

st.title("Naive RAG Studio")
st.caption("Document Ingestion | Fixed-Size Chunking | FAISS Vector Indexing | Top-K Retrieval | Groq LLM")

if "rag" not in st.session_state:
    st.session_state.rag = NaiveRAG()
if "indexed" not in st.session_state:
    st.session_state.indexed = False
if "messages" not in st.session_state:
    st.session_state.messages = []


@st.cache_data(ttl=300)
def get_groq_models(key: str) -> list[str]:
    client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=key)
    models = client.models.list()
    ignore = ("whisper", "guard", "tts", "safeguard")
    valid = [
        m.id
        for m in models.data
        if not any(word in m.id.lower() for word in ignore)
    ]
    return sorted(valid)


# --- SIDEBAR ---
with st.sidebar:
    st.header("1. Groq Configuration")

    env_key = os.getenv("GROQ_API_KEY", "")
    api_key = st.text_input(
        "Groq API Key", value=env_key, type="password", placeholder="gsk_..."
    ).strip()

    if api_key:
        try:
            available_models = get_groq_models(api_key)
            default_idx = next(
                (
                    i
                    for i, m in enumerate(available_models)
                    if "llama" in m.lower()
                ),
                0,
            )
            model_name = st.selectbox(
                "Groq LLM Model",
                available_models,
                index=default_idx,
            )
        except Exception as e:
            st.error(f"Authentication or Network Error: {e}")
            model_name = None
    else:
        st.info("Configure GROQ_API_KEY in your .env file or enter it above.")
        model_name = None

    st.divider()
    st.header("2. Document Ingestion")
    uploaded_file = st.file_uploader(
        "Upload Document (PDF, TXT, MD)", type=["pdf", "txt", "md"]
    )

    chunk_size = st.slider("Chunk Size (characters)", 200, 1500, 500, step=50)
    overlap = st.slider("Chunk Overlap (characters)", 0, 400, 100, step=25)
    top_k = st.slider("Top-K Chunks to Retrieve", 1, 6, 3)

    if st.button(
        "Process and Build Vector Index",
        type="primary",
        use_container_width=True,
    ):
        if not uploaded_file:
            st.error("Please upload a valid document before building the index.")
        else:
            with st.spinner("Chunking text and generating vector embeddings..."):
                raw_text = st.session_state.rag.extract_text(uploaded_file)
                st.session_state.rag.chunk_text(
                    raw_text, chunk_size=chunk_size, overlap=overlap
                )
                st.session_state.rag.build_vector_index()
                st.session_state.indexed = True
                st.session_state.messages = []
            st.success(
                f"Indexing complete. {len(st.session_state.rag.chunks)} chunks indexed."
            )


# --- MAIN AREA ---
tab_chat, tab_chunks = st.tabs(
    ["Query Assistant", "Indexed Chunks"]
)

with tab_chunks:
    if not st.session_state.indexed:
        st.info(
            "Upload a document and click 'Process and Build Vector Index' in the sidebar to inspect chunks."
        )
    else:
        st.subheader(
            f"Total Indexed Chunks: {len(st.session_state.rag.chunks)}"
        )
        for idx, chunk in enumerate(st.session_state.rag.chunks):
            with st.expander(f"Chunk #{idx + 1} ({len(chunk)} characters)"):
                st.write(chunk)

with tab_chat:
    if not st.session_state.indexed:
        st.info(
            "Upload and index a document from the left sidebar to begin querying."
        )
    else:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if "retrieved" in msg:
                    with st.expander("Retrieved Chunks and Augmented Prompt"):
                        for r in msg["retrieved"]:
                            st.text(
                                f"[Chunk {r['chunk_id']}] — Cosine Similarity: {r['score']:.4f}"
                            )
                            st.caption(r["text"])
                        st.code(msg["prompt"], language="text")

        if query := st.chat_input("Enter your question regarding the indexed document..."):
            if not api_key or not model_name:
                st.warning(
                    "Please verify your Groq API key and select a valid LLM model."
                )
                st.stop()

            st.session_state.messages.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):
                try:
                    with st.spinner(
                        "Retrieving relevant chunks and generating response..."
                    ):
                        retrieved = st.session_state.rag.retrieve(
                            query, top_k=top_k
                        )
                        answer, full_prompt = (
                            st.session_state.rag.generate_answer(
                                query,
                                retrieved,
                                api_key=api_key,
                                model=model_name,
                            )
                        )
                    st.markdown(answer)
                    with st.expander(
                        "Retrieved Chunks and Augmented Prompt"
                    ):
                        for r in retrieved:
                            st.text(
                                f"[Chunk {r['chunk_id']}] — Cosine Similarity: {r['score']:.4f}"
                            )
                            st.caption(r["text"])
                        st.divider()
                        st.subheader("Augmented Prompt Sent to LLM")
                        st.code(full_prompt, language="text")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "retrieved": retrieved,
                        "prompt": full_prompt,
                    })
                except Exception as e:
                    st.error(f"Pipeline Execution Error: {e}")