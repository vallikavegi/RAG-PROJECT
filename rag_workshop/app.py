import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.document_loader import DocumentError, load_document
from core.text_cleaner import clean_text
from core.chunker import chunk_document
from core.embeddings import EmbeddingGenerator
from core.retriever import retrieve_top_k
from core.model_selector import select_model, models_to_names
from core.ollama_client import detect_ollama_models, generate_answer
from core.rag_pipeline import SYSTEM_PROMPT, build_context, build_user_prompt

st.set_page_config(page_title="Document Intelligence RAG", page_icon="D", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2rem;}
.status-chip {display:inline-block; padding:.2rem .55rem; border-radius:999px; background:#edf3ef; font-size:.82rem;}
.source-box {border-left:3px solid #2d6a4f; padding:.55rem .8rem; background:#f7f9f8;}
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "index" not in st.session_state:
    st.session_state.index = None

ollama_status = detect_ollama_models()
model_name, model_family = select_model(models_to_names({"models": [{"name": name} for name in ollama_status["models"]]}))

header_left, header_right = st.columns([3, 1])
with header_left:
    st.title("Document Intelligence")
    st.caption("Chat with PDF and DOCX documents using a fully local RAG pipeline")
with header_right:
    connection = "Connected" if ollama_status["connected"] else "Not Connected"
    st.markdown(f"**LLM:** {model_name or 'Not configured'} &nbsp; `{model_family}`")
    st.markdown(f"**Ollama:** `{connection}`")

with st.sidebar:
    st.header("Retrieval Settings")
    top_k = st.slider("Top-K chunks", 1, 10, 4)
    threshold = st.slider("Minimum similarity", 0.0, 1.0, 0.25, 0.01)
    chunk_size = st.slider("Chunk size", 300, 1500, 800, 100)
    overlap = st.slider("Chunk overlap", 0, 400, 100, 25)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)

    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_results = []
        st.rerun()

left, right = st.columns([1, 1.45], gap="large")

with left:
    st.subheader("Document")
    uploaded = st.file_uploader("Upload PDF or DOCX", type=["pdf", "docx"])

    if uploaded:
        upload_dir = PROJECT_ROOT / "data" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        saved_path = upload_dir / uploaded.name
        saved_path.write_bytes(uploaded.getbuffer())

        with st.status("Processing document...", expanded=True) as status:
            try:
                document = load_document(saved_path)
                cleaned_pages = []
                for page in document["pages"]:
                    cleaned_pages.append({
                        "page_number": page["page_number"],
                        "text": clean_text(page["text"]),
                    })
                document["pages"] = cleaned_pages
                document["character_count"] = sum(len(page["text"] ) for page in cleaned_pages)

                chunks = chunk_document(document, chunk_size=chunk_size, overlap=overlap)
                if not chunks:
                    raise DocumentError("No usable chunks could be created.")

                st.write("Generating local embeddings...")
                embedding_generator = EmbeddingGenerator()
                vectors = embedding_generator.embed([chunk["text"] for chunk in chunks])

                st.session_state.index = {
                    "document": document,
                    "chunks": chunks,
                    "vectors": vectors,
                    "embedding_model": embedding_generator.model_name,
                }
                status.update(label="Document indexed", state="complete")
            except Exception as exc:
                st.session_state.index = None
                status.update(label="Processing failed", state="error")
                st.error(str(exc))

    if st.session_state.index:
        index = st.session_state.index
        document = index["document"]
        st.success("Indexed")
        st.write(f"**File:** {document['filename']}")
        st.write(f"**Characters:** {document['character_count']:,}")
        st.write(f"**Chunks:** {len(index['chunks'])}")
        st.write(f"**Pages:** {document['page_count']}")
        st.caption(f"Embeddings: {index['embedding_model']}")
    else:
        st.info("Upload a document to begin.")

with right:
    st.subheader("Chat")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a question about the document")
    if question:
        if not st.session_state.index:
            st.session_state.messages.append({"role": "assistant", "content": "Please upload and index a PDF or DOCX first."})
        elif not ollama_status["connected"]:
            st.session_state.messages.append({"role": "assistant", "content": f"Ollama is unavailable: {ollama_status['error']} Start Ollama, then refresh this page."})
        elif not model_name:
            st.session_state.messages.append({"role": "assistant", "content": "No compatible model is installed. Run `ollama pull qwen2.5:1.5b` or `ollama pull llama3.2:1b`."})
        else:
            st.session_state.messages.append({"role": "user", "content": question})
            index = st.session_state.index

            try:
                embedding_generator = EmbeddingGenerator(index["embedding_model"])
                query_vector = embedding_generator.embed([clean_text(question)])[0]
                results = retrieve_top_k(
                    query_vector,
                    index["vectors"],
                    index["chunks"],
                    top_k=top_k,
                    threshold=threshold,
                )

                if not results:
                    answer = "No relevant information was found in the uploaded document. Try asking a question related to the document."
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    st.session_state.last_results = []
                else:
                    context = build_context(results)
                    user_prompt = build_user_prompt(question, context)
                    answer = generate_answer(model_name, SYSTEM_PROMPT, user_prompt, temperature=temperature)
                    st.session_state.messages.append({"role": "assistant", "content": answer or "The model returned an empty response."})
                    st.session_state.last_results = results
            except Exception as exc:
                st.session_state.messages.append({"role": "assistant", "content": f"The question could not be processed: {exc}"})
                st.session_state.last_results = []

        st.rerun()

st.divider()
st.subheader("Retrieved Context")
if st.session_state.get("last_results"):
    for result in st.session_state.last_results:
        page = f" - Page {result['page_number']}" if result.get("page_number") is not None else ""
        with st.expander(f"{result['chunk_id']} | {result['source']}{page} | Score: {result['score']:.3f}"):
            st.write(result["text"])
else:
    st.caption("Relevant chunks will appear here after a question is asked.")
