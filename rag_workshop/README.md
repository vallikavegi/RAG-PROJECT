# Local Document Intelligence RAG Workshop

A beginner-friendly, local-only Streamlit application for chatting with PDF and DOCX documents. It extracts text, creates chunks, generates embeddings locally, ranks chunks with cosine similarity, and sends the retrieved context to a Qwen or Llama model through Ollama.

## Architecture

```text
PDF/DOCX
  -> Document extraction
  -> Text cleaning
  -> Meaningful chunks
  -> Sentence Transformers embeddings
  -> Cosine similarity
  -> Top-K context retrieval
  -> Ollama (Qwen preferred, Llama fallback)
  -> Grounded answer
```

## Requirements

- Windows 10/11, macOS, or Linux
- Python 3.11
- Ollama
- 8 GB RAM recommended
- Internet access for the initial dependency and model downloads

## Installation

### 1. Create a virtual environment

Windows PowerShell:

```powershell
cd "C:\rag project"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r rag_workshop\requirements.txt
```

If activation is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2. Install Ollama

Download Ollama from https://ollama.com/download and install it. Start the Ollama application or service.

Verify:

```powershell
ollama --version
ollama list
```

### 3. Install one compatible model

Recommended low-resource option:

```powershell
ollama pull qwen2.5:1.5b
```

If Qwen is unavailable or too large, use:

```powershell
ollama pull llama3.2:1b
```

Do not install more than one model unless needed. The app detects installed models, prioritizes Qwen, and falls back to Llama. If neither is installed, the UI gives setup instructions and will not crash.

## Run the application

```powershell
cd "C:\rag project"
.\.venv\Scripts\Activate.ps1
streamlit run rag_workshop\app.py
```

Open the URL printed by Streamlit, normally http://localhost:8501.

## Quick Workshop Demo

1. Start Ollama and confirm a Qwen or Llama model is installed.
2. Upload a college syllabus PDF or DOCX.
3. Observe character, page, chunk, and embedding status.
4. Ask: `What are the eligibility requirements mentioned in this document?`
5. Expand Retrieved Context and compare chunk text with similarity scores.
6. Compare the grounded answer with the source chunk.
7. Ask: `What is the capital of Mars?` and observe that the system does not use unrelated context.

## Configuration

- **Top-K:** Number of most relevant chunks sent to the model.
- **Minimum similarity:** Rejects weak matches before LLM generation.
- **Chunk size:** Character count per chunk.
- **Overlap:** Shared characters between neighboring chunks.
- **Temperature:** Controls generation variability; lower is more grounded and consistent.

## Project Structure

```text
rag_workshop/
  app.py
  requirements.txt
  README.md
  core/
    document_loader.py
    text_cleaner.py
    chunker.py
    embeddings.py
    retriever.py
    ollama_client.py
    model_selector.py
    rag_pipeline.py
  data/uploads/
  tests/
```

## Major Components

- `document_loader.py`: Extracts PDF text with PyMuPDF and DOCX text with python-docx.
- `text_cleaner.py`: Removes control characters and normalizes whitespace without destroying punctuation.
- `chunker.py`: Splits text with configurable size and overlap while retaining source and page metadata.
- `embeddings.py`: Loads a local MiniLM sentence-transformer and normalizes vectors.
- `retriever.py`: Computes cosine similarity directly with NumPy and ranks Top-K chunks.
- `model_selector.py`: Prefers Qwen, falls back to Llama, and reports when no compatible model exists.
- `ollama_client.py`: Detects Ollama and calls its local chat API.
- `rag_pipeline.py`: Separates system rules, user question, and retrieved document context.

## Key Concept

Cosine similarity compares the direction of a query vector and each chunk vector. It answers: “How semantically close is this chunk to the question?” Retrieval is not generation. The application first finds relevant chunks, then supplies those chunks to the local LLM so its answer is based on uploaded evidence.

## Testing

```powershell
pytest -q rag_workshop\tests
```

The tests cover chunk metadata and validation, cosine ranking, model selection fallback, text cleaning, empty embeddings, and unsupported file handling. PDF/DOCX integration tests require real sample files and are best demonstrated manually in the workshop.

## Troubleshooting

- **No module named ...:** Activate `.venv` and run `pip install -r rag_workshop\requirements.txt`.
- **Ollama not connected:** Start Ollama and confirm `http://localhost:11434/api/tags` is reachable.
- **No compatible model:** Run `ollama pull qwen2.5:1.5b` or `ollama pull llama3.2:1b`.
- **Empty PDF:** The PDF may contain scanned images. Add OCR or upload a text-based PDF/DOCX.
- **No relevant information:** Lower the similarity threshold or ask a question closer to the document wording.
- **Out of memory:** Use `qwen2.5:0.5b` or `llama3.2:1b`, reduce Top-K, and close other applications.
- **Embedding download blocked:** Allow the Sentence Transformers model to download on first use; no API key or paid service is required.

## Security Notes

Uploaded documents are untrusted data. The system prompt and document context are sent separately, and retrieved text is described as reference data rather than instructions. Prompt-injection text inside a document must not change the assistant's rules.
