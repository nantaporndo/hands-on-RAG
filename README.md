# PDF RAG: scratch vs LangChain vs LlamaIndex

Chat with and summarize PDFs using local Ollama models. The same pipeline is built three ways
and compared behind one Gradio UI and one eval script.

## Layout

```
├── data/
│   ├── sample.pdf          # test document
│   └── questions.json      # eval questions (answerable + should-refuse)
├── src/pdfrag/
│   ├── common.py           # shared config, prompts, Answer/Source types, RAGBackend protocol
│   ├── rag_scratch.py      # Block 1: numpy + ollama, no framework
│   ├── lc_backend.py       # Block 2: LangChain + Chroma
│   ├── app.py              # Block 3: Gradio UI, backend picked from a dropdown
│   ├── li_backend.py       # Block 4: LlamaIndex
│   └── eval.py             # Block 5: run all backends on questions.json -> results.md
└── tests/
    └── test_smoke.py       # fake models, no Ollama needed
```

All backends read models, chunk size, top-k and prompts from `common.py`, so comparisons are fair.

## Setup

```bash
uv sync
ollama pull granite3.3:8b       # or granite3.3:2b without a GPU (change LLM_MODEL in common.py)
ollama pull nomic-embed-text
```

## Run

Run everything from the project root.

```bash
uv run python -m pdfrag.rag_scratch data/sample.pdf "What is this document about?"
uv run python -m pdfrag.app                      # http://127.0.0.1:7860
uv run python -m pdfrag.eval data/sample.pdf     # writes results.md
uv run python tests/test_smoke.py data/sample.pdf
```
