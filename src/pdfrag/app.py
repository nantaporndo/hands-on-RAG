"""Block 3 — Gradio UI (course Module 2). One UI, swap backend from a dropdown.

Docs: https://www.gradio.app/guides/blocks-and-event-listeners
Run:  uv run python -m pdfrag.app   ->  http://127.0.0.1:7860
"""
import time

import gradio as gr

from pdfrag.lc_backend import LangChainRAG
from pdfrag.li_backend import LlamaIndexRAG
from pdfrag.rag_scratch import ScratchRAG

BACKENDS = {"scratch": ScratchRAG, "langchain": LangChainRAG, "llamaindex": LlamaIndexRAG}
active = {}  # {"rag": <backend instance>} — fine for a single local user


def on_build(files, backend_name):
    # TODO 3.1
    #   - no files -> return a warning string
    #   - instantiate BACKENDS[backend_name] HERE (not at import time — why?)
    #   - rag.build(paths): gr.File gives you file paths (str) by default
    #   - store in active["rag"], return a status like "✅ langchain: 42 chunks in 3.1s"
    raise NotImplementedError


def on_ask(question):
    # TODO 3.2
    #   returns (answer_markdown, rows_for_dataframe)
    #   rows: [[score, file, page, first 200 chars of chunk], ...]   (score may be None)
    #   append backend name + latency under the answer — you'll want this when comparing
    raise NotImplementedError


def on_summarize():
    # TODO 3.3
    raise NotImplementedError


with gr.Blocks(title="DocChat") as demo:
    gr.Markdown("# DocChat — RAG backends side by side")
    with gr.Row():
        files = gr.File(file_count="multiple", file_types=[".pdf"], label="PDFs")
        with gr.Column():
            backend = gr.Dropdown(list(BACKENDS), value="langchain", label="Backend")
            build_btn = gr.Button("Build index", variant="primary")
            status = gr.Markdown()
    question = gr.Textbox(label="Question", placeholder="Ask about the document…")
    ask_btn = gr.Button("Ask")
    answer = gr.Markdown()
    sources = gr.Dataframe(headers=["score", "file", "page", "chunk"], label="Retrieved chunks", wrap=True)
    with gr.Accordion("Summary", open=False):
        sum_btn = gr.Button("Summarize document")
        summary = gr.Markdown()

    # TODO 3.4 — Wire events: component.click(fn, inputs, outputs)
    #   build_btn -> on_build ; ask_btn AND pressing Enter in `question` -> on_ask ; sum_btn -> on_summarize
    #   Q: how does Gradio map a function's return tuple to multiple output components?

if __name__ == "__main__":
    demo.launch()
