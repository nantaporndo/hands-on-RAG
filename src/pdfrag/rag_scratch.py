"""Block 1 — RAG from scratch: numpy + ollama + pypdf, no framework.

Run:  uv run python -m pdfrag.rag_scratch data/sample.pdf "What is this document about?"
"""
import sys
from pathlib import Path

import numpy as np
import ollama
from pypdf import PdfReader

from pdfrag.common import (CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL, LLM_MODEL, QA_PROMPT,
                           TOP_K, Answer, Source)

MIN_SCORE = 0.0  # drop retrieved chunks below this cosine similarity


def load(path: str) -> list[tuple[str, int]]:
    """Return (text, 1-based page number) for each page."""
    return [(p.extract_text() or "", i) for i, p in enumerate(PdfReader(path).pages, start=1)]


def chunk(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    return [text[i:i + size] for i in range(0, len(text), size - overlap)]


def embed(texts: list[str]) -> np.ndarray:
    v = np.array(ollama.embed(model=EMBED_MODEL, input=texts)["embeddings"])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class ScratchRAG:
    name = "scratch"

    def __init__(self):
        self.chunks: list[Source] = []
        self.index: np.ndarray | None = None

    def build(self, paths: list[str]) -> int:
        self.chunks = [Source(text=c, file=Path(path).name, page=page)
                       for path in paths
                       for text, page in load(path)
                       for c in chunk(text) if c.strip()]
        self.index = embed([c.text for c in self.chunks])
        return len(self.chunks)

    def ask(self, question: str) -> Answer:
        scores = self.index @ embed([question])[0]
        top = [i for i in np.argsort(scores)[::-1][:TOP_K] if scores[i] >= MIN_SCORE]
        sources = [Source(self.chunks[i].text, self.chunks[i].file, self.chunks[i].page, float(scores[i]))
                   for i in top]
        context = "\n\n---\n\n".join(f"[{s.file} p.{s.page}]\n{s.text}" for s in sources)
        prompt = QA_PROMPT.format(context=context, question=question)
        text = ollama.chat(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}])["message"]["content"]
        return Answer(text=text, sources=sources)

    def summarize(self) -> str:
        # TODO 1.3 — Map-reduce summary
        #   map:    MAP_PROMPT on each chunk (or groups of chunks) -> partial summaries
        #   reduce: REDUCE_PROMPT on the joined partial summaries -> final summary
        raise NotImplementedError


if __name__ == "__main__":
    pdf = sys.argv[1] if len(sys.argv) > 1 else "data/sample.pdf"
    q = sys.argv[2] if len(sys.argv) > 2 else "What is this document about?"
    rag = ScratchRAG()
    print(f"{rag.build([pdf])} chunks indexed\n")
    a = rag.ask(q)
    print(a.text, "\n")
    for s in a.sources:
        print(f"  {s.score:.3f}  {s.file} p.{s.page}")
