"""Shared config + interface. All 3 backends use the same models and params so the comparison is fair."""
from dataclasses import dataclass, field
from typing import Protocol

LLM_MODEL = "granite3.3:8b"      # no GPU? use "granite3.3:2b"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 800                 # characters
CHUNK_OVERLAP = 150              # characters
TOP_K = 4
REQUEST_TIMEOUT = 300            # seconds; local LLM on CPU is slow

QA_PROMPT = """You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, reply exactly: "I don't know based on the document."
Cite pages like [file p.3].

Context:
{context}

Question: {question}
Answer:"""

MAP_PROMPT = "Summarize the following part of a document in 3-5 bullet points:\n\n{text}"
REDUCE_PROMPT = "Combine these partial summaries into one coherent summary of the whole document (max 10 bullets):\n\n{text}"


@dataclass
class Source:
    text: str
    file: str
    page: int | str | None
    score: float | None = None


@dataclass
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)


class RAGBackend(Protocol):
    name: str

    def build(self, paths: list[str]) -> int:
        """Ingest PDFs and build the index. Return number of chunks."""

    def ask(self, question: str) -> Answer: ...

    def summarize(self) -> str: ...
