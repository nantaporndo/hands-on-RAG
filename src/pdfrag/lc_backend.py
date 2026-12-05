"""Block 2 — Same pipeline, LangChain edition (course Module 1 lab + Module 2 QA bot).

Map every TODO back to the line in rag_scratch.py it replaces.
Docs: https://python.langchain.com  (LCEL = the `prompt | llm | parser` pipe syntax)
"""
from pathlib import Path
import uuid

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from pdfrag.common import (CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL, LLM_MODEL, MAP_PROMPT,
                    QA_PROMPT, REDUCE_PROMPT, TOP_K, Answer, Source)


class LangChainRAG:
    name = "langchain"

    def __init__(self, llm=None, embeddings=None):
        # injectable so you can unit-test with fakes (see README "Testing without Ollama")
        self.llm = llm or ChatOllama(model=LLM_MODEL, temperature=0)
        self.embeddings = embeddings or OllamaEmbeddings(model=EMBED_MODEL)
        self.store: Chroma | None = None
        self.chunks: list[Document] = []

    def load_documents(self, paths: list[str]) -> list[Document]:
        # TODO 2.1 — Build LangChain Documents yourself (one per PDF page)
        #   A Document is just: page_content: str + metadata: dict
        #   metadata should hold {"source": <file name>, "page": <1-based page no>}
        # Note: the course uses PyPDFLoader from langchain_community, but that package is being
        #   sunset. Writing it with pypdf shows there's no magic inside a "loader".
        raise NotImplementedError

    def build(self, paths: list[str]) -> int:
        # TODO 2.2 — Split + index
        #   - RecursiveCharacterTextSplitter(chunk_size=..., chunk_overlap=...).split_documents(...)
        #     Q: what does "Recursive" mean here? (read its `separators` default)
        #     Q: do chunks keep the page metadata from their parent Document?
        #   - Chroma.from_documents(chunks, self.embeddings, collection_name=...)
        #     GOTCHA: in one Python process Chroma reuses the default collection name, so
        #     re-uploading in Gradio silently ADDS to old chunks. Use a unique collection_name.
        raise NotImplementedError

    def ask(self, question: str) -> Answer:
        # TODO 2.3 — Retrieve with scores + LCEL chain
        #   - hits = self.store.similarity_search_with_relevance_scores(question, k=TOP_K)
        #       -> list[(Document, score)]
        #   - build context string (same "[file p.N]" format as scratch)
        #   - chain = ChatPromptTemplate.from_template(QA_PROMPT) | self.llm | StrOutputParser()
        #   - chain.invoke({...}) -> str
        # Stretch: rewrite with self.store.as_retriever() + RunnablePassthrough (the "textbook" LCEL RAG).
        #   What do you lose? (hint: scores)
        raise NotImplementedError

    def summarize(self) -> str:
        # TODO 2.4 — Map-reduce with LCEL
        #   Same algorithm as scratch TODO 1.3, but:
        #   map_chain.batch([...]) runs the map step concurrently — compare wall time vs scratch.
        raise NotImplementedError
