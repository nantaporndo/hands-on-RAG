"""Block 4 — Same pipeline, LlamaIndex edition (course Module 3).

Docs: https://docs.llamaindex.ai
Concepts to map: Document -> Node (chunk) -> Index -> Retriever -> QueryEngine (retriever + response synthesizer)
"""
from llama_index.core import PromptTemplate, Settings, SimpleDirectoryReader, SummaryIndex, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

from pdfrag.common import (CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL, LLM_MODEL, QA_PROMPT,
                    REQUEST_TIMEOUT, TOP_K, Answer, Source)


class LlamaIndexRAG:
    name = "llamaindex"

    def __init__(self, llm=None, embed_model=None):
        # TODO 4.1 — Configure global Settings
        #   Settings.llm = <llm or Ollama(model=..., request_timeout=REQUEST_TIMEOUT, temperature=0)>
        #   Settings.embed_model = <embed_model or OllamaEmbedding(model_name=...)>
        #   GOTCHA: default request_timeout is 30s — too short for a local 8B model on CPU.
        #   Q: LangChain passes llm/embeddings explicitly; LlamaIndex uses a global. Trade-off?
        self.nodes = []
        self.query_engine = None
        raise NotImplementedError

    def build(self, paths: list[str]) -> int:
        # TODO 4.2 — Load, split, index, make a query engine
        #   - SimpleDirectoryReader(input_files=paths).load_data()
        #       inspect docs[0].metadata — what keys do you get for free? (file_name, page_label, ...)
        #   - SentenceSplitter(chunk_size=..., chunk_overlap=...).get_nodes_from_documents(docs)
        #       GOTCHA: SentenceSplitter counts TOKENS, not characters. For a fair comparison with
        #       CHUNK_SIZE=800 chars, use roughly 800/4 tokens (English ≈ 4 chars/token; Thai is different!)
        #   - VectorStoreIndex(nodes)            # in-memory vector store
        #   - query engine with similarity_top_k=TOP_K and text_qa_template=PromptTemplate(...)
        #       GOTCHA: LlamaIndex template variables are {context_str} and {query_str},
        #       not {context} / {question}. Adapt QA_PROMPT.
        raise NotImplementedError

    def ask(self, question: str) -> Answer:
        # TODO 4.3 — Query + map source_nodes to Source
        #   resp = self.query_engine.query(question)
        #   str(resp) -> answer text
        #   resp.source_nodes -> list[NodeWithScore]: .score, .node.get_content(), .metadata
        raise NotImplementedError

    def summarize(self) -> str:
        # TODO 4.4 — Summary without writing map-reduce yourself
        #   SummaryIndex(self.nodes).as_query_engine(response_mode="tree_summarize").query("...")
        #   Q: SummaryIndex doesn't use embeddings at all. Why is that right for summarization?
        #   Q: how is "tree_summarize" different from your map-reduce in TODO 1.3?
        raise NotImplementedError
