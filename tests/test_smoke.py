"""Smoke test with FAKE models — checks wiring/shapes in seconds, no Ollama needed.
Answers will be nonsense; that's fine. It catches API mistakes before you wait on a real LLM.

Run:  uv run python tests/test_smoke.py data/sample.pdf
"""
import sys

import numpy as np
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.llms import MockLLM

import ollama
from pdfrag import rag_scratch
from pdfrag.lc_backend import LangChainRAG
from pdfrag.li_backend import LlamaIndexRAG

paths = sys.argv[1:] or ["data/sample.pdf"]

# fake ollama for the scratch backend
rng = np.random.default_rng(0)
ollama.embed = lambda model, input: {"embeddings": rng.normal(size=(len(input), 16)).tolist()}
ollama.chat = lambda model, messages: {"message": {"content": "fake answer"}}
rag_scratch.MIN_SCORE = -1.0

backends = {
    "scratch": lambda: rag_scratch.ScratchRAG(),
    "langchain": lambda: LangChainRAG(llm=FakeListChatModel(responses=["fake answer"] * 100),
                                      embeddings=DeterministicFakeEmbedding(size=64)),
    "llamaindex": lambda: LlamaIndexRAG(llm=MockLLM(max_tokens=5), embed_model=MockEmbedding(embed_dim=64)),
}

for name, make in backends.items():
    try:
        rag = make()
        n = rag.build(paths)
        a = rag.ask("test question")
        assert n > 0 and a.text and len(a.sources) > 0, "empty result"
        s = a.sources[0]
        assert s.file and s.page is not None, "source missing file/page metadata"
        rag.summarize()
        print(f"✅ {name:10s} chunks={n:<4d} top source: {s.file} p.{s.page}")
    except NotImplementedError:
        print(f"⏳ {name:10s} TODO not done yet")
    except Exception as e:
        print(f"❌ {name:10s} {type(e).__name__}: {e}")
