"""Block 5 — Compare backends on the same questions.

Run:  uv run python -m pdfrag.eval data/sample.pdf   ->  writes results.md
"""
import json
import sys
import time
from statistics import mean

from pdfrag.app import BACKENDS

REFUSAL = "don't know"


def run(paths, questions, backends=BACKENDS) -> list[dict]:
    # TODO 5.1
    #   for each backend: build once, then ask every question; collect one dict per (backend, question):
    #     backend, id, answerable, refused (REFUSAL in answer, case-insensitive),
    #     correct_refusal (refused should be True exactly when answerable is False),
    #     top_score, pages (of retrieved chunks), latency, answer (first ~150 chars, no newlines)
    raise NotImplementedError


def to_markdown(rows) -> str:
    # TODO 5.2
    #   1) summary table per backend: refusal accuracy (%), avg latency
    #   2) detail table, one row per answer, plus an empty "grade (1-3)" column you fill by hand
    #   Q: why is "refusal accuracy" a useful metric even without ground-truth answers?
    #   Q: can you compare top_score across backends? (look at the numbers — same scale?)
    raise NotImplementedError


if __name__ == "__main__":
    qs = json.load(open("data/questions.json", encoding="utf-8"))
    md = to_markdown(run(sys.argv[1:], qs))
    open("results.md", "w", encoding="utf-8").write(md)
    print(md)
