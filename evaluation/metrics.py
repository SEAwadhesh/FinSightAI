"""Text-similarity metrics for answer quality (Module 6, Session 10).

- rouge_l_f1:        ROUGE-L F1 (longest common subsequence) between the answer and a reference answer.
- answer_relevancy:  cosine similarity between question and answer embeddings - a RAGAS-style
                     signal that the answer actually addresses the question (no LLM call needed).

Both are dependency-free so they run in CI. For the full LLM-judged RAGAS suite see evaluation/ragas_eval.py.
"""

from __future__ import annotations

import re

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*%?")
_CITATION = re.compile(r"\[\d+\]")


def tokens(text: str) -> list[str]:
    text = _CITATION.sub(" ", text.lower().replace("₹", " "))
    return _TOKEN.findall(text)


def lcs_length(a: list[str], b: list[str]) -> int:
    """Return the LCS length using dynamic programming with linear space."""
    if len(a) < len(b):
        a, b = b, a

    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def rouge_l_f1(prediction: str, reference: str) -> float:
    """Return ROUGE-L F1 over normalized tokens, rounded to four decimal places."""
    predicted_tokens = tokens(prediction)
    reference_tokens = tokens(reference)
    overlap = lcs_length(predicted_tokens, reference_tokens)
    total_tokens = len(predicted_tokens) + len(reference_tokens)
    return round(2 * overlap / total_tokens, 4) if overlap and total_tokens else 0.0


def cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return round(float(va @ vb) / denom, 4) if denom else 0.0


def answer_relevancy(embedder, question: str, answer: str) -> float:
    return cosine(embedder.embed_query(question), embedder.embed_query(_CITATION.sub("", answer)))
