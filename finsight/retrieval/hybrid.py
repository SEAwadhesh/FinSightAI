"""Hybrid retrieval: dense (semantic) + BM25 (exact terms like 'GNPA', 'CRAR'),
fused with Reciprocal Rank Fusion, then optionally re-ranked by a cross-encoder.

Why hybrid? Financial questions mix meaning ("how healthy is the loan book") with
exact jargon/numbers ("Gross NPA FY25") - neither retriever alone handles both.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from finsight.retrieval.store import Hit

log = logging.getLogger(__name__)


def reciprocal_rank_fusion(result_lists: list[list[Hit]], k: int = 60) -> list[Hit]:
    """Fuse ranked retrieval results using Reciprocal Rank Fusion."""
    fused: dict[str, Hit] = {}
    for results in result_lists:
        seen: set[str] = set()
        for rank, hit in enumerate(results, start=1):
            if hit.chunk_id in seen:
                continue
            seen.add(hit.chunk_id)
            contribution = 1 / (k + rank)
            if hit.chunk_id not in fused:
                fused[hit.chunk_id] = Hit(
                    chunk_id=hit.chunk_id,
                    text=hit.text,
                    metadata=dict(hit.metadata),
                    score=contribution,
                    scores={**hit.scores, "rrf": contribution},
                )
            else:
                merged = fused[hit.chunk_id]
                merged.score += contribution
                merged.scores.update(hit.scores)
                merged.scores["rrf"] = merged.score

    return sorted(fused.values(), key=lambda hit: hit.score, reverse=True)


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str):
    try:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(model_name)
    except Exception as exc:  # optional dependency
        log.info("Reranker disabled (%s). Install requirements-ml.txt to enable it.", exc)
        return None


class Reranker:
    def __init__(self, model_name: str, enabled: bool = True):
        self.model = _load_cross_encoder(model_name) if enabled else None

    @property
    def active(self) -> bool:
        return self.model is not None

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        """Reorder hits using cross-encoder relevance scores.

        - If no model is loaded (self.model is None) or hits is empty: return hits[:top_k].
        - Otherwise score every (query, hit.text) pair with self.model.predict(...),
          store it in hit.scores["rerank"] and hit.score, sort descending, return top_k.
        """
        if self.model is None or not hits:
            return hits[:top_k]

        pairs = [(query, hit.text) for hit in hits]
        scores = self.model.predict(pairs)
        for hit, score in zip(hits, scores, strict=True):
            score = float(score)
            hit.scores["rerank"] = score
            hit.score = score
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:top_k]
