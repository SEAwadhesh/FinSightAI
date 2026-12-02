"""FinSight query engine - the full RAG flow in one place.

question
  -> injection guardrail -> PII masking
  -> embed -> semantic cache lookup ............................ (hit: return)
  -> hybrid retrieval (dense + BM25 -> RRF) -> cross-encoder rerank
  -> model router (small vs strong) -> grounded generation
  -> citation validation (1 self-correction retry) -> PII mask + advice disclaimer
  -> cache store -> metrics
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from finsight.analytics.entities import extract_entities
from finsight.cache.semantic_cache import SemanticCache
from finsight.config import Settings, get_settings
from finsight.guardrails import pii, policy
from finsight.ingestion.chunker import chunk_document
from finsight.ingestion.loaders import SUPPORTED_EXTENSIONS, doc_id_for, load_document
from finsight.llm.providers import Embedder, LLMError, LLMResponse, OllamaEmbedder, build_chat_model
from finsight.llm.router import ModelRouter, score_complexity
from finsight.observability import metrics as M
from finsight.rag.prompts import PROMPT_VERSION, build_messages, build_rewrite_messages
from finsight.retrieval.hybrid import Reranker, reciprocal_rank_fusion
from finsight.retrieval.store import VectorStore

log = logging.getLogger(__name__)

NOT_FOUND = "I could not find this in the provided documents."


class GuardrailViolation(Exception):
    def __init__(self, kind: str, detail: str):
        super().__init__(detail)
        self.kind = kind
        self.detail = detail


@dataclass
class Citation:
    n: int
    doc_id: str
    title: str
    source: str
    page: int
    section: str
    snippet: str
    scores: dict


@dataclass
class QueryResult:
    answer: str
    citations: list[Citation]
    grounded: bool
    model: str = ""
    tier: str = ""
    route_reasons: list[str] = field(default_factory=list)
    cache_hit: bool = False
    cache_similarity: float | None = None
    pii_masked: dict = field(default_factory=dict)
    advice_disclaimer: bool = False
    latency_ms: int = 0
    tokens: dict = field(default_factory=dict)
    rewritten_question: str | None = None
    prompt_version: str = PROMPT_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


class FinSightEngine:
    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        router: ModelRouter | None = None,
        store: VectorStore | None = None,
        cache: SemanticCache | None = None,
        reranker: Reranker | None = None,
    ):
        self.s = settings or get_settings()
        self.embedder = embedder or OllamaEmbedder(self.s.embed_model, self.s.ollama_url)
        self.router = router or ModelRouter(
            build_chat_model(self.s.small_provider, self.s.small_model, self.s),
            build_chat_model(self.s.strong_provider, self.s.strong_model, self.s),
        )
        self.store = store or VectorStore(self.s.chroma_dir, self.s.collection)
        self.cache = cache or SemanticCache(self.s.cache_db, self.s.cache_threshold, self.s.cache_ttl_s)
        self.reranker = reranker or Reranker(self.s.reranker_model, self.s.reranker_enabled)
        M.INDEXED_CHUNKS.set(self.store.count())

    # ------------------------------------------------------------------ ingestion
    def ingest_file(self, path: Path) -> dict:
        doc = load_document(path)
        chunks = chunk_document(doc, self.s.chunk_size, self.s.chunk_overlap)
        if not chunks:
            raise ValueError(f"{path.name}: no indexable text found")
        self.store.delete_document(doc.doc_id)  # re-ingest = replace, never duplicate
        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        self.store.upsert(chunks, embeddings)
        self.cache.clear()  # answers may change once the corpus changes
        M.INDEXED_CHUNKS.set(self.store.count())
        entities = extract_entities(" ".join(p.text for p in doc.pages)[:20000])
        return {
            "doc_id": doc.doc_id,
            "title": doc.title,
            "source": doc.source,
            "pages": len(doc.pages),
            "chunks": len(chunks),
            "tables": sum(1 for c in chunks if c.metadata["type"] == "table"),
            "entities_sample": entities[:15],
        }

    def ingest_directory(self, directory: Path, skip_existing: bool = False) -> list[dict]:
        """Ingest every supported file. skip_existing=True makes it resumable: documents already in the
        index are skipped, so an interrupted run (e.g. a pod restart) completes on the next attempt."""
        existing = {d["doc_id"] for d in self.store.documents()} if skip_existing else set()
        results = []
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS and not path.name.startswith("README"):
                if doc_id_for(path) in existing:
                    continue
                log.info("Ingesting %s", path)
                results.append(self.ingest_file(path))
        return results

    def delete_document(self, doc_id: str) -> int:
        n = self.store.delete_document(doc_id)
        self.cache.clear()
        M.INDEXED_CHUNKS.set(self.store.count())
        return n

    # ------------------------------------------------------------------ retrieval
    def retrieve(self, question: str, query_embedding: list[float], doc_ids: list[str] | None = None):
        """Retrieve and fuse dense and sparse results, then rerank the best candidates."""
        dense = self.store.dense_search(query_embedding, self.s.top_k_dense, doc_ids)
        sparse = self.store.sparse_search(question, self.s.top_k_sparse, doc_ids)
        fused = reciprocal_rank_fusion([dense, sparse], self.s.rrf_k)
        candidates = fused[: self.s.top_k_dense]
        reranked = self.reranker.rerank(question, candidates, self.s.top_k_dense)
        return reranked[: self.s.top_k_final]

    @staticmethod
    def _record_llm_response(response: LLMResponse) -> None:
        M.LLM_LATENCY.labels(response.model).observe(response.latency_s)
        M.LLM_TOKENS.labels(response.model, "prompt").inc(response.prompt_tokens)
        M.LLM_TOKENS.labels(response.model, "completion").inc(response.completion_tokens)

    # ------------------------------------------------------------------ memory
    def rewrite_query(self, question: str, history: list[dict] | None) -> str:
        """Turn a follow-up into a standalone question when conversation history exists."""
        if not history:
            return question
        try:
            response, _ = self.router.chat("small", build_rewrite_messages(question, history), temperature=0)
        except LLMError:
            return question
        self._record_llm_response(response)

        lines = response.text.splitlines()
        rewritten = lines[0].strip().strip("\"'“”‘’").strip() if lines else ""
        if not rewritten or len(rewritten) > 500:
            return question
        return rewritten

    # ------------------------------------------------------------------ query
    def query(
        self,
        question: str,
        doc_ids: list[str] | None = None,
        use_cache: bool = True,
        force_tier: str | None = None,
        history: list[dict] | None = None,
    ) -> QueryResult:
        """Answer a question using guarded, cached, hybrid-retrieval RAG."""
        started = time.perf_counter()

        def finish(result: QueryResult) -> QueryResult:
            result.latency_ms = int((time.perf_counter() - started) * 1000)
            return result

        try:
            if self.s.injection_blocking:
                injection = policy.detect_injection(question)
                if injection.blocked:
                    M.GUARDRAIL.labels("prompt_injection").inc()
                    raise GuardrailViolation("prompt_injection", "Prompt injection detected.")

            pii_counts: dict[str, int] = {}

            def record_pii(found: dict[str, int]) -> None:
                for label, count in found.items():
                    pii_counts[label] = pii_counts.get(label, 0) + count

            if self.s.pii_masking:
                masked = pii.mask_pii(question)
                masked_question = masked.text
                record_pii(masked.found)
            else:
                masked_question = question

            masked_history = None
            if history:
                masked_history = []
                for turn in history:
                    masked_turn = dict(turn)
                    if self.s.pii_masking:
                        masked_content = pii.mask_pii(turn["content"])
                        masked_turn["content"] = masked_content.text
                        record_pii(masked_content.found)
                    masked_history.append(masked_turn)

            q = self.rewrite_query(masked_question, masked_history)
            rewritten_question = q if q != masked_question else None
            query_embedding = self.embedder.embed_query(q)
            scope = ",".join(sorted(doc_ids or []))

            cache_enabled = use_cache and self.s.cache_enabled
            if cache_enabled:
                cached = self.cache.lookup(query_embedding, scope=scope)
                if cached is not None:
                    M.CACHE.labels("hit").inc()
                    payload, similarity = cached
                    cached_result = dict(payload)
                    cached_result["citations"] = [Citation(**citation) for citation in cached_result["citations"]]
                    result = QueryResult(**cached_result)
                    result.cache_hit = True
                    result.cache_similarity = similarity
                    result.latency_ms = 0
                    result.tokens = {"prompt": 0, "completion": 0}
                    result.pii_masked = dict(pii_counts)
                    result.rewritten_question = rewritten_question
                    result.advice_disclaimer = policy.is_advice_request(q)
                    if result.advice_disclaimer and policy.DISCLAIMER.strip() not in result.answer:
                        result.answer += policy.DISCLAIMER
                    if self.s.pii_masking:
                        masked_answer = pii.mask_pii(result.answer)
                        result.answer = masked_answer.text
                        record_pii(masked_answer.found)
                        result.pii_masked = dict(pii_counts)
                    return finish(result)
                M.CACHE.labels("miss").inc()

            hits = self.retrieve(q, query_embedding, doc_ids)
            if not hits:
                return finish(
                    QueryResult(
                        answer=NOT_FOUND,
                        citations=[],
                        grounded=True,
                        pii_masked=dict(pii_counts),
                        rewritten_question=rewritten_question,
                    )
                )

            decision = score_complexity(q)
            tier = force_tier or decision.tier
            route_reasons = list(decision.reasons)
            M.ROUTE.labels(tier).inc()
            response, used_tier = self.router.chat(
                tier,
                build_messages(q, hits),
                temperature=self.s.temperature,
            )
            self._record_llm_response(response)
            total_prompt_tokens = response.prompt_tokens
            total_completion_tokens = response.completion_tokens

            report = policy.validate_citations(response.text, len(hits))
            if report.refused and used_tier == "small":
                route_reasons.append("Refusal from small tier; escalated to strong tier.")
                M.ROUTE.labels("strong").inc()
                response, used_tier = self.router.chat(
                    "strong",
                    build_messages(q, hits),
                    temperature=self.s.temperature,
                )
                self._record_llm_response(response)
                total_prompt_tokens += response.prompt_tokens
                total_completion_tokens += response.completion_tokens
                report = policy.validate_citations(response.text, len(hits))

            if not report.grounded:
                M.ROUTE.labels("strong").inc()
                response, used_tier = self.router.chat(
                    "strong",
                    build_messages(q, hits, retry=True),
                    temperature=self.s.temperature,
                )
                self._record_llm_response(response)
                total_prompt_tokens += response.prompt_tokens
                total_completion_tokens += response.completion_tokens
                report = policy.validate_citations(response.text, len(hits))

            if report.refused:
                answer = NOT_FOUND
                grounded = True
                cited_numbers = []
            else:
                answer = policy.strip_invalid_citations(response.text, report.invalid)
                final_report = policy.validate_citations(answer, len(hits))
                grounded = final_report.grounded
                cited_numbers = final_report.cited
                if not grounded:
                    M.UNGROUNDED.inc()
                    answer += "\n\n> This answer could not be fully verified against the provided documents."

            advice_disclaimer = policy.is_advice_request(q)
            if advice_disclaimer and policy.DISCLAIMER.strip() not in answer:
                answer += policy.DISCLAIMER

            if self.s.pii_masking:
                masked_answer = pii.mask_pii(answer)
                answer = masked_answer.text
                record_pii(masked_answer.found)

            citations = []
            for number in cited_numbers:
                if 1 <= number <= len(hits):
                    hit = hits[number - 1]
                    metadata = hit.metadata
                    citations.append(
                        Citation(
                            n=number,
                            doc_id=metadata.get("doc_id", ""),
                            title=metadata.get("title", ""),
                            source=metadata.get("source", ""),
                            page=metadata.get("page", 0),
                            section=metadata.get("section", ""),
                            snippet=hit.text[:300],
                            scores=dict(hit.scores),
                        )
                    )

            result = QueryResult(
                answer=answer,
                citations=citations,
                grounded=grounded,
                model=response.model,
                tier=used_tier,
                route_reasons=route_reasons,
                pii_masked=dict(pii_counts),
                advice_disclaimer=advice_disclaimer,
                tokens={"prompt": total_prompt_tokens, "completion": total_completion_tokens},
                rewritten_question=rewritten_question,
            )
            result = finish(result)

            if cache_enabled and grounded:
                self.cache.store(q, query_embedding, result.to_dict(), scope=scope)
            return result
        finally:
            M.QUERY_LATENCY.observe(time.perf_counter() - started)
