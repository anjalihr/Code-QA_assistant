"""Dense, BM25, hybrid (reciprocal rank fusion) retrieval plus cross-encoder reranking."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

import config
from rag.embeddings import Embedder
from rag.store import get_collection

_ID = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*|\d+")
_CAMEL = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")


@dataclass
class Hit:
    id: str
    text: str
    source: str
    title: str
    heading: str
    url: str
    score: float = 0.0


def tokenize(text: str) -> list[str]:
    """Identifier-aware tokens: 'forEach' -> 'foreach', 'for', 'each' (helps code queries)."""
    out: list[str] = []
    for tok in _ID.findall(text):
        out.append(tok.lower())
        parts = [p.lower() for p in _CAMEL.findall(tok)]
        if len(parts) > 1:
            out.extend(parts)
    return out


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion over several ranked id lists."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class Retriever:
    def __init__(self, embed_model: str | None = None):
        self.embed_model = embed_model or config.EMBED_MODEL
        self.embedder = Embedder(self.embed_model)
        try:
            self.collection = get_collection(self.embed_model)
        except Exception as exc:
            raise RuntimeError(
                f"No index for {self.embed_model}. Run: python -m scripts.ingest --model {self.embed_model}"
            ) from exc
        self._reranker = None
        self._load_corpus()

    # ── setup ──
    def _load_corpus(self) -> None:
        from rank_bm25 import BM25Okapi

        ids, docs, metas = [], [], []
        offset = 0
        while True:
            page = self.collection.get(include=["documents", "metadatas"], limit=5000, offset=offset)
            if not page["ids"]:
                break
            ids += page["ids"]
            docs += page["documents"]
            metas += page["metadatas"]
            offset += len(page["ids"])
        if not ids:
            raise RuntimeError("The index is empty. Run: python -m scripts.ingest")

        self._ids = ids
        self._by_id = {
            i: Hit(i, d, m["source"], m["title"], m["heading"], m["url"]) for i, d, m in zip(ids, docs, metas)
        }
        self.sources = sorted({m["source"] for m in metas})
        self.bm25 = BM25Okapi([tokenize(d) for d in docs])

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(config.RERANK_MODEL, max_length=512)
        return self._reranker

    def warm_up(self) -> None:
        _ = self.reranker  # forces the model load

    # ── retrievers ──
    def dense(self, query: str, k: int) -> list[Hit]:
        res = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query)], n_results=k, include=["distances"]
        )
        return [
            replace(self._by_id[i], score=1.0 - dist)  # cosine similarity
            for i, dist in zip(res["ids"][0], res["distances"][0])
        ]

    def sparse(self, query: str, k: int) -> list[Hit]:
        import numpy as np

        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(scores)[::-1][:k]
        return [replace(self._by_id[self._ids[i]], score=float(scores[i])) for i in top if scores[i] > 0]

    def hybrid(self, query: str, k: int) -> list[Hit]:
        d, s = self.dense(query, k), self.sparse(query, k)
        fused = rrf([[h.id for h in d], [h.id for h in s]])
        return [replace(self._by_id[i], score=score) for i, score in fused[:k]]

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return []
        scores = self.reranker.predict([(query, h.text) for h in hits])
        rescored = [replace(h, score=float(sc)) for h, sc in zip(hits, scores)]
        return sorted(rescored, key=lambda h: h.score, reverse=True)

    # ── public entry point ──
    def search(
        self,
        query: str,
        mode: str = "hybrid",
        rerank: bool = True,
        k: int = config.TOP_K,
        candidates: int = config.CANDIDATES,
        threshold: float | None = None,
    ) -> list[Hit]:
        if mode == "dense":
            hits = self.dense(query, candidates)
        elif mode == "bm25":
            hits = self.sparse(query, candidates)
        elif mode == "hybrid":
            hits = self.hybrid(query, candidates)
        else:
            raise ValueError(f"unknown mode: {mode}")
        if rerank:
            hits = self.rerank(query, hits)
            if threshold is not None:  # only meaningful on reranker scores
                hits = [h for h in hits if h.score >= threshold]
        return hits[:k]
