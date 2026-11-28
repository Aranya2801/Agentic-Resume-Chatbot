"""Retrievers: BM25, TF-IDF, optional sentence-transformer embeddings, and a
hybrid that fuses them with reciprocal rank fusion.

Everything here is in-memory. A resume is ~10-40 chunks, so FAISS (what the
old README promised) buys nothing except a heavy dependency — exact search over
40 vectors is microseconds.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from .chunking import Chunk
from .text import tokenize


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 4) -> list[Hit]: ...


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.2, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [tokenize(c.text) for c in chunks]
        self.tf = [Counter(d) for d in self.docs]
        self.avgdl = sum(map(len, self.docs)) / max(len(self.docs), 1)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        # BM25+ style idf floor so very common terms don't go negative
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, d in zip(self.tf, self.docs, strict=True):
            s, dl = 0.0, len(d)
            for t in q:
                f = tf.get(t)
                if not f:
                    continue
                s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out

    def search(self, query: str, k: int = 4) -> list[Hit]:
        return _top(self.chunks, self.scores(query), k)


class TfidfRetriever:
    """Cosine over TF-IDF with word 1-2 grams + char n-grams. The char part is
    what catches 'pytorch' vs 'torch' or 'LLMs' vs 'LLM'."""

    name = "tfidf"

    def __init__(self, chunks: list[Chunk]):
        from scipy.sparse import hstack
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self._hstack = hstack
        self.matrix = self._normalise(hstack([self.word.fit_transform(texts), self.char.fit_transform(texts)]))

    @staticmethod
    def _normalise(m):
        from sklearn.preprocessing import normalize
        return normalize(m.tocsr())

    def search(self, query: str, k: int = 4) -> list[Hit]:
        q = self._normalise(self._hstack([self.word.transform([query]), self.char.transform([query])]))
        sims = (self.matrix @ q.T).toarray().ravel().tolist()
        return _top(self.chunks, sims, k)


class EmbeddingRetriever:
    """Dense retrieval with sentence-transformers. Optional: install
    `sentence-transformers` and it gets picked up by `build_retriever`."""

    name = "dense"

    def __init__(self, chunks: list[Chunk], model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        self.model = SentenceTransformer(model)
        self.emb = self.model.encode([c.text for c in chunks], normalize_embeddings=True)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        return _top(self.chunks, (self.emb @ q).tolist(), k)


class HybridRetriever:
    """Reciprocal rank fusion (Cormack et al., 2009). Scores from BM25 and cosine
    live on different scales, so fusing ranks is far less fiddly than tuning
    a weighted sum. k=60 is the value from the paper; on this data anything
    between 20 and 100 gave the same top-4."""

    def __init__(self, retrievers: list, rrf_k: int = 60, depth: int = 20):
        self.retrievers = retrievers
        self.rrf_k, self.depth = rrf_k, depth
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"

    def search(self, query: str, k: int = 4) -> list[Hit]:
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for r in self.retrievers:
            for rank, h in enumerate(r.search(query, self.depth)):
                if h.score <= 0:  # no lexical overlap at all -> don't let it vote
                    continue
                fused[h.chunk.id] = fused.get(h.chunk.id, 0.0) + 1.0 / (self.rrf_k + rank + 1)
                by_id[h.chunk.id] = h.chunk
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [Hit(by_id[cid], s) for cid, s in ranked]


def _top(chunks: list[Chunk], scores: list[float], k: int) -> list[Hit]:
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:k]
    return [Hit(chunks[i], float(scores[i])) for i in order]


def build_retriever(chunks: list[Chunk], kind: str = "hybrid", dense_model: str | None = None,
                    route: bool = True, route_weight: float = 1.0):
    """kind: bm25 | tfidf | dense | hybrid. `route` wraps it in the section router."""
    base = _build(chunks, kind.lower(), dense_model)
    if route:
        from .routing import SectionRoutedRetriever
        return SectionRoutedRetriever(base, chunks, weight=route_weight)
    return base


def _build(chunks, kind, dense_model):
    if kind == "bm25":
        return BM25Retriever(chunks)
    if kind == "tfidf":
        return TfidfRetriever(chunks)
    if kind == "dense":
        return EmbeddingRetriever(chunks, dense_model or "sentence-transformers/all-MiniLM-L6-v2")
    if kind == "hybrid":
        parts = [BM25Retriever(chunks), TfidfRetriever(chunks)]
        if dense_model:
            parts.append(EmbeddingRetriever(chunks, dense_model))
        return HybridRetriever(parts)
    raise ValueError(f"unknown retriever {kind!r}")
