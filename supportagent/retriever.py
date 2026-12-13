"""Retrieval: BM25 (own implementation), optional dense retrieval, and RRF fusion.

`coverage` is the confidence signal: the idf-weighted share of the question's terms
found in the best chunk. Terms never seen in the knowledge base get the maximum idf, so
a question about "iPhone stock" scores low even though "stock" appears in some docs.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Sequence

from .chunking import Chunk

STOPWORDS = set("""a an and are as at be but by can could do does did for from get got had has have how i if in into is it
its me my of on or our so than that the their them then there these they this to us was we were what when where which who
will with would you your am any not no yes please tell about""".split())


# Query-side vocabulary bridge: customers say "shoes", the documents say "footwear".
SYNONYMS = {"shoe": ["footwear"], "sneaker": ["footwear"], "sandal": ["footwear"], "slipper": ["footwear"],
            "shirt": ["apparel"], "tshirt": ["apparel"], "jeans": ["apparel"], "dress": ["apparel"], "kurta": ["apparel"],
            "jacket": ["apparel"], "broken": ["damaged", "defective"], "cracked": ["damaged"], "torn": ["damaged"],
            "faulty": ["defective"], "phone": ["electronics"], "earphone": ["electronics"], "speaker": ["electronics"]}


def expand_query(text: str) -> list[str]:
    toks = tokenize(text)
    return toks + [x for t in toks for x in SYNONYMS.get(t, [])]


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for t in toks:
        if t in STOPWORDS:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


@dataclass
class Hit:
    chunk: Chunk
    score: float


class BM25Retriever:
    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.docs = [tokenize(c.text + " " + c.heading) for c in self.chunks]
        self.tf = [Counter(d) for d in self.docs]
        self.avgdl = sum(len(d) for d in self.docs) / max(len(self.docs), 1)
        df = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.max_idf = max(self.idf.values(), default=1.0)

    def scores(self, query: str) -> list[float]:
        q = expand_query(query)
        out = []
        for tf, d in zip(self.tf, self.docs):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
            out.append(s)
        return out

    def search(self, query: str, k: int = 4) -> list[Hit]:
        sc = self.scores(query)
        order = sorted(range(len(sc)), key=lambda i: -sc[i])[:k]
        return [Hit(self.chunks[i], sc[i]) for i in order if sc[i] > 0]

    def coverage(self, query: str, chunk: Chunk) -> float:
        """idf-weighted fraction of distinct query terms present in `chunk`."""
        q = set(expand_query(query))
        if not q:
            return 0.0
        i = next(j for j, c in enumerate(self.chunks) if c.id == chunk.id)
        have = set(self.docs[i])
        w = lambda t: self.idf.get(t, self.max_idf)
        return sum(w(t) for t in q if t in have) / sum(w(t) for t in q)

    def confidence(self, query: str, hits: Sequence[Hit]) -> float:
        return max((self.coverage(query, h.chunk) for h in hits), default=0.0)


class DenseRetriever:
    """Embedding retriever. `embed` maps list[str] -> list[list[float]] (injectable for tests)."""

    def __init__(self, chunks: Sequence[Chunk], embed: Callable[[list[str]], list[list[float]]]):
        import numpy as np
        self.np = np
        self.chunks = list(chunks)
        self.embed = embed
        m = np.array(embed([c.text for c in self.chunks]), dtype=float)
        self.m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)

    def search(self, query: str, k: int = 4) -> list[Hit]:
        v = self.np.array(self.embed([query])[0], dtype=float)
        v = v / (self.np.linalg.norm(v) + 1e-9)
        sc = self.m @ v
        order = self.np.argsort(-sc)[:k]
        return [Hit(self.chunks[i], float(sc[i])) for i in order]


class SentenceTransformerEmbedder:
    def __init__(self, name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency
        self.model = SentenceTransformer(name)

    def __call__(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()


class HybridRetriever:
    """Reciprocal rank fusion of BM25 and dense rankings. Confidence still comes from BM25 coverage."""

    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, rrf_k: int = 60):
        self.bm25, self.dense, self.rrf_k = bm25, dense, rrf_k
        self.chunks = bm25.chunks

    def search(self, query: str, k: int = 4) -> list[Hit]:
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for ranking in (self.bm25.search(query, 20), self.dense.search(query, 20)):
            for rank, h in enumerate(ranking):
                fused[h.chunk.id] = fused.get(h.chunk.id, 0.0) + 1.0 / (self.rrf_k + rank + 1)
                by_id[h.chunk.id] = h.chunk
        top = sorted(fused, key=lambda i: -fused[i])[:k]
        return [Hit(by_id[i], fused[i]) for i in top]

    def confidence(self, query: str, hits: Sequence[Hit]) -> float:
        return self.bm25.confidence(query, hits)
