from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover
    faiss = None


@dataclass
class SearchResult:
    ranked_ids: list[str]
    latency_ms: float


class BM25Retriever:
    def __init__(self, corpus: list[dict[str, Any]]) -> None:
        self.ids: list[str] = []
        self.texts: list[str] = []
        tokenized: list[list[str]] = []

        for row in corpus:
            pid = str(row["id"])
            text = f"{row.get('title', '').strip()} {row.get('text', '').strip()}".strip()
            self.ids.append(pid)
            self.texts.append(text)
            tokenized.append(text.lower().split())

        self.index = BM25Okapi(tokenized)
        self.approx_index_bytes = int(sum(len(t.encode("utf-8")) for t in self.texts))

    def search(self, query: str, topk: int) -> SearchResult:
        start = time.perf_counter()
        scores = self.index.get_scores(query.lower().split())
        order = np.argsort(scores)[::-1][:topk]
        latency_ms = (time.perf_counter() - start) * 1000.0
        ranked_ids = [self.ids[int(i)] for i in order]
        return SearchResult(ranked_ids=ranked_ids, latency_ms=latency_ms)


class DenseRetriever:
    def __init__(self, embeddings: np.ndarray, ids: list[str], index_cfg: dict[str, Any] | None = None) -> None:
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D matrix")
        if len(ids) != embeddings.shape[0]:
            raise ValueError("IDs length must match embedding rows")

        self.embeddings = embeddings.astype(np.float32, copy=False)
        self.ids = ids
        self.index_cfg = index_cfg or {}
        self.backend = str(self.index_cfg.get("backend", "flat"))

        self.faiss_index = None
        self.approx_index_bytes = int(self.embeddings.nbytes)

        if self.backend == "brute_force":
            return

        if faiss is None:
            self.backend = "brute_force"
            return

        d = self.embeddings.shape[1]
        try:
            if self.backend == "flat":
                index = faiss.IndexFlatIP(d)
                index.add(self.embeddings)
                self.faiss_index = index
            elif self.backend == "ivfpq":
                nlist = int(self.index_cfg.get("nlist", 256))
                m = int(self.index_cfg.get("m", 16))
                nbits = int(self.index_cfg.get("nbits", 8))

                # Keep index parameters valid for tiny smoke subsets.
                nlist = max(1, min(nlist, self.embeddings.shape[0]))
                m = max(1, min(m, d))

                quantizer = faiss.IndexFlatIP(d)
                index = faiss.IndexIVFPQ(quantizer, d, nlist, m, nbits, faiss.METRIC_INNER_PRODUCT)
                index.train(self.embeddings)
                index.add(self.embeddings)
                index.nprobe = min(int(self.index_cfg.get("nprobe", 16)), nlist)
                self.faiss_index = index
            elif self.backend == "hnsw":
                hnsw_m = int(self.index_cfg.get("hnsw_m", 32))
                index = faiss.IndexHNSWFlat(d, hnsw_m, faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efSearch = int(self.index_cfg.get("ef_search", 64))
                index.add(self.embeddings)
                self.faiss_index = index
            else:
                raise ValueError(f"Unsupported index backend: {self.backend}")
        except Exception:
            # Fallback keeps evaluation runnable when ANN params are invalid for small datasets.
            self.backend = "brute_force"
            self.faiss_index = None

        if self.faiss_index is not None:
            try:
                self.approx_index_bytes = int(len(faiss.serialize_index(self.faiss_index)))
            except Exception:
                self.approx_index_bytes = int(self.embeddings.nbytes)

    def search(self, query_embedding: np.ndarray, topk: int) -> SearchResult:
        start = time.perf_counter()

        if self.faiss_index is not None:
            q = query_embedding.astype(np.float32, copy=False).reshape(1, -1)
            _, idx = self.faiss_index.search(q, topk)
            ranked = [self.ids[int(i)] for i in idx[0] if i >= 0]
        else:
            scores = self.embeddings @ query_embedding.reshape(-1, 1)
            order = np.argsort(scores[:, 0])[::-1][:topk]
            ranked = [self.ids[int(i)] for i in order]

        latency_ms = (time.perf_counter() - start) * 1000.0
        return SearchResult(ranked_ids=ranked, latency_ms=latency_ms)
