import json
from pathlib import Path
from typing import List, Tuple

import numpy as np


class SemanticFallback:
    """
    Semantic search fallback using pre-computed embeddings.
    """

    def __init__(self, cache_file: str = "industry_embeddings.json"):
        cache_path = Path(cache_file)
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Embeddings cache not found: {cache_file}. "
                "Generate/copy the cache file before using semantic fallback."
            )

        with cache_path.open("r", encoding="utf-8") as f:
            cache = json.load(f)

        self.metadata = cache["metadata"]
        self.industry_values = list(cache["industry_values"])
        self.embeddings = np.asarray(cache["embeddings"], dtype=np.float32)

        self.normalized = bool(self.metadata.get("normalized", False))
        if not self.normalized:
            norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
            self.embeddings = self.embeddings / (norms + 1e-12)
            self.normalized = True

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 50,
        threshold: float = 0.5,
    ) -> List[Tuple[str, float]]:
        query_emb = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query_emb.size != self.embeddings.shape[1]:
            raise ValueError(
                f"Query embedding dimension mismatch: got {query_emb.size}, "
                f"expected {self.embeddings.shape[1]}"
            )

        query_emb = query_emb / (np.linalg.norm(query_emb) + 1e-12)
        similarities = self.embeddings @ query_emb
        top_indices = np.argsort(-similarities)[: max(1, int(top_k))]

        return [
            (self.industry_values[idx], float(similarities[idx]))
            for idx in top_indices
            if similarities[idx] >= float(threshold)
        ]

    def search_batch(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 50,
        threshold: float = 0.5,
    ) -> List[List[Tuple[str, float]]]:
        query_embs = np.asarray(query_embeddings, dtype=np.float32)
        if query_embs.ndim != 2 or query_embs.shape[1] != self.embeddings.shape[1]:
            raise ValueError(
                "Query embeddings must be shape [batch_size, embedding_dim] "
                f"with embedding_dim={self.embeddings.shape[1]}"
            )

        norms = np.linalg.norm(query_embs, axis=1, keepdims=True)
        query_embs = query_embs / (norms + 1e-12)
        similarities = query_embs @ self.embeddings.T

        all_matches: List[List[Tuple[str, float]]] = []
        for i in range(similarities.shape[0]):
            sim_row = similarities[i]
            top_indices = np.argsort(-sim_row)[: max(1, int(top_k))]
            matches = [
                (self.industry_values[idx], float(sim_row[idx]))
                for idx in top_indices
                if sim_row[idx] >= float(threshold)
            ]
            all_matches.append(matches)
        return all_matches

    def get_embedding_dimension(self) -> int:
        return int(self.embeddings.shape[1])

    def get_metadata(self) -> dict:
        return dict(self.metadata)
