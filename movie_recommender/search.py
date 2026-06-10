from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .catalog import load_catalog, load_dataset, prepare_catalog, save_catalog, sample_catalog
from .config import SETTINGS
from .embeddings import EmbeddingModel


# Single recommendation result returned by the search layer.
@dataclass
class SearchHit:
    movie_id: int
    title: str
    overview: str
    release_year: str
    vote_average: float
    popularity: float
    poster_path: str
    similarity: float


# Optional second-stage model that can re-order the initial embedding matches.
class OptionalReranker:
    # Store the configuration and lazily load the cross-encoder only when enabled.
    def __init__(self, enabled: bool, model_name: str) -> None:
        self.enabled = enabled
        self.model_name = model_name
        self._model = None
        if enabled:
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(model_name)
            except Exception:
                self._model = None

    @property
    # Report whether reranking is actually available in the current environment.
    def available(self) -> bool:
        return self._model is not None

    # Score the candidate rows and sort them by reranker confidence.
    def rerank(self, query: str, candidates: pd.DataFrame) -> pd.DataFrame:
        if not self.available or candidates.empty:
            return candidates

        pairs = [(query, f"{row.title}. {row.overview}") for row in candidates.itertuples()]
        scores = self._model.predict(pairs)
        ranked = candidates.copy()
        ranked["rerank_score"] = np.asarray(scores, dtype=np.float32)
        return ranked.sort_values(["rerank_score", "similarity"], ascending=False)


# In-memory semantic index backed by normalized embeddings.
class MovieIndex:
    # Validate the catalog and embedding matrix before storing them together.
    def __init__(self, catalog: pd.DataFrame, embeddings: np.ndarray, model_name: str) -> None:
        if len(catalog) != len(embeddings):
            raise ValueError("Catalog rows and embedding rows must match.")
        self.catalog = catalog.reset_index(drop=True)
        self.embeddings = embeddings.astype(np.float32, copy=False)
        self.model_name = model_name
        self.embedding_model = EmbeddingModel(model_name)
        self.reranker = OptionalReranker(SETTINGS.enable_reranker, SETTINGS.reranker_model_name)

    @classmethod
    # Build a full index from a dataset file on disk.
    def build(cls, dataset_path: Path, limit: int | None = None) -> "MovieIndex":
        raw = load_dataset_and_prepare(dataset_path, limit=limit)
        embeddings = EmbeddingModel().encode(raw["search_text"].tolist(), batch_size=64)
        return cls(raw, embeddings, SETTINGS.embedding_model_name)

    @classmethod
    # Build a small demo index when the full dataset is not present.
    def build_from_sample(cls) -> "MovieIndex":
        catalog = sample_catalog()
        embeddings = EmbeddingModel().encode(catalog["search_text"].tolist(), batch_size=16)
        return cls(catalog, embeddings, SETTINGS.embedding_model_name)

    # Persist the catalog, vector matrix, and metadata to the artifacts directory.
    def save(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_catalog(self.catalog, output_dir / "catalog.csv")
        np.save(output_dir / "embeddings.npy", self.embeddings)
        manifest = {
            "model_name": self.model_name,
            "rows": len(self.catalog),
            "embedding_dimensions": int(self.embeddings.shape[1]) if len(self.embeddings.shape) > 1 else 0,
        }
        (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    @classmethod
    # Reload the index from previously saved artifacts.
    def load(cls, input_dir: Path) -> "MovieIndex":
        catalog = load_catalog(input_dir / "catalog.csv")
        embeddings = np.load(input_dir / "embeddings.npy", mmap_mode="r")
        manifest_path = input_dir / "manifest.json"
        model_name = SETTINGS.embedding_model_name
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            model_name = manifest.get("model_name", model_name)
        return cls(catalog, embeddings, model_name)

    # Retrieve the most semantically similar movies for a free-form query.
    def search(self, query: str, top_k: int = 5, candidate_k: int = 50) -> list[SearchHit]:
        if not query.strip():
            return []
        if len(self.catalog) == 0:
            return []

        query_embedding = self.embedding_model.encode([query])[0]
        scores = self.embeddings @ query_embedding
        if len(scores) == 0:
            return []
        candidate_count = min(candidate_k, len(scores))
        if candidate_count <= 0:
            return []
        candidate_indices = np.argpartition(scores, -candidate_count)[-candidate_count:]
        candidate_scores = scores[candidate_indices]
        order = np.argsort(candidate_scores)[::-1]
        candidate_frame = self.catalog.iloc[candidate_indices[order]].copy()
        candidate_frame["similarity"] = candidate_scores[order]

        candidate_frame = self.reranker.rerank(query, candidate_frame)
        top = candidate_frame.head(top_k)
        return [
            SearchHit(
                movie_id=int(getattr(row, "id")),
                title=str(getattr(row, "title")),
                overview=str(getattr(row, "overview")),
                release_year=str(getattr(row, "release_year", "")),
                vote_average=float(getattr(row, "vote_average", 0.0)),
                popularity=float(getattr(row, "popularity", 0.0)),
                poster_path=str(getattr(row, "poster_path", "")),
                similarity=float(getattr(row, "similarity", 0.0)),
            )
            for row in top.itertuples(index=False)
        ]


# Load and prepare the dataset in one step for convenience.
def load_dataset_and_prepare(dataset_path: Path, limit: int | None = None) -> pd.DataFrame:
    raw = load_dataset(dataset_path, limit=limit)
    return prepare_catalog(raw)
