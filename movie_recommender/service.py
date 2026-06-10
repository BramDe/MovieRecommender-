from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import SETTINGS
from .search import MovieIndex, SearchHit


# Presentation-friendly recommendation row returned to the UI and CLI.
@dataclass
class RecommendationRow:
    title: str
    overview: str
    release_year: str
    rating: float
    popularity: float
    poster_url: str
    similarity: float


# High-level orchestration layer that owns index loading and result formatting.
class MovieRecommendationService:
    # Hold onto the prepared index so the UI and CLI can query it repeatedly.
    def __init__(self, index: MovieIndex) -> None:
        self.index = index

    @classmethod
    # Prefer persisted artifacts, otherwise fall back to the built-in sample catalog.
    def from_artifacts(cls, artifacts_dir: Path | None = None) -> "MovieRecommendationService":
        base_dir = artifacts_dir or SETTINGS.artifacts_dir
        if (base_dir / "catalog.csv").exists() and (base_dir / "embeddings.npy").exists():
            index = MovieIndex.load(base_dir)
        else:
            index = MovieIndex.build_from_sample()
        return cls(index)

    @classmethod
    # Build the service directly from a CSV dataset path.
    def from_dataset(cls, dataset_path: Path, limit: int | None = None) -> "MovieRecommendationService":
        return cls(MovieIndex.build(dataset_path, limit=limit))

    # Convert raw hits into rows that are easy for the UI to render.
    def recommend(self, query: str, top_k: int = 5) -> list[RecommendationRow]:
        hits = self.index.search(query, top_k=top_k)
        return [
            RecommendationRow(
                title=hit.title,
                overview=hit.overview,
                release_year=hit.release_year,
                rating=hit.vote_average,
                popularity=hit.popularity,
                poster_url=self._poster_url(hit.poster_path),
                similarity=hit.similarity,
            )
            for hit in hits
        ]

    @staticmethod
    # Normalize TMDB poster paths into full image URLs when available.
    def _poster_url(poster_path: str) -> str:
        cleaned = poster_path.strip()
        if not cleaned:
            return ""
        if cleaned.startswith("http"):
            return cleaned
        return f"https://image.tmdb.org/t/p/w342{cleaned}"
