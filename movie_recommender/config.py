from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


# Resolve the repository root once so other paths can be derived from it.
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# Read a path from the environment when present, otherwise use the default path.
def _env_path(name: str, default: Path) -> Path:
    raw_value = os.getenv(name)
    return Path(raw_value).expanduser() if raw_value else default


@dataclass(frozen=True)
# Centralized application settings and filesystem locations.
class Settings:
    project_root: Path = PROJECT_ROOT
    artifacts_dir: Path = _env_path("MOVIE_RECOMMENDER_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")
    raw_data_dir: Path = _env_path("MOVIE_RECOMMENDER_RAW_DATA_DIR", PROJECT_ROOT / "data" / "raw")
    processed_data_dir: Path = _env_path("MOVIE_RECOMMENDER_PROCESSED_DATA_DIR", PROJECT_ROOT / "data" / "processed")
    embedding_model_name: str = os.getenv("MOVIE_RECOMMENDER_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    reranker_model_name: str = os.getenv("MOVIE_RECOMMENDER_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    dataset_filename: str = os.getenv("MOVIE_RECOMMENDER_DATASET_FILENAME", "tmdb_movies.csv")
    max_dataset_rows: int | None = int(os.getenv("MOVIE_RECOMMENDER_MAX_ROWS", "0")) or None
    enable_reranker: bool = os.getenv("MOVIE_RECOMMENDER_ENABLE_RERANKER", "0") == "1"

    @property
    # The primary dataset path used by the build and recommendation commands.
    def dataset_path(self) -> Path:
        return Path(os.getenv("MOVIE_RECOMMENDER_DATASET_PATH", str(self.raw_data_dir / self.dataset_filename)))

    @property
    # Cached catalog produced during index building.
    def catalog_path(self) -> Path:
        return self.artifacts_dir / "catalog.csv"

    @property
    # Saved embedding matrix used for semantic search.
    def embeddings_path(self) -> Path:
        return self.artifacts_dir / "embeddings.npy"

    @property
    # Small metadata file that records the index configuration.
    def manifest_path(self) -> Path:
        return self.artifacts_dir / "manifest.json"


# Shared singleton settings instance imported by the application modules.
SETTINGS = Settings()
