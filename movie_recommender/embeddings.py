from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import numpy as np
from sentence_transformers import SentenceTransformer

from .config import SETTINGS


# Thin wrapper around SentenceTransformer so the rest of the app has one embedding API.
@dataclass
class EmbeddingModel:
    model_name: str = SETTINGS.embedding_model_name

    @property
    # Lazily load the model so startup stays fast until embeddings are actually needed.
    def model(self) -> SentenceTransformer:
        return _load_sentence_model(self.model_name)

    # Encode text batches into normalized float32 vectors for cosine-style search.
    def encode(self, texts: Iterable[str], batch_size: int = 32) -> np.ndarray:
        model = self.model
        embeddings = model.encode(
            list(texts),
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embeddings.astype(np.float32, copy=False)


    # Cache model instances so repeated runs do not reload the same weights.
@lru_cache(maxsize=4)
def _load_sentence_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)
