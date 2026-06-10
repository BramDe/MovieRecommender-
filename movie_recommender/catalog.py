from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd


# Columns pulled from the TMDB export when available.
OPTIONAL_COLUMNS = (
    "id",
    "title",
    "overview",
    "genres",
    "keywords",
    "tagline",
    "release_date",
    "vote_average",
    "popularity",
    "poster_path",
)


# Normalize a raw value into a clean string for downstream text processing.
def _coerce_text(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() == "nan" else text


# Convert TMDB-style JSON-ish genre and keyword fields into readable text.
def _parse_collection(value: object) -> str:
    text = _coerce_text(value)
    if not text:
        return ""
    try:
        parsed = json.loads(text)
    except Exception:
        try:
            parsed = ast.literal_eval(text)
        except Exception:
            return text.replace("|", " ")

    if isinstance(parsed, list):
        values: list[str] = []
        for item in parsed:
            if isinstance(item, dict):
                name = item.get("name") or item.get("title") or item.get("keyword")
                if name:
                    values.append(str(name))
            else:
                values.append(str(item))
        return ", ".join(values)

    if isinstance(parsed, dict):
        for key in ("name", "title", "keyword"):
            if parsed.get(key):
                return str(parsed[key])
        return text

    return str(parsed)


# Build the combined text field that the embedding model consumes.
def _build_search_text(row: pd.Series) -> str:
    parts = [
        _coerce_text(row.get("title")),
        _coerce_text(row.get("tagline")),
        _coerce_text(row.get("overview")),
        _coerce_text(row.get("genres")),
        _coerce_text(row.get("keywords")),
    ]
    return " ".join(part for part in parts if part)


# Load only the columns that exist in the source CSV and optionally trim the rows.
def load_dataset(dataset_path: Path, limit: int | None = None) -> pd.DataFrame:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    preview = pd.read_csv(dataset_path, nrows=0)
    available_columns = [column for column in OPTIONAL_COLUMNS if column in preview.columns]
    if not available_columns:
        raise ValueError("The dataset does not contain the expected TMDB columns.")

    data = pd.read_csv(dataset_path, usecols=available_columns, low_memory=False)
    if limit is not None:
        data = data.head(limit)
    return data


# Clean and standardize the TMDB dataset into the format used by the index.
def prepare_catalog(data: pd.DataFrame) -> pd.DataFrame:
    prepared = data.copy()

    if "genres" in prepared.columns:
        prepared["genres"] = prepared["genres"].map(_parse_collection)
    else:
        prepared["genres"] = ""

    if "keywords" in prepared.columns:
        prepared["keywords"] = prepared["keywords"].map(_parse_collection)
    else:
        prepared["keywords"] = ""

    for column in ("title", "overview", "tagline", "release_date", "poster_path"):
        if column not in prepared.columns:
            prepared[column] = ""
        prepared[column] = prepared[column].map(_coerce_text)

    for column in ("vote_average", "popularity"):
        if column not in prepared.columns:
            prepared[column] = 0.0
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce").fillna(0.0)

    if "id" not in prepared.columns:
        prepared["id"] = range(len(prepared))

    prepared = prepared.loc[prepared["title"].str.len() > 0].copy()
    prepared["search_text"] = prepared.apply(_build_search_text, axis=1)
    prepared["release_year"] = prepared["release_date"].str[:4].replace("", "Unknown")
    prepared.reset_index(drop=True, inplace=True)
    return prepared[["id", "title", "overview", "genres", "keywords", "tagline", "release_date", "release_year", "vote_average", "popularity", "poster_path", "search_text"]]


# Small fallback catalog so the UI can still be demonstrated without the full dataset.
def sample_catalog() -> pd.DataFrame:
    sample_rows = [
        {
            "id": 1,
            "title": "Orbit of Hope",
            "overview": "A stranded astronaut searches for a way home while the crew on Earth races against time.",
            "genres": "Science Fiction, Drama",
            "keywords": "space, isolation, rescue",
            "tagline": "Some missions are bigger than survival.",
            "release_date": "2024-05-10",
            "vote_average": 7.8,
            "popularity": 82.0,
            "poster_path": "",
        },
        {
            "id": 2,
            "title": "Fractured Mirrors",
            "overview": "A detective investigates a case where memories rewrite themselves every time the truth gets closer.",
            "genres": "Thriller, Mystery",
            "keywords": "psychological, reality, investigation",
            "tagline": "Nothing stays broken in the same way twice.",
            "release_date": "2023-10-14",
            "vote_average": 7.4,
            "popularity": 74.0,
            "poster_path": "",
        },
        {
            "id": 3,
            "title": "Second Sunrise",
            "overview": "Two old friends discover a diary that lets them relive a single week and choose different futures.",
            "genres": "Drama, Fantasy",
            "keywords": "friendship, time travel, choice",
            "tagline": "The smallest week can change everything.",
            "release_date": "2022-02-18",
            "vote_average": 8.1,
            "popularity": 61.0,
            "poster_path": "",
        },
        {
            "id": 4,
            "title": "Neon Harbor",
            "overview": "A music producer gets pulled into a citywide conspiracy after a midnight show goes wrong.",
            "genres": "Crime, Drama",
            "keywords": "nightlife, conspiracy, music",
            "tagline": "The city has a pulse. It just skips a beat.",
            "release_date": "2021-08-27",
            "vote_average": 6.9,
            "popularity": 55.0,
            "poster_path": "",
        },
        {
            "id": 5,
            "title": "Paper Planets",
            "overview": "A shy engineer builds a machine that folds paper models into tiny simulated worlds.",
            "genres": "Animation, Family",
            "keywords": "inventor, wonder, friendship",
            "tagline": "Small worlds can still hold big dreams.",
            "release_date": "2020-11-03",
            "vote_average": 7.6,
            "popularity": 48.0,
            "poster_path": "",
        },
    ]
    return prepare_catalog(pd.DataFrame(sample_rows))


# Persist the cleaned catalog to disk alongside the embedding artifacts.
def save_catalog(catalog: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(output_path, index=False)


# Reload the saved catalog from the artifacts directory.
def load_catalog(catalog_path: Path) -> pd.DataFrame:
    return pd.read_csv(catalog_path, low_memory=False)
