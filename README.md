# Movie Mind

Movie Mind is an AI-powered  movie recommender. A user types a plot idea, mood, or theme, and the app returns the five most relevant movies from the TMDB movie catalog.

## How It Works

1. The TMDB movie metadata is cleaned and converted into a single searchable text field per movie.
2. A SentenceTransformer model turns each movie and each user query into an embedding vector.
3. The vectors are compared with cosine similarity to retrieve the best candidates.
4. An optional cross-encoder reranker can refine the top candidates before the final output.
5. The Gradio UI shows the top 5 recommendations with title, overview, year, rating, poster, and similarity score.

## Repository Structure

The main application lives in the `movie_recommender` package. The CLI is exposed through `python -m movie_recommender` and the `movie-recommender` console script.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

## Dataset Setup

Download the TMDB Movies Dataset from Kaggle:

https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies/data

Place the CSV file at `data/raw/tmdb_movies.csv`, or set `MOVIE_RECOMMENDER_DATASET_PATH` to your file location.

The project expects these fields when available:

- `title`
- `overview`
- `genres`
- `keywords`
- `tagline`
- `release_date`
- `vote_average`
- `popularity`
- `poster_path`

## Environment Variables

Copy `.env.example` and adjust it if needed.

- `MOVIE_RECOMMENDER_DATASET_PATH`: Path to the TMDB CSV file.
- `MOVIE_RECOMMENDER_ARTIFACTS_DIR`: Directory for cached embeddings and the cleaned catalog.
- `MOVIE_RECOMMENDER_EMBEDDING_MODEL`: SentenceTransformer model used for embeddings.
- `MOVIE_RECOMMENDER_RERANKER_MODEL`: Optional reranker model.
- `MOVIE_RECOMMENDER_ENABLE_RERANKER`: Set to `1` to enable reranking.
- `MOVIE_RECOMMENDER_MAX_ROWS`: Optional limit for testing on a smaller subset.

## Model Download

The first run will download the embedding model automatically if it is not already cached. To warm the cache explicitly, run:

```bash
python -m movie_recommender warmup
```

If you use a machine without internet access, pre-download the model on a networked machine and copy the Hugging Face cache to the VM.

## Generate Embeddings

Build the cleaned movie catalog and embedding matrix from the TMDB dataset:

```bash
python -m movie_recommender build-index --dataset data/raw/tmdb_movies.csv --output artifacts
```

For a smaller smoke-test run, add a row limit:

```bash
python -m movie_recommender build-index --dataset data/raw/tmdb_movies.csv --limit 20000
```

This creates:

- `artifacts/catalog.csv`
- `artifacts/embeddings.npy`
- `artifacts/manifest.json`

## Build the Search Index

The search index is the normalized embedding matrix saved in `artifacts/embeddings.npy`. It is queried with cosine similarity at runtime. Rebuild it whenever the dataset or embedding model changes.

## Start the Application

```bash
python -m movie_recommender serve
```

By default, the app runs on `http://127.0.0.1:7860`.

## Example Usage

Try inputs such as:

- `A lonely astronaut stranded in space trying to save humanity.`
- `A dark psychological thriller where reality slowly breaks apart.`
- `A heartwarming story about friendship and time travel.`

You can also use the terminal mode:

```bash
python -m movie_recommender query "A lonely astronaut stranded in space trying to save humanity."
```

## Demo Mode

If the dataset has not been downloaded yet, the app falls back to a tiny built-in demo catalog so the UI and recommendation flow can still be demonstrated.
