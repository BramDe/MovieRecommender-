from __future__ import annotations

import argparse
from pathlib import Path

from .config import SETTINGS
from .service import MovieRecommendationService
from .ui import build_app


# Define the command-line interface for building, querying, serving, and warming up models.
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI-powered movie recommender")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Build the cached index and embedding files from a TMDB CSV.
    build_parser = subparsers.add_parser("build-index", help="Generate embeddings and cache the search index")
    build_parser.add_argument("--dataset", type=Path, default=SETTINGS.dataset_path, help="Path to the TMDB CSV file")
    build_parser.add_argument("--limit", type=int, default=SETTINGS.max_dataset_rows, help="Optional row limit for smoke tests")
    build_parser.add_argument("--output", type=Path, default=SETTINGS.artifacts_dir, help="Directory for cached artifacts")

    # Launch the Gradio UI for interactive recommendations.
    serve_parser = subparsers.add_parser("serve", help="Launch the Gradio app")
    serve_parser.add_argument("--artifacts", type=Path, default=SETTINGS.artifacts_dir, help="Directory with the cached index")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=7860)

    # Print recommendation results directly in the terminal.
    query_parser = subparsers.add_parser("query", help="Print recommendations in the terminal")
    query_parser.add_argument("text", help="User description")
    query_parser.add_argument("--artifacts", type=Path, default=SETTINGS.artifacts_dir)
    query_parser.add_argument("--top-k", type=int, default=5)

    # Download and cache the embedding model ahead of time.
    warmup_parser = subparsers.add_parser("warmup", help="Download the embedding models")
    warmup_parser.add_argument("--artifacts", type=Path, default=SETTINGS.artifacts_dir)

    return parser


# Dispatch the selected command and keep the behavior small and explicit.
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "build-index":
        # Use the real dataset when it exists, otherwise reuse the sample fallback.
        if args.dataset.exists():
            service = MovieRecommendationService.from_dataset(args.dataset, limit=args.limit)
        else:
            service = MovieRecommendationService.from_artifacts()
        service.index.save(args.output)
        print(f"Saved index with {len(service.index.catalog)} rows to {args.output}")
        return 0

    if args.command == "serve":
        # Load the saved index and hand it to the UI layer.
        service = MovieRecommendationService.from_artifacts(args.artifacts)
        demo = build_app(service)
        demo.launch(server_name=args.host, server_port=args.port)
        return 0

    if args.command == "query":
        # Render a compact text report for command-line usage.
        service = MovieRecommendationService.from_artifacts(args.artifacts)
        for rank, row in enumerate(service.recommend(args.text, top_k=args.top_k), start=1):
            print(f"{rank}. {row.title} ({row.release_year}) | rating={row.rating:.1f} | similarity={row.similarity:.3f}")
            print(f"   {row.overview}")
        return 0

    if args.command == "warmup":
        # Load the embedding model once so later runs start faster.
        from .embeddings import EmbeddingModel

        _ = EmbeddingModel().model
        print("Embedding model is ready.")
        return 0

    return parser.print_help() or 0


if __name__ == "__main__":
    raise SystemExit(main())
