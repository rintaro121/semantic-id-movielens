import argparse
from pathlib import Path

import polars as pl
from sentence_transformers import SentenceTransformer

from semantic_id_movielens.config import MOVIE_PARQUET_PATH, MOVIES_CSV_PATH
from semantic_id_movielens.data import add_movie_text, load_movies


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--movies-path", type=Path, default=MOVIES_CSV_PATH)
    parser.add_argument("--output-path", type=Path, default=MOVIE_PARQUET_PATH)
    parser.add_argument(
        "--model-name", type=str, default="sentence-transformers/all-MiniLM-L6-v2"
    )
    parser.add_argument("--batch-size", type=int, default=256)
    return parser.parse_args()


def main():
    args = parse_args()
    movie_df = add_movie_text(load_movies(args.movies_path))

    model = SentenceTransformer(args.model_name)
    embeddings = model.encode(
        movie_df["input_text"].to_list(),
        batch_size=args.batch_size,
        show_progress_bar=True,
    )

    movie_df = movie_df.with_columns(
        pl.Series("embeddings", embeddings.astype("float32"))
    )
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    movie_df.write_parquet(args.output_path)

    print(f"movies: {len(movie_df):,}")
    print(f"saved to: {args.output_path}")


if __name__ == "__main__":
    main()

