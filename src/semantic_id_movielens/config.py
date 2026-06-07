from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RQVAEConfig:
    input_dim: int = 384
    hidden_dim: int = 256
    latent_dim: int = 64
    num_codebooks: int = 3
    codebook_size: int = 128


@dataclass(frozen=True)
class GRConfig:
    hidden_dim: int = 64
    num_layers: int = 2
    num_heads: int = 2
    dropout: float = 0.2
    max_history_items: int = 4


DATASET_DIR = Path("dataset/ml-32m")
MOVIES_CSV_PATH = DATASET_DIR / "movies.csv"
RATINGS_CSV_PATH = DATASET_DIR / "ratings.csv"
MOVIE_PARQUET_PATH = DATASET_DIR / "movie.parquet"

ARTIFACT_DIR = Path("artifacts")
RQVAE_CHECKPOINT_PATH = ARTIFACT_DIR / "best_rqvae.pt"
GR_CHECKPOINT_PATH = ARTIFACT_DIR / "best_generative_recommender.pt"

