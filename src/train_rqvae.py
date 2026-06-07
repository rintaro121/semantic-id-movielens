import argparse
from pathlib import Path

import polars as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from semantic_id_movielens.config import MOVIE_PARQUET_PATH, RQVAE_CHECKPOINT_PATH
from semantic_id_movielens.data import EmbeddingOnlyDataset
from semantic_id_movielens.models import RQVAE
from semantic_id_movielens.utils import get_device, seed_everything


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie-parquet", type=Path, default=MOVIE_PARQUET_PATH)
    parser.add_argument("--output-path", type=Path, default=RQVAE_CHECKPOINT_PATH)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rq-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def run_epoch(model, dataloader, device, optimizer=None, rq_weight=0.1):
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_recon = 0.0
    total_rq = 0.0
    total_samples = 0

    for x in dataloader:
        x = x.float().to(device)

        with torch.set_grad_enabled(is_train):
            x_hat, _, rq_loss = model(x)
            recon_loss = F.mse_loss(x_hat, x)
            loss = recon_loss + rq_weight * rq_loss

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        total_recon += recon_loss.item() * batch_size
        total_rq += rq_loss.item() * batch_size
        total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "recon": total_recon / total_samples,
        "rq": total_rq / total_samples,
    }


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = get_device()

    movie_df = pl.read_parquet(args.movie_parquet)
    dataset = EmbeddingOnlyDataset(movie_df)

    train_size = int(len(dataset) * 0.8)
    valid_size = len(dataset) - train_size
    train_dataset, valid_dataset = random_split(
        dataset,
        [train_size, valid_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size)

    model = RQVAE().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_valid_loss = float("inf")
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, device, optimizer=optimizer, rq_weight=args.rq_weight
        )
        valid_metrics = run_epoch(
            model, valid_loader, device, optimizer=None, rq_weight=args.rq_weight
        )

        if valid_metrics["loss"] < best_valid_loss:
            best_valid_loss = valid_metrics["loss"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_valid_loss": best_valid_loss,
                    "rq_weight": args.rq_weight,
                },
                args.output_path,
            )

        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_metrics['loss']:.6f} "
            f"train_recon={train_metrics['recon']:.6f} "
            f"valid_loss={valid_metrics['loss']:.6f} "
            f"valid_recon={valid_metrics['recon']:.6f}"
        )

    print(f"saved to: {args.output_path}")


if __name__ == "__main__":
    main()

