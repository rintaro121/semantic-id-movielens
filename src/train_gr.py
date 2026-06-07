import argparse
from pathlib import Path

import polars as pl
import torch
from torch.utils.data import DataLoader

from semantic_id_movielens.config import (
    GR_CHECKPOINT_PATH,
    MOVIE_PARQUET_PATH,
    RATINGS_CSV_PATH,
    RQVAE_CHECKPOINT_PATH,
    GRConfig,
    RQVAEConfig,
)

from semantic_id_movielens.data import (
    MovieEmbeddingDataset,
    MovieSequenceCollator,
    MovieSequenceDataset,
    SemanticIDTokenizer,
    append_dedup_token,
    build_user_histories,
    infer_semantic_ids,
    load_ratings,
    make_semantic_id_frame,
    make_sequence_samples,
    make_sid_lookup,
)
from semantic_id_movielens.models import RQVAE, SemanticIDDecoderOnlyRecommender
from semantic_id_movielens.utils import (
    build_sid_token_index,
    constrained_beam_search,
    get_device,
    greedy_generate_sid_tokens,
    move_batch_to_device,
    seed_everything,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--movie-parquet", type=Path, default=MOVIE_PARQUET_PATH)
    parser.add_argument("--ratings-path", type=Path, default=RATINGS_CSV_PATH)
    parser.add_argument("--rqvae-checkpoint", type=Path, default=RQVAE_CHECKPOINT_PATH)
    parser.add_argument("--output-path", type=Path, default=GR_CHECKPOINT_PATH)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min-rating", type=float, default=4.0)
    parser.add_argument("--min-user-interactions", type=int, default=2)
    parser.add_argument("--max-history-items", type=int, default=4)
    parser.add_argument("--max-train-samples", type=int, default=1_000_000)
    parser.add_argument("--num-examples", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--beam-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_rqvae(checkpoint_path, device):
    config = RQVAEConfig()
    model = RQVAE(
        input_dim=config.input_dim,
        hidden_dim=config.hidden_dim,
        latent_dim=config.latent_dim,
        num_codebooks=config.num_codebooks,
        codebook_size=config.codebook_size,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, config


def build_semantic_ids(movie_df, rqvae, rqvae_config, device):
    loader = DataLoader(MovieEmbeddingDataset(movie_df), batch_size=512, shuffle=False)
    raw_sid_rows = infer_semantic_ids(rqvae, loader, device)
    sid_rows, raw_sid_counts = append_dedup_token(raw_sid_rows)
    sid_length = rqvae_config.num_codebooks + 1
    semantic_id_df = make_semantic_id_frame(sid_rows, sid_length)
    sid_vocab_sizes = [
        int(semantic_id_df[f"sid_{idx}"].max()) + 1 for idx in range(sid_length)
    ]

    print(f"sid_vocab_sizes={sid_vocab_sizes}")
    print(f"num_collided_raw_sids={sum(c > 1 for c in raw_sid_counts.values()):,}")
    print(f"max_collision_size={max(raw_sid_counts.values()):,}")

    return semantic_id_df, sid_vocab_sizes, sid_length


def make_dataloaders(args, ratings_df, sid_by_movie_id, tokenizer):
    user_histories_df = build_user_histories(
        ratings_df,
        movie_ids=sid_by_movie_id.keys(),
        min_rating=args.min_rating,
        min_interactions=args.min_user_interactions,
    )
    train_samples, valid_samples, test_samples = make_sequence_samples(
        user_histories_df,
        max_history_items=args.max_history_items,
        max_train_samples=args.max_train_samples,
        seed=args.seed,
    )

    collator = MovieSequenceCollator(tokenizer)
    train_loader = DataLoader(
        MovieSequenceDataset(train_samples, tokenizer),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    valid_loader = DataLoader(
        MovieSequenceDataset(valid_samples, tokenizer),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        MovieSequenceDataset(test_samples, tokenizer),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    print(f"train={len(train_samples):,}")
    print(f"valid={len(valid_samples):,}")
    print(f"test={len(test_samples):,}")
    return train_loader, valid_loader, test_loader, test_samples


def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )

        optimizer.zero_grad()
        outputs["loss"].backward()
        optimizer.step()

        batch_size = batch["target_token_ids"].size(0)
        total_loss += outputs["loss"].item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


@torch.no_grad()
def evaluate(model, dataloader, tokenizer, device):
    model.eval()
    total_loss = 0.0
    total_hits = 0
    total_valid_sid = 0
    total_samples = 0

    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        pred_token_ids = greedy_generate_sid_tokens(
            model,
            batch["prompt_input_ids"],
            batch["prompt_attention_mask"],
            tokenizer,
        ).cpu()

        for pred_tokens, target_movie_id in zip(
            pred_token_ids.tolist(), batch["target_movie_ids"].cpu().tolist()
        ):
            candidate_movie_ids = tokenizer.decode_sid_token_ids(pred_tokens)
            total_valid_sid += int(bool(candidate_movie_ids))
            total_hits += int(target_movie_id in candidate_movie_ids)

        batch_size = batch["target_token_ids"].size(0)
        total_loss += outputs["loss"].item() * batch_size
        total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "hit_rate@1": total_hits / total_samples,
        "valid_sid_ratio": total_valid_sid / total_samples,
    }


def recommend_topk(
    model,
    sample,
    tokenizer,
    movie_ids_by_sid_tokens,
    prefix_to_next_tokens,
    device,
    top_k=5,
    beam_size=20,
):
    prompt_ids = torch.tensor(
        tokenizer.make_prompt_tokens(sample.history_movie_ids),
        dtype=torch.long,
        device=device,
    )
    beams = constrained_beam_search(
        model,
        prompt_ids,
        tokenizer,
        prefix_to_next_tokens,
        beam_size=beam_size,
    )

    recommendations = []
    seen_movie_ids = set()
    for sid_tokens, score in beams:
        for movie_id in movie_ids_by_sid_tokens.get(sid_tokens, []):
            if movie_id in seen_movie_ids:
                continue
            recommendations.append((movie_id, score, sid_tokens))
            seen_movie_ids.add(movie_id)
            if len(recommendations) >= top_k:
                return recommendations
    return recommendations


def print_qualitative_examples(
    model,
    movie_df,
    test_samples,
    tokenizer,
    sid_by_movie_id,
    device,
    num_examples=5,
    top_k=5,
    beam_size=20,
):
    if num_examples <= 0:
        return

    title_by_movie_id = dict(
        zip(movie_df["movie_id"].to_list(), movie_df["title"].to_list())
    )
    movie_ids_by_sid_tokens, prefix_to_next_tokens = build_sid_token_index(
        sid_by_movie_id, tokenizer, device
    )
    examples = sorted(
        test_samples, key=lambda sample: len(sample.history_movie_ids), reverse=True
    )[:num_examples]

    def title(movie_id):
        return title_by_movie_id.get(int(movie_id), f"<movie {int(movie_id)}>")

    for idx, sample in enumerate(examples, start=1):
        recommendations = recommend_topk(
            model,
            sample,
            tokenizer,
            movie_ids_by_sid_tokens,
            prefix_to_next_tokens,
            device,
            top_k=top_k,
            beam_size=beam_size,
        )

        print(f"==== example {idx} user_id={sample.user_id} ====")
        print("[history]")
        for movie_id in sample.history_movie_ids[-5:]:
            print(f"  - {title(movie_id)}")
        print(f"[target] {title(sample.target_movie_id)}")
        print(f"[top-{top_k}]")
        for rank, (movie_id, score, sid_tokens) in enumerate(recommendations, start=1):
            mark = " <- target" if movie_id == sample.target_movie_id else ""
            print(f"  {rank:2d}. {title(movie_id)} score={score:.3f} sid={sid_tokens}{mark}")
        print()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = get_device()

    movie_df = pl.read_parquet(args.movie_parquet)
    ratings_df = load_ratings(args.ratings_path)

    rqvae, rqvae_config = load_rqvae(args.rqvae_checkpoint, device)
    semantic_id_df, sid_vocab_sizes, sid_length = build_semantic_ids(
        movie_df, rqvae, rqvae_config, device
    )
    sid_by_movie_id = make_sid_lookup(semantic_id_df, sid_length)
    tokenizer = SemanticIDTokenizer(sid_by_movie_id, sid_vocab_sizes)

    train_loader, valid_loader, test_loader, test_samples = make_dataloaders(
        args, ratings_df, sid_by_movie_id, tokenizer
    )

    gr_config = GRConfig(max_history_items=args.max_history_items)
    max_seq_len = 1 + args.max_history_items * sid_length + 1 + sid_length + 1
    model = SemanticIDDecoderOnlyRecommender(
        vocab_size=tokenizer.vocab_size,
        pad_token_id=tokenizer.pad_token_id,
        hidden_dim=gr_config.hidden_dim,
        num_layers=gr_config.num_layers,
        num_heads=gr_config.num_heads,
        dropout=gr_config.dropout,
        max_seq_len=max_seq_len,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_valid_loss = float("inf")
    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        valid_metrics = evaluate(model, valid_loader, tokenizer, device)

        if valid_metrics["loss"] < best_valid_loss:
            best_valid_loss = valid_metrics["loss"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_valid_loss": best_valid_loss,
                    "sid_vocab_sizes": sid_vocab_sizes,
                    "sid_length": sid_length,
                    "vocab_size": tokenizer.vocab_size,
                    "max_seq_len": max_seq_len,
                    "max_history_items": args.max_history_items,
                },
                args.output_path,
            )

        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_loss:.6f} "
            f"valid_loss={valid_metrics['loss']:.6f} "
            f"valid_hit_rate@1={valid_metrics['hit_rate@1']:.6f} "
            f"valid_sid_ratio={valid_metrics['valid_sid_ratio']:.6f}"
        )

    test_metrics = evaluate(model, test_loader, tokenizer, device)
    print(
        f"test_loss={test_metrics['loss']:.6f} "
        f"test_hit_rate@1={test_metrics['hit_rate@1']:.6f} "
        f"test_valid_sid_ratio={test_metrics['valid_sid_ratio']:.6f}"
    )
    print_qualitative_examples(
        model,
        movie_df,
        test_samples,
        tokenizer,
        sid_by_movie_id,
        device,
        num_examples=args.num_examples,
        top_k=args.top_k,
        beam_size=args.beam_size,
    )
    print(f"saved to: {args.output_path}")


if __name__ == "__main__":
    main()
