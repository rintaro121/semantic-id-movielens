from collections import defaultdict
from dataclasses import dataclass
from io import StringIO
import random

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset


def _read_dat(path, columns):
    text = path.read_text(encoding="ISO-8859-1").replace("::", "\t")
    return pl.read_csv(StringIO(text), separator="\t", has_header=False, new_columns=columns)


def _rename_existing(df, mapping):
    return df.rename({old: new for old, new in mapping.items() if old in df.columns})


def load_movies(path):
    if path.suffix == ".dat":
        return _read_dat(path, ["movie_id", "title", "genres"])

    return _rename_existing(pl.read_csv(path), {"movieId": "movie_id"})


def load_ratings(path):
    if path.suffix == ".dat":
        return _read_dat(path, ["user_id", "movie_id", "rating", "timestamp"])

    return _rename_existing(
        pl.read_csv(path), {"userId": "user_id", "movieId": "movie_id"}
    )


def add_movie_text(movie_df):
    return movie_df.with_columns(
        ("Title: " + pl.col("title") + ", Genres: " + pl.col("genres")).alias(
            "input_text"
        )
    )


class MovieEmbeddingDataset(Dataset):
    def __init__(self, movie_df):
        self.movie_ids = movie_df["movie_id"].to_list()
        self.embeddings = [
            np.asarray(value, dtype=np.float32)
            for value in movie_df["embeddings"].to_list()
        ]

    def __len__(self):
        return len(self.movie_ids)

    def __getitem__(self, idx):
        return self.movie_ids[idx], torch.tensor(self.embeddings[idx])


class EmbeddingOnlyDataset(Dataset):
    def __init__(self, movie_df):
        self.embeddings = [
            np.asarray(value, dtype=np.float32)
            for value in movie_df["embeddings"].to_list()
        ]

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, idx):
        return torch.tensor(self.embeddings[idx])


@torch.no_grad()
def infer_semantic_ids(model, dataloader, device):
    rows = []
    model.eval()
    for movie_ids, embeddings in dataloader:
        embeddings = embeddings.float().to(device)
        _, codes, _ = model(embeddings)
        for movie_id, code in zip(movie_ids, codes.cpu().numpy()):
            rows.append((int(movie_id), tuple(int(x) for x in code)))
    return rows


def append_dedup_token(raw_sid_rows):
    seen = defaultdict(int)
    rows = []
    for movie_id, raw_sid in raw_sid_rows:
        dedup_token = seen[raw_sid]
        seen[raw_sid] += 1
        rows.append((movie_id, raw_sid + (dedup_token,)))
    return rows, seen


def make_semantic_id_frame(sid_rows, sid_length):
    return pl.DataFrame(
        {
            "movie_id": [movie_id for movie_id, _ in sid_rows],
            **{
                f"sid_{idx}": [semantic_id[idx] for _, semantic_id in sid_rows]
                for idx in range(sid_length)
            },
            "semantic_id": [list(semantic_id) for _, semantic_id in sid_rows],
        }
    )


def make_sid_lookup(semantic_id_df, sid_length):
    return {
        int(row["movie_id"]): tuple(
            int(row[f"sid_{idx}"]) for idx in range(sid_length)
        )
        for row in semantic_id_df.iter_rows(named=True)
    }


@dataclass(frozen=True)
class SequenceSample:
    user_id: int
    history_movie_ids: tuple[int, ...]
    target_movie_id: int


def build_user_histories(ratings_df, movie_ids, min_rating=4, min_interactions=2):
    return (
        ratings_df.filter(pl.col("rating") >= min_rating)
        .filter(pl.col("movie_id").is_in(set(movie_ids)))
        .sort(["user_id", "timestamp"])
        .group_by("user_id", maintain_order=True)
        .agg(pl.col("movie_id").alias("movie_ids"))
        .filter(pl.col("movie_ids").list.len() >= min_interactions)
    )


def make_sequence_samples(
    user_histories_df,
    max_history_items,
    max_train_samples=None,
    seed=42,
):
    train_samples = []
    valid_samples = []
    test_samples = []

    for row in user_histories_df.iter_rows(named=True):
        user_id = int(row["user_id"])
        movie_ids = [int(movie_id) for movie_id in row["movie_ids"]]

        valid_target_idx = len(movie_ids) - 2
        test_target_idx = len(movie_ids) - 1

        for target_idx in range(1, valid_target_idx):
            start_idx = max(0, target_idx - max_history_items)
            train_samples.append(
                SequenceSample(
                    user_id=user_id,
                    history_movie_ids=tuple(movie_ids[start_idx:target_idx]),
                    target_movie_id=movie_ids[target_idx],
                )
            )

        valid_start_idx = max(0, valid_target_idx - max_history_items)
        test_start_idx = max(0, test_target_idx - max_history_items)
        valid_samples.append(
            SequenceSample(
                user_id,
                tuple(movie_ids[valid_start_idx:valid_target_idx]),
                movie_ids[valid_target_idx],
            )
        )
        test_samples.append(
            SequenceSample(
                user_id,
                tuple(movie_ids[test_start_idx:test_target_idx]),
                movie_ids[test_target_idx],
            )
        )

    if max_train_samples is not None and len(train_samples) > max_train_samples:
        rng = random.Random(seed)
        train_samples = rng.sample(train_samples, max_train_samples)

    return train_samples, valid_samples, test_samples


class SemanticIDTokenizer:
    def __init__(self, sid_by_movie_id, sid_vocab_sizes):
        self.sid_by_movie_id = sid_by_movie_id
        self.sid_vocab_sizes = sid_vocab_sizes
        self.sid_length = len(sid_vocab_sizes)

        self.pad_token_id = 0
        self.bos_token_id = 1
        self.target_bos_token_id = 2
        self.eos_token_id = 3

        offsets = []
        offset = 4
        for vocab_size in sid_vocab_sizes:
            offsets.append(offset)
            offset += vocab_size
        self.sid_offsets = offsets
        self.vocab_size = offset

        self.movie_ids_by_sid = defaultdict(list)
        for movie_id, semantic_id in sid_by_movie_id.items():
            self.movie_ids_by_sid[tuple(int(x) for x in semantic_id)].append(movie_id)

    def sid_value_to_token(self, sid_idx, sid_value):
        return self.sid_offsets[sid_idx] + int(sid_value)

    def token_to_sid_value(self, sid_idx, token_id):
        sid_value = int(token_id) - self.sid_offsets[sid_idx]
        if sid_value < 0 or sid_value >= self.sid_vocab_sizes[sid_idx]:
            return None
        return sid_value

    def encode_sid(self, semantic_id):
        return [
            self.sid_value_to_token(sid_idx, sid_value)
            for sid_idx, sid_value in enumerate(semantic_id)
        ]

    def decode_sid_tokens(self, sid_token_ids):
        if len(sid_token_ids) != self.sid_length:
            return None

        sid_values = []
        for sid_idx, token_id in enumerate(sid_token_ids):
            sid_value = self.token_to_sid_value(sid_idx, token_id)
            if sid_value is None:
                return None
            sid_values.append(sid_value)
        return tuple(sid_values)

    def encode_item_tokens(self, movie_id):
        return self.encode_sid(self.sid_by_movie_id[int(movie_id)])

    def encode_history_tokens(self, movie_ids):
        token_ids = []
        for movie_id in movie_ids:
            token_ids.extend(self.encode_item_tokens(movie_id))
        return token_ids

    def make_prompt_tokens(self, history_movie_ids):
        return [
            self.bos_token_id,
            *self.encode_history_tokens(history_movie_ids),
            self.target_bos_token_id,
        ]

    def make_target_tokens(self, target_movie_id):
        return [*self.encode_item_tokens(target_movie_id), self.eos_token_id]

    def decode_sid_token_ids(self, sid_token_ids):
        sid = self.decode_sid_tokens(sid_token_ids)
        if sid is None:
            return []
        return self.movie_ids_by_sid.get(sid, [])


class MovieSequenceDataset(Dataset):
    def __init__(self, samples, tokenizer):
        self.samples = samples
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        prompt_ids = self.tokenizer.make_prompt_tokens(sample.history_movie_ids)
        target_ids = self.tokenizer.make_target_tokens(sample.target_movie_id)

        return {
            "prompt_ids": torch.tensor(prompt_ids, dtype=torch.long),
            "target_ids": torch.tensor(target_ids, dtype=torch.long),
            "target_token_ids": torch.tensor(target_ids[:-1], dtype=torch.long),
            "target_movie_id": sample.target_movie_id,
        }


class MovieSequenceCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ignore_index = -100

    def __call__(self, batch):
        input_sequences = []
        label_sequences = []
        prompt_sequences = []
        target_token_ids = torch.stack([item["target_token_ids"] for item in batch])
        target_movie_ids = torch.tensor(
            [item["target_movie_id"] for item in batch], dtype=torch.long
        )

        for item in batch:
            prompt_ids = item["prompt_ids"]
            target_ids = item["target_ids"]
            input_ids = torch.cat([prompt_ids, target_ids])
            labels = torch.cat(
                [torch.full_like(prompt_ids, self.ignore_index), target_ids]
            )
            input_sequences.append(input_ids)
            label_sequences.append(labels)
            prompt_sequences.append(prompt_ids)

        input_ids, labels, attention_mask = self._pad_lm_batch(
            input_sequences, label_sequences
        )
        prompt_input_ids, prompt_attention_mask = self._pad_prompt_batch(
            prompt_sequences
        )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "prompt_input_ids": prompt_input_ids,
            "prompt_attention_mask": prompt_attention_mask,
            "target_token_ids": target_token_ids,
            "target_movie_ids": target_movie_ids,
        }

    def _pad_lm_batch(self, input_sequences, label_sequences):
        batch_size = len(input_sequences)
        max_len = max(seq.size(0) for seq in input_sequences)
        input_ids = torch.full(
            (batch_size, max_len), self.tokenizer.pad_token_id, dtype=torch.long
        )
        labels = torch.full(
            (batch_size, max_len), self.ignore_index, dtype=torch.long
        )
        attention_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)

        for idx, (input_seq, label_seq) in enumerate(zip(input_sequences, label_sequences)):
            seq_len = input_seq.size(0)
            input_ids[idx, :seq_len] = input_seq
            labels[idx, :seq_len] = label_seq
            attention_mask[idx, :seq_len] = True

        return input_ids, labels, attention_mask

    def _pad_prompt_batch(self, prompt_sequences):
        batch_size = len(prompt_sequences)
        max_len = max(seq.size(0) for seq in prompt_sequences)
        input_ids = torch.full(
            (batch_size, max_len), self.tokenizer.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)

        for idx, prompt_seq in enumerate(prompt_sequences):
            seq_len = prompt_seq.size(0)
            input_ids[idx, :seq_len] = prompt_seq
            attention_mask[idx, :seq_len] = True

        return input_ids, attention_mask
