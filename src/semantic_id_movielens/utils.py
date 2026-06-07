import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def move_batch_to_device(batch, device):
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def last_token_logits(logits, attention_mask):
    last_indices = attention_mask.long().sum(dim=1) - 1
    batch_indices = torch.arange(logits.size(0), device=logits.device)
    return logits[batch_indices, last_indices]


@torch.no_grad()
def greedy_generate_sid_tokens(model, prompt_input_ids, prompt_attention_mask, tokenizer):
    model.eval()
    input_ids = prompt_input_ids
    attention_mask = prompt_attention_mask
    generated_tokens = []

    for _ in range(tokenizer.sid_length):
        outputs = model(input_ids, attention_mask)
        next_logits = last_token_logits(outputs["logits"], attention_mask)
        next_token = next_logits.argmax(dim=1)
        generated_tokens.append(next_token)

        input_ids = torch.cat([input_ids, next_token.unsqueeze(1)], dim=1)
        attention_mask = torch.cat(
            [attention_mask, torch.ones_like(next_token, dtype=torch.bool).unsqueeze(1)],
            dim=1,
        )

    return torch.stack(generated_tokens, dim=1)


def build_sid_token_index(sid_by_movie_id, tokenizer, device):
    movie_ids_by_sid_tokens = defaultdict(list)
    prefix_to_next_tokens = defaultdict(set)

    for movie_id, semantic_id in sid_by_movie_id.items():
        sid_tokens = tuple(tokenizer.encode_sid(semantic_id))
        movie_ids_by_sid_tokens[sid_tokens].append(movie_id)

        for prefix_len in range(tokenizer.sid_length):
            prefix = sid_tokens[:prefix_len]
            prefix_to_next_tokens[prefix].add(sid_tokens[prefix_len])

    prefix_to_next_tokens = {
        prefix: torch.tensor(sorted(next_tokens), dtype=torch.long, device=device)
        for prefix, next_tokens in prefix_to_next_tokens.items()
    }
    return movie_ids_by_sid_tokens, prefix_to_next_tokens


@torch.no_grad()
def constrained_beam_search(
    model,
    prompt_ids,
    tokenizer,
    prefix_to_next_tokens,
    beam_size=20,
):
    model.eval()
    beams = [(tuple(), 0.0, prompt_ids)]

    for _ in range(tokenizer.sid_length):
        expanded = []
        input_sequences = [beam_input_ids for _, _, beam_input_ids in beams]
        max_len = max(seq.size(0) for seq in input_sequences)

        input_ids = torch.full(
            (len(input_sequences), max_len),
            tokenizer.pad_token_id,
            dtype=torch.long,
            device=prompt_ids.device,
        )
        attention_mask = torch.zeros(
            len(input_sequences), max_len, dtype=torch.bool, device=prompt_ids.device
        )

        for row_idx, seq in enumerate(input_sequences):
            seq_len = seq.size(0)
            input_ids[row_idx, :seq_len] = seq
            attention_mask[row_idx, :seq_len] = True

        outputs = model(input_ids, attention_mask)
        next_logits = last_token_logits(outputs["logits"], attention_mask)
        next_log_probs = F.log_softmax(next_logits, dim=1)

        for beam_idx, (prefix, score, beam_input_ids) in enumerate(beams):
            allowed_tokens = prefix_to_next_tokens.get(prefix)
            if allowed_tokens is None:
                continue

            allowed_scores = next_log_probs[beam_idx, allowed_tokens]
            keep = min(beam_size, allowed_tokens.numel())
            top_scores, top_indices = allowed_scores.topk(keep)

            for token_score, token_idx in zip(top_scores.tolist(), top_indices.tolist()):
                next_token = int(allowed_tokens[token_idx].item())
                next_prefix = (*prefix, next_token)
                next_input_ids = torch.cat(
                    [beam_input_ids, torch.tensor([next_token], device=prompt_ids.device)]
                )
                expanded.append((next_prefix, score + float(token_score), next_input_ids))

        beams = sorted(expanded, key=lambda item: item[1], reverse=True)[:beam_size]
        if not beams:
            break

    return [(sid_tokens, score) for sid_tokens, score, _ in beams]
