import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualQuantizer(nn.Module):
    def __init__(self, num_codebooks=3, codebook_size=128, latent_dim=64, beta=0.25):
        super().__init__()
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.latent_dim = latent_dim
        self.beta = beta
        self.codebooks = nn.Parameter(
            torch.randn(num_codebooks, codebook_size, latent_dim) * 0.02
        )

    def forward(self, z):
        residual = z
        quantized_sum = torch.zeros_like(z)
        all_codes = []
        rq_loss = 0.0

        for i in range(self.num_codebooks):
            codebook = self.codebooks[i]
            distance = (
                residual.pow(2).sum(dim=1, keepdim=True)
                - 2 * residual @ codebook.t()
                + codebook.pow(2).sum(dim=1).unsqueeze(0)
            )

            codes = torch.argmin(distance, dim=1)
            selected = codebook[codes]
            quantized_sum = quantized_sum + selected

            codebook_loss = F.mse_loss(selected, residual.detach())
            commitment_loss = F.mse_loss(residual, selected.detach())
            rq_loss = rq_loss + codebook_loss + self.beta * commitment_loss

            residual = residual - selected.detach()
            all_codes.append(codes)

        z_q = z + (quantized_sum - z).detach()
        codes = torch.stack(all_codes, dim=1)
        return z_q, codes, rq_loss / self.num_codebooks


class RQVAE(nn.Module):
    def __init__(
        self,
        input_dim=384,
        hidden_dim=256,
        latent_dim=64,
        num_codebooks=3,
        codebook_size=128,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.quantizer = ResidualQuantizer(
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            latent_dim=latent_dim,
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        z_q, codes, rq_loss = self.quantizer(z)
        x_hat = self.decoder(z_q)
        return x_hat, codes, rq_loss


class SemanticIDDecoderOnlyRecommender(nn.Module):
    def __init__(
        self,
        vocab_size,
        pad_token_id,
        hidden_dim=64,
        num_layers=2,
        num_heads=2,
        dropout=0.2,
        max_seq_len=128,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len

        self.token_embedding = nn.Embedding(
            vocab_size, hidden_dim, padding_idx=pad_token_id
        )
        self.position_embedding = nn.Embedding(max_seq_len, hidden_dim)
        self.dropout = nn.Dropout(dropout)

        causal_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.causal_transformer = nn.TransformerEncoder(
            causal_layer, num_layers=num_layers
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, input_ids, attention_mask, labels=None):
        _, seq_len = input_ids.shape
        if seq_len > self.max_seq_len:
            raise ValueError(f"seq_len={seq_len} exceeds max_seq_len={self.max_seq_len}")

        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.dropout(x)

        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=input_ids.device, dtype=torch.bool),
            diagonal=1,
        )
        hidden = self.causal_transformer(
            x,
            mask=causal_mask,
            src_key_padding_mask=~attention_mask.bool(),
        )
        logits = self.lm_head(self.norm(hidden))

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return {"loss": loss, "logits": logits}

