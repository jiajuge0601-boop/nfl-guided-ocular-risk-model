"""Protein identity/value tokens, Transformer encoder, and prediction heads."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    n_features: int = 2918
    d_model: int = 64
    nhead: int = 4
    encoder_layers: int = 2
    feedforward_dim: int = 128
    latent_dim: int = 32
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.n_features < 1 or self.d_model % self.nhead:
            raise ValueError("n_features must be positive and d_model divisible by nhead")


class ProteomicTransformer(nn.Module):
    """One outcome-specific model; only ``student_score`` is the risk score.

    Parameter names match the training architecture used for the A-route
    checkpoints. The auxiliary head and decoder contribute to training only.
    """

    def __init__(self, config: ModelConfig = ModelConfig()) -> None:
        super().__init__()
        self.config = config
        self.identity_embedding = nn.Embedding(config.n_features, config.d_model)
        self.value_embedding = nn.Linear(1, config.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.feedforward_dim,
            dropout=config.dropout,
            activation="relu",
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(layer, config.encoder_layers)
        self.latent_projection = nn.Linear(config.d_model, config.latent_dim)
        self.score_head = nn.Linear(config.latent_dim, 1)
        self.connfl_head = nn.Linear(config.latent_dim, 1)
        self.reconstruction_head = nn.Linear(config.latent_dim, config.n_features)
        self.register_buffer("feature_ids", torch.arange(config.n_features), persistent=True)

    def forward(self, x: torch.Tensor, decode: bool = True) -> dict[str, torch.Tensor]:
        if x.ndim != 2 or x.shape[1] != self.config.n_features:
            raise ValueError(f"Expected [batch, {self.config.n_features}] protein values")
        tokens = self.identity_embedding(self.feature_ids).unsqueeze(0)
        tokens = tokens + self.value_embedding(x.unsqueeze(-1))
        contextual = self.transformer_encoder(tokens)
        latent = self.latent_projection(contextual.mean(dim=1))
        result = {
            "student_score": self.score_head(latent).squeeze(-1),
            "connfl_prediction": self.connfl_head(latent).squeeze(-1),
        }
        if decode:
            result["reconstruction"] = self.reconstruction_head(latent)
        return result
