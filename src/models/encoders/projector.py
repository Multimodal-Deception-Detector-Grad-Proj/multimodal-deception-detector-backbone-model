"""Mask-safe sequence projector used to place modalities in a shared fusion space."""
from __future__ import annotations

import torch
import torch.nn as nn


class ModalityProjector(nn.Module):
    """Map a modality sequence ``(B, length, d_in)`` to ``d_model``.

    Projectors have the same architecture but are instantiated independently
    for audio, visual, and text; no modality shares learned weights.
    """

    def __init__(self, d_in: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.input_proj = nn.Linear(d_in, d_model)
        self.act = nn.GELU()
        self.ln = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.unsqueeze(-1).to(dtype=x.dtype)
        return self.drop(self.ln(self.act(self.input_proj(x * mask_f)))) * mask_f
