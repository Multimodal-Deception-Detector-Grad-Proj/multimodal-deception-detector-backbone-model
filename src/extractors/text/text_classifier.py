"""Config-driven unimodal text deception classifier built on TextEncoder + Masked3DPooling."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple, Union

import torch
import torch.nn as nn
import yaml

from src.common.constants import D_TXT
from src.models.encoders.pooling import Masked3DPooling
from src.models.encoders.text_encoder import TextEncoder

DEFAULT_BASE_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "base_config.yaml"
_TEXT_MODEL_KEYS = {"d_in", "d_model", "dropout"}


def load_text_config(config_or_path: Union[str, Path, Dict[str, Any], None] = None) -> Dict[str, Any]:
    """Load YAML config or return an already-parsed config dict."""
    if isinstance(config_or_path, dict):
        return config_or_path
    path = Path(config_or_path) if config_or_path is not None else DEFAULT_BASE_CONFIG
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(cfg).__name__}")
    return cfg


def text_model_kwargs(config_or_path: Union[str, Path, Dict[str, Any], None] = None) -> Dict[str, Any]:
    """Validate and extract TextClassifier constructor kwargs from `text.model`."""
    cfg = load_text_config(config_or_path)
    text_cfg = cfg.get("text")
    if not isinstance(text_cfg, dict) or not isinstance(text_cfg.get("model"), dict):
        raise KeyError("Config has no 'text.model' section")

    model_cfg = text_cfg["model"]
    unknown = set(model_cfg) - _TEXT_MODEL_KEYS
    if unknown:
        raise ValueError(f"Unknown text.model settings {sorted(unknown)}; allowed: {sorted(_TEXT_MODEL_KEYS)}")

    d_in = model_cfg.get("d_in", D_TXT)
    d_model = model_cfg.get("d_model", 128)
    dropout = model_cfg.get("dropout", 0.3)

    if isinstance(d_in, bool) or not (isinstance(d_in, int) and d_in > 0):
        raise ValueError(f"text.model.d_in must be a positive integer, got {d_in!r}")
    if isinstance(d_model, bool) or not (isinstance(d_model, int) and d_model >= 2):
        raise ValueError(f"text.model.d_model must be an integer >= 2, got {d_model!r}")
    if isinstance(dropout, bool) or not (isinstance(dropout, (int, float)) and 0.0 <= dropout < 1.0):
        raise ValueError(f"text.model.dropout must be in [0, 1), got {dropout!r}")

    return {"d_in": d_in, "d_model": d_model, "dropout": float(dropout)}


class TextClassifier(nn.Module):
    """Unimodal text classifier reusing TextEncoder + Masked3DPooling."""

    def __init__(self, d_in: int = D_TXT, d_model: int = 128, dropout: float = 0.3):
        super().__init__()
        assert d_model >= 2, "d_model must be at least 2."
        self.d_in = d_in
        self.d_model = d_model
        self.encoder = TextEncoder(d_in=d_in, d_model=d_model)
        self.pool = Masked3DPooling(d_model=d_model)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    @classmethod
    def from_config(
        cls,
        config_or_path: Union[str, Path, Dict[str, Any], None] = None,
        **overrides: Any,
    ) -> "TextClassifier":
        kwargs = {**text_model_kwargs(config_or_path), **overrides}
        return cls(**kwargs)

    def encode(self, text_feats: torch.Tensor, text_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (pooled (B, d_model), sequence (B, L, d_model))."""
        h = self.encoder(text_feats, text_mask)
        pooled = self.pool(h, text_mask)
        return pooled, h

    def forward(self, text_feats: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:
        pooled, _ = self.encode(text_feats, text_mask)
        return self.head(pooled).squeeze(-1)
