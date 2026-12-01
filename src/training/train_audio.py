"""YAML-driven audio training entrypoint (writes checkpoints compatible with evaluate_audio.py).

Usage:
    python -m src.training.train_audio --config configs/base_config.yaml
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.common.constants import AUDIO_CHANNEL_INDEX, AUDIO_N_MELS
from src.dataset.audio_data import load_split, predict
from src.extractors.audio.audio_cnn import AudioClassifier
from src.extractors.audio.extract_audio import load_audio_settings
from src.training.train_fusion import _resolve_out_path, resolve_device, set_seed

logger = logging.getLogger(__name__)


def _augment_batch(x: torch.Tensor, aug_cfg: Dict[str, Any]) -> torch.Tensor:
    """Apply train-time Gaussian noise + SpecAugment masks without touching padding or `valid` channel."""
    valid_idx = AUDIO_CHANNEL_INDEX["valid"]
    mask = x[..., valid_idx : valid_idx + 1]  # (B, T, 1)
    out = x.clone()

    noise_std = float(aug_cfg.get("noise", 0.0) or 0.0)
    if noise_std > 0.0:
        noise = torch.randn_like(out) * noise_std
        noise[..., valid_idx] = 0.0
        out = out + noise * mask

    max_t = int(aug_cfg.get("max_time_mask", 0) or 0)
    if max_t > 0 and out.shape[1] > 1:
        t_len = int(torch.randint(0, min(max_t, out.shape[1]) + 1, (1,)).item())
        if t_len > 0:
            t0 = int(torch.randint(0, out.shape[1] - t_len + 1, (1,)).item())
            out[:, t0 : t0 + t_len, :AUDIO_N_MELS] = 0.0

    max_f = int(aug_cfg.get("max_freq_mask", 0) or 0)
    if max_f > 0:
        f_len = int(torch.randint(0, min(max_f, AUDIO_N_MELS) + 1, (1,)).item())
        if f_len > 0:
            f0 = int(torch.randint(0, AUDIO_N_MELS - f_len + 1, (1,)).item())
            out[:, :, f0 : f0 + f_len] = 0.0

    return out * mask


def train_audio_from_config(
    config_path: Union[str, Path] = "configs/base_config.yaml",
    *,
    seed_override: Optional[int] = None,
    device_override: Optional[str] = None,
    root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    root_path = Path(root) if root is not None else None
    audio_cfg = load_audio_settings(config_path)
    if not audio_cfg:
        raise KeyError(f"No 'audio' section found in {config_path}")

    train_cfg = audio_cfg.get("train", {})
    aug_cfg = audio_cfg.get("augment", {})
    data_dir = _resolve_out_path(audio_cfg.get("data_dir", "data/processed/audio"), root_path)
    ckpt_dir = _resolve_out_path(audio_cfg.get("checkpoint_dir", "checkpoints"), root_path)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(device_override or str(train_cfg.get("device", "auto")))
    seeds: List[int] = (
        [int(seed_override)] if seed_override is not None else [int(s) for s in train_cfg.get("seeds", [0])]
    )

    x_tr, y_tr, _ = load_split(str(data_dir), "train")
    x_va, y_va, _ = load_split(str(data_dir), "val")
    y_va_np = y_va.numpy()

    epochs = int(train_cfg.get("epochs", 60))
    patience = int(train_cfg.get("patience", 12))
    batch_size = int(train_cfg.get("batch_size", 32))
    lr = float(train_cfg.get("lr", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 5e-2))
    smooth_w = max(1, int(train_cfg.get("smoothing_window", 1)))

    results = []
    for seed in seeds:
        set_seed(seed)
        model = AudioClassifier.from_config(config_path).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        gen = torch.Generator().manual_seed(seed)
        loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True, generator=gen)

        best_score, best_epoch, bad = -1.0, -1, 0
        best_state: Optional[Dict[str, torch.Tensor]] = None
        auc_hist: List[float] = []

        for epoch in range(1, epochs + 1):
            model.train()
            for xb, yb in loader:
                xb, yb = _augment_batch(xb.to(device), aug_cfg), yb.to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(xb), yb)
                loss.backward()
                opt.step()

            probs = predict(model, x_va.to(device))
            val_auc = float(roc_auc_score(y_va_np, probs)) if len(np.unique(y_va_np)) > 1 else 0.5
            auc_hist.append(val_auc)
            score = float(np.mean(auc_hist[-smooth_w:]))

            if score > best_score:
                best_score, best_epoch, bad = score, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
            if bad >= patience:
                logger.info("Audio seed %d: early stop at epoch %d (best %d, AUC %.4f)", seed, epoch, best_epoch, best_score)
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        ckpt_path = ckpt_dir / f"audio_cnn_seed{seed}.pt"
        torch.save(model.state_dict(), ckpt_path)
        results.append({"seed": seed, "best_epoch": best_epoch, "best_val_auc": best_score, "checkpoint": str(ckpt_path)})

    return {"seeds": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AudioClassifier from base_config.yaml.")
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = train_audio_from_config(args.config, seed_override=args.seed, device_override=args.device)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
