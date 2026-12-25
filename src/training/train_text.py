"""YAML-driven unimodal text training and evaluation pipeline.

Usage (from repository root):
    python -m src.training.train_text --config configs/base_config.yaml
    python -m src.training.train_text --config configs/base_config.yaml --eval-test
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset.text_dataset import TextBatch, TextDataset, build_text_dataloaders, compute_text_pos_weight
from src.evaluation.metrics import DeceptionEvaluator, EvaluationReport
from src.extractors.text.text_classifier import TextClassifier, load_text_config
from src.training.train_fusion import _resolve_out_path, resolve_device, set_seed

logger = logging.getLogger(__name__)


def _smooth_bce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    label_smoothing: float = 0.0,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    targets = labels.reshape_as(logits).to(dtype=logits.dtype, device=logits.device)
    if label_smoothing > 0.0:
        targets = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight, reduction="mean")


class TextTrainer:
    """Manages unimodal text training, validation threshold tuning, checkpointing, and test evaluation."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        model: TextClassifier,
        pos_weight: Optional[torch.Tensor] = None,
        root: Optional[Union[str, Path]] = None,
    ):
        self.cfg = cfg
        self.root = Path(root) if root is not None else None
        text_cfg = cfg.get("text", {})
        train_cfg = text_cfg.get("train", {})

        self.device = resolve_device(str(train_cfg.get("device", "auto")))
        self.model = model.to(self.device)
        self.pos_weight = pos_weight.to(self.device) if pos_weight is not None else None

        self.epochs = int(train_cfg.get("epochs", 50))
        self.patience = int(train_cfg.get("patience", 10))
        self.grad_clip = float(train_cfg.get("grad_clip", 1.0))
        self.label_smoothing = float(train_cfg.get("label_smoothing", 0.05))
        self.selection_metric = str(train_cfg.get("selection_metric", "auc_roc"))
        if self.selection_metric not in ("auc_roc", "macro_f1"):
            raise ValueError(f"Unsupported selection_metric: {self.selection_metric!r}")

        self.use_amp = bool(train_cfg.get("amp", True)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(train_cfg.get("lr", 3e-4)),
            weight_decay=float(train_cfg.get("weight_decay", 1e-2)),
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max", factor=0.5, patience=max(1, self.patience // 2)
        )

        self.checkpoint_dir = _resolve_out_path(text_cfg.get("checkpoint_dir", "checkpoints/text"), self.root)
        self.outputs_dir = _resolve_out_path(text_cfg.get("outputs_dir", "outputs/text"), self.root)

        self.best_state: Optional[Dict[str, torch.Tensor]] = None
        self.best_epoch: int = -1
        self.best_score: float = -float("inf")
        self.best_val_report: Optional[EvaluationReport] = None
        self.history: List[Dict[str, Any]] = []

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss, n_samples = 0.0, 0
        for batch in loader:
            assert isinstance(batch, TextBatch)
            batch = batch.to(self.device)
            bs = int(batch.label.shape[0])

            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(self.device.type, enabled=self.use_amp):
                logits = self.model(batch.text_feats, batch.text_mask)
                loss = _smooth_bce_loss(
                    logits, batch.label, label_smoothing=self.label_smoothing, pos_weight=self.pos_weight
                )

            self.scaler.scale(loss).backward()
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += float(loss.detach().item()) * bs
            n_samples += bs
        return total_loss / max(n_samples, 1)

    @torch.no_grad()
    def evaluate(
        self,
        loader: DataLoader,
        *,
        threshold: Optional[float] = None,
        tune_threshold: bool = False,
        run_bootstrap: bool = False,
        seed: int = 42,
    ) -> Tuple[float, EvaluationReport, pd.DataFrame]:
        self.model.eval()
        evaluator = DeceptionEvaluator(seed=seed)
        total_loss, n_samples = 0.0, 0
        pred_rows: List[Dict[str, Any]] = []

        for batch in loader:
            assert isinstance(batch, TextBatch)
            batch = batch.to(self.device)
            bs = int(batch.label.shape[0])

            logits = self.model(batch.text_feats, batch.text_mask)
            loss = _smooth_bce_loss(
                logits, batch.label, label_smoothing=self.label_smoothing, pos_weight=self.pos_weight
            )
            total_loss += float(loss.item()) * bs
            n_samples += bs

            evaluator.update(logits, batch.label, subject_ids=batch.subject_id, clip_ids=batch.clip_id)

            probs = torch.sigmoid(logits).detach().cpu().numpy()
            logits_np = logits.detach().cpu().numpy()
            labels_np = batch.label.detach().cpu().numpy()
            for i in range(bs):
                pred_rows.append(
                    {
                        "clip_id": batch.clip_id[i],
                        "subject_id": batch.subject_id[i],
                        "label": int(labels_np[i]),
                        "logit": float(logits_np[i]),
                        "prob": float(probs[i]),
                    }
                )

        report = evaluator.compute(
            threshold=threshold,
            tune_threshold=tune_threshold,
            run_bootstrap=run_bootstrap,
        )
        return total_loss / max(n_samples, 1), report, pd.DataFrame(pred_rows)

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, seed: int = 42) -> pd.DataFrame:
        bad_epochs = 0
        self.history = []
        self.best_score = -float("inf")
        self.best_epoch = -1
        self.best_state = None
        self.best_val_report = None

        for epoch in range(1, self.epochs + 1):
            tr_loss = self.train_epoch(train_loader)
            va_loss, val_report, _ = self.evaluate(val_loader, tune_threshold=True, seed=seed)

            raw_score = getattr(val_report, self.selection_metric)
            score = float(val_report.macro_f1) if math.isnan(raw_score) else float(raw_score)
            self.scheduler.step(score)

            self.history.append(
                {
                    "epoch": epoch,
                    "lr": float(self.optimizer.param_groups[0]["lr"]),
                    "train_loss": tr_loss,
                    "val_loss": va_loss,
                    "val_auc_roc": val_report.auc_roc,
                    "val_macro_f1": val_report.macro_f1,
                    "val_threshold": val_report.threshold,
                }
            )

            if score > self.best_score:
                self.best_score = score
                self.best_epoch = epoch
                self.best_val_report = val_report
                self.best_state = copy.deepcopy(self.model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1

            logger.info(
                "Text Epoch %3d/%d | train_loss=%.4f | val_loss=%.4f | val_auc=%.4f | val_f1=%.4f",
                epoch,
                self.epochs,
                tr_loss,
                va_loss,
                val_report.auc_roc,
                val_report.macro_f1,
            )

            if bad_epochs >= self.patience:
                logger.info("Early stopping triggered at epoch %d (best=%d).", epoch, self.best_epoch)
                break

        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
        self.save_artifacts(seed=seed)
        return pd.DataFrame(self.history)

    def save_artifacts(self, seed: int) -> Path:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

        ckpt_path = self.checkpoint_dir / f"text_seed{seed}.pt"
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "config": self.cfg,
                "seed": seed,
                "best_epoch": self.best_epoch,
                "best_score": self.best_score,
                "val_threshold": self.best_val_report.threshold if self.best_val_report else 0.5,
                "val_report": self.best_val_report.to_dict() if self.best_val_report else {},
            },
            ckpt_path,
        )
        pd.DataFrame(self.history).to_csv(self.outputs_dir / f"history_seed{seed}.csv", index=False)
        if self.best_val_report is not None:
            (self.outputs_dir / f"val_report_seed{seed}.json").write_text(
                json.dumps(self.best_val_report.to_dict(), indent=2), encoding="utf-8"
            )
        return ckpt_path


def run_text_from_config(
    config_or_path: Union[str, Path, Dict[str, Any]],
    *,
    eval_test: bool = False,
    seed_override: Optional[int] = None,
    device_override: Optional[str] = None,
    root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    cfg = copy.deepcopy(load_text_config(config_or_path))
    train_cfg = cfg.setdefault("text", {}).setdefault("train", {})

    if device_override is not None:
        train_cfg["device"] = device_override

    if seed_override is not None:
        seeds = [int(seed_override)]
    elif "seeds" in train_cfg and train_cfg["seeds"]:
        seeds = [int(s) for s in train_cfg["seeds"]]
    else:
        seeds = [int(train_cfg.get("seed", 42))]

    splits = ("train", "val", "test") if eval_test else ("train", "val")
    results: List[Dict[str, Any]] = []

    for seed in seeds:
        cfg_seed = copy.deepcopy(cfg)
        cfg_seed["text"]["train"]["seed"] = seed
        set_seed(seed)

        datasets, loaders = build_text_dataloaders(cfg_seed, splits=splits, root=root)
        model = TextClassifier.from_config(cfg_seed)
        pos_weight = compute_text_pos_weight(datasets["train"]) if train_cfg.get("use_pos_weight", False) else None

        trainer = TextTrainer(cfg_seed, model=model, pos_weight=pos_weight, root=root)
        history_df = trainer.fit(loaders["train"], loaders["val"], seed=seed)

        val_loss, val_report, val_preds = trainer.evaluate(loaders["val"], tune_threshold=True, seed=seed)
        val_preds.to_csv(trainer.outputs_dir / f"val_predictions_seed{seed}.csv", index=False)

        seed_summary: Dict[str, Any] = {
            "seed": seed,
            "best_epoch": trainer.best_epoch,
            "checkpoint": str(trainer.checkpoint_dir / f"text_seed{seed}.pt"),
            "val_loss": val_loss,
            "val_report": val_report.to_dict(),
            "history_rows": len(history_df),
        }

        if eval_test:
            test_loss, test_report, test_preds = trainer.evaluate(
                loaders["test"], threshold=val_report.threshold, run_bootstrap=True, seed=seed
            )
            (trainer.outputs_dir / f"test_report_seed{seed}.json").write_text(
                json.dumps(test_report.to_dict(), indent=2), encoding="utf-8"
            )
            test_preds.to_csv(trainer.outputs_dir / f"test_predictions_seed{seed}.csv", index=False)
            seed_summary["test_loss"] = test_loss
            seed_summary["test_report"] = test_report.to_dict()

        results.append(seed_summary)

    return {"seeds": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TextClassifier from base_config.yaml.")
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = run_text_from_config(
        args.config, eval_test=args.eval_test, seed_override=args.seed, device_override=args.device
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
