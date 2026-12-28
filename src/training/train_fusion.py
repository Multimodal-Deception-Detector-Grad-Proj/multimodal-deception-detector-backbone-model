"""YAML-driven multimodal fusion training and evaluation pipeline.

Usage (from repository root):
    python -m src.training.train_fusion --config configs/train_fusion.yaml
    python -m src.training.train_fusion --config configs/train_fusion.yaml --eval-test
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.common.experiment_registry import (
    DEFAULT_HF_ORG,
    DEFAULT_WANDB_ENTITY,
    DEFAULT_WANDB_PROJECT,
    build_resolved_config,
    check_duplicate_wandb_run,
    compute_config_hash,
    push_run_to_hf,
    sanitize_run_name,
)

from src.dataset.dummy_loader import MultimodalBatch
from src.dataset.multimodal_dataset import MultimodalDataset, build_dataloaders, compute_pos_weight
from src.evaluation.losses import MultimodalDeceptionLoss
from src.evaluation.metrics import DeceptionEvaluator, EvaluationReport
from src.models.fusion_net import MultimodalFusionNet, load_fusion_config

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_cfg: str = "auto") -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def build_criterion(
    cfg: Dict[str, Any],
    train_dataset: Optional[MultimodalDataset] = None,
) -> MultimodalDeceptionLoss:
    loss_cfg = cfg.get("loss", {})
    pos_weight = None
    if loss_cfg.get("use_pos_weight", False) and train_dataset is not None:
        pos_weight = compute_pos_weight(train_dataset)

    return MultimodalDeceptionLoss(
        lambda_aux=float(loss_cfg.get("lambda_aux", 0.3)),
        lambda_conflict=float(loss_cfg.get("lambda_conflict", 0.0)),
        label_smoothing=float(loss_cfg.get("label_smoothing", 0.05)),
        apply_smoothing_to_aux=bool(loss_cfg.get("apply_smoothing_to_aux", True)),
        pos_weight=pos_weight,
        aux_weights=loss_cfg.get("aux_weights"),
    )


def _resolve_out_path(path_val: Union[str, Path], root: Optional[Path]) -> Path:
    p = Path(path_val)
    if p.is_absolute() or root is None:
        return p
    return root / p


class FusionTrainer:
    """Manages training, validation threshold tuning, checkpointing, and frozen test evaluation."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        model: MultimodalFusionNet,
        criterion: MultimodalDeceptionLoss,
        root: Optional[Union[str, Path]] = None,
    ):
        self.cfg = cfg
        self.root = Path(root) if root is not None else None
        train_cfg = cfg.get("train", {})
        eval_cfg = cfg.get("eval", {})

        self.device = resolve_device(str(train_cfg.get("device", "auto")))
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)

        self.epochs = int(train_cfg.get("epochs", 50))
        self.patience = int(train_cfg.get("patience", 10))
        self.grad_clip = float(train_cfg.get("grad_clip", 1.0))
        self.selection_metric = str(train_cfg.get("selection_metric", "auc_roc"))
        if self.selection_metric not in ("auc_roc", "macro_f1"):
            raise ValueError(f"Unsupported selection_metric: {self.selection_metric!r}")

        self.use_amp = bool(train_cfg.get("amp", True)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.freeze_backbones_epochs = int(train_cfg.get("freeze_backbones_epochs", 0))
        self.backbone_lr_scale = float(train_cfg.get("backbone_lr_scale", 1.0))
        if self.freeze_backbones_epochs < 0:
            raise ValueError("train.freeze_backbones_epochs must be >= 0")
        if not 0.0 < self.backbone_lr_scale <= 1.0:
            raise ValueError("train.backbone_lr_scale must be in (0, 1]")

        self._load_backbone_checkpoints(train_cfg)
        self.model.encoder_bank.set_backbones_trainable(self.freeze_backbones_epochs == 0)

        lr = float(train_cfg.get("lr", 3e-4))
        backbone_ids = {
            id(parameter)
            for module in self.model.encoder_bank.backbone_modules()
            for parameter in module.parameters()
        }
        backbone_params = [p for p in self.model.parameters() if id(p) in backbone_ids]
        other_params = [p for p in self.model.parameters() if id(p) not in backbone_ids]
        self.optimizer = torch.optim.AdamW(
            [
                {"params": other_params, "lr": lr},
                {"params": backbone_params, "lr": lr * self.backbone_lr_scale},
            ],
            weight_decay=float(train_cfg.get("weight_decay", 1e-2)),
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max", factor=0.5, patience=max(1, self.patience // 2)
        )

        self.eval_cfg = {
            "aggregation_mode": str(eval_cfg.get("aggregation_mode", "prob_mean")),
            "threshold_criterion": str(eval_cfg.get("threshold_criterion", "macro_f1")),
            "max_fpr": float(eval_cfg.get("max_fpr", 0.10)),
            "n_ece_bins": int(eval_cfg.get("n_ece_bins", 10)),
            "n_bootstraps": int(eval_cfg.get("n_bootstraps", 1000)),
            "ci_level": float(eval_cfg.get("ci_level", 0.95)),
        }

        self.checkpoint_dir = _resolve_out_path(train_cfg.get("checkpoint_dir", "checkpoints/fusion"), self.root)
        self.outputs_dir = _resolve_out_path(train_cfg.get("outputs_dir", "outputs/fusion"), self.root)

        self.best_state: Optional[Dict[str, torch.Tensor]] = None
        self.best_epoch: int = -1
        self.best_score: float = -float("inf")
        self.best_val_report: Optional[EvaluationReport] = None
        self.history: List[Dict[str, Any]] = []

    def _load_backbone_checkpoints(self, train_cfg: Dict[str, Any]) -> None:
        """Load encoder-only weights from optional standalone checkpoints."""
        audio_path = train_cfg.get("audio_checkpoint")
        visual_path = train_cfg.get("visual_checkpoint")

        if audio_path:
            path = _resolve_out_path(audio_path, self.root)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            state = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
            encoder_state = {
                key.removeprefix("encoder."): value
                for key, value in state.items()
                if key.startswith("encoder.")
            }
            if not encoder_state:
                raise ValueError(f"Audio checkpoint {path} has no AudioClassifier encoder.* weights")
            self.model.encoder_bank.audio_backbone.load_state_dict(encoder_state, strict=True)
            logger.info("Loaded AudioCNN backbone from %s", path)

        if visual_path:
            path = _resolve_out_path(visual_path, self.root)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            state = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
            encoder_state = {key: value for key, value in state.items() if not key.startswith("head.")}
            result = self.model.encoder_bank.visual_backbone.load_state_dict(encoder_state, strict=False)
            unexpected = [key for key in result.unexpected_keys if not key.startswith("head.")]
            missing = [key for key in result.missing_keys if not key.startswith("head.")]
            if unexpected or missing:
                raise ValueError(
                    f"Visual checkpoint {path} is incompatible; missing={missing}, unexpected={unexpected}"
                )
            logger.info("Loaded visual GRU backbone from %s", path)

    def train_epoch(self, loader: DataLoader) -> Dict[str, float]:
        self.model.train()
        totals = {
            "total_loss": 0.0,
            "main_loss": 0.0,
            "aux_total": 0.0,
            "aux_visual": 0.0,
            "aux_audio": 0.0,
            "aux_text": 0.0,
            "conflict_loss": 0.0,
        }
        n_samples = 0

        for batch in loader:
            assert isinstance(batch, MultimodalBatch)
            batch = batch.to(self.device)
            bs = int(batch.label.shape[0])

            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(self.device.type, enabled=self.use_amp):
                out = self.model(batch)
                loss_out = self.criterion(out, batch.label)

            self.scaler.scale(loss_out.total_loss).backward()
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            n_samples += bs
            totals["total_loss"] += float(loss_out.total_loss.detach().item()) * bs
            totals["main_loss"] += float(loss_out.main_loss.item()) * bs
            totals["aux_total"] += float(loss_out.aux_total.item()) * bs
            totals["aux_visual"] += float(loss_out.aux_visual.item()) * bs
            totals["aux_audio"] += float(loss_out.aux_audio.item()) * bs
            totals["aux_text"] += float(loss_out.aux_text.item()) * bs
            totals["conflict_loss"] += float(loss_out.conflict_loss.item()) * bs

        denom = max(n_samples, 1)
        return {k: v / denom for k, v in totals.items()}

    @torch.no_grad()
    def evaluate(
        self,
        loader: DataLoader,
        *,
        threshold: Optional[float] = None,
        tune_threshold: bool = False,
        run_bootstrap: bool = False,
        seed: int = 42,
    ) -> Tuple[Dict[str, float], EvaluationReport, pd.DataFrame]:
        self.model.eval()
        evaluator = DeceptionEvaluator(
            aggregation_mode=self.eval_cfg["aggregation_mode"],
            n_ece_bins=self.eval_cfg["n_ece_bins"],
            n_bootstraps=self.eval_cfg["n_bootstraps"],
            ci_level=self.eval_cfg["ci_level"],
            seed=seed,
        )

        totals = {"total_loss": 0.0, "main_loss": 0.0, "aux_total": 0.0, "conflict_loss": 0.0}
        n_samples = 0
        sync_gaps: List[float] = []
        pred_rows: List[Dict[str, Any]] = []

        for batch in loader:
            assert isinstance(batch, MultimodalBatch)
            batch = batch.to(self.device)
            bs = int(batch.label.shape[0])

            out = self.model(batch)
            loss_out = self.criterion(out, batch.label)

            n_samples += bs
            totals["total_loss"] += float(loss_out.total_loss.item()) * bs
            totals["main_loss"] += float(loss_out.main_loss.item()) * bs
            totals["aux_total"] += float(loss_out.aux_total.item()) * bs
            totals["conflict_loss"] += float(loss_out.conflict_loss.item()) * bs

            subject_ids = batch.subject_id or [f"subj_{i}" for i in range(bs)]
            clip_ids = batch.clip_id
            evaluator.update(out.logits, batch.label, subject_ids=subject_ids, clip_ids=clip_ids)

            if self.criterion.lambda_conflict > 0:
                enc = self.model.encoder_bank(batch)
                gap = self.model.conflict_hook.sync_gap(enc, out.natural_mask)
                if not math.isnan(gap):
                    sync_gaps.append(gap)

            probs = torch.sigmoid(out.logits).detach().cpu().numpy()
            labels_np = batch.label.detach().cpu().numpy()
            logits_np = out.logits.detach().cpu().numpy()
            weights_np = out.modality_weights.detach().cpu().numpy()
            nat_np = out.natural_mask.detach().cpu().numpy()

            for i in range(bs):
                pred_rows.append(
                    {
                        "clip_id": clip_ids[i] if clip_ids is not None else f"clip_{len(pred_rows)}",
                        "subject_id": subject_ids[i],
                        "label": int(labels_np[i]),
                        "logit": float(logits_np[i]),
                        "prob": float(probs[i]),
                        "weight_v": float(weights_np[i, 0]),
                        "weight_a": float(weights_np[i, 1]),
                        "weight_t": float(weights_np[i, 2]),
                        "has_v": bool(nat_np[i, 0]),
                        "has_a": bool(nat_np[i, 1]),
                        "has_t": bool(nat_np[i, 2]),
                    }
                )

        report = evaluator.compute(
            threshold=threshold,
            tune_threshold=tune_threshold,
            threshold_criterion=self.eval_cfg["threshold_criterion"],
            max_fpr=self.eval_cfg["max_fpr"],
            run_bootstrap=run_bootstrap,
        )

        denom = max(n_samples, 1)
        loss_metrics = {k: v / denom for k, v in totals.items()}
        if sync_gaps:
            loss_metrics["sync_gap"] = float(np.mean(sync_gaps))

        return loss_metrics, report, pd.DataFrame(pred_rows)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        seed: int = 42,
        wandb_run: Any = None,
        wandb_step_offset: int = 0,
        wandb_prefix: str = "",
    ) -> pd.DataFrame:
        bad_epochs = 0
        self.history = []
        self.best_score = -float("inf")
        self.best_epoch = -1
        self.best_state = None
        self.best_val_report = None

        for epoch in range(1, self.epochs + 1):
            if epoch == self.freeze_backbones_epochs + 1 and self.freeze_backbones_epochs > 0:
                self.model.encoder_bank.set_backbones_trainable(True)
                logger.info("Unfroze AudioCNN and visual GRU at epoch %d.", epoch)
            tr_losses = self.train_epoch(train_loader)
            va_losses, val_report, _ = self.evaluate(val_loader, tune_threshold=True, seed=seed)

            raw_score = getattr(val_report, self.selection_metric)
            score = float(val_report.macro_f1) if math.isnan(raw_score) else float(raw_score)
            self.scheduler.step(score)

            row = {
                "epoch": epoch,
                "lr": float(self.optimizer.param_groups[0]["lr"]),
                **{f"train_{k}": v for k, v in tr_losses.items()},
                **{f"val_{k}": v for k, v in va_losses.items()},
                "val_auc_roc": val_report.auc_roc,
                "val_macro_f1": val_report.macro_f1,
                "val_ece": val_report.ece,
                "val_fpr": val_report.fpr,
                "val_tpr": val_report.tpr,
                "val_threshold": val_report.threshold,
            }
            self.history.append(row)

            if wandb_run is not None:
                p = wandb_prefix
                log_payload: Dict[str, Any] = {
                    f"{p}epoch": epoch,
                    f"{p}train/total_loss": tr_losses["total_loss"],
                    f"{p}train/main_loss": tr_losses["main_loss"],
                    f"{p}train/aux_visual": tr_losses["aux_visual"],
                    f"{p}train/aux_audio": tr_losses["aux_audio"],
                    f"{p}train/aux_text": tr_losses["aux_text"],
                    f"{p}train/conflict_loss": tr_losses["conflict_loss"],
                    f"{p}train/lr": float(self.optimizer.param_groups[0]["lr"]),
                    f"{p}val/loss": va_losses["total_loss"],
                    f"{p}val/auc_roc": val_report.auc_roc,
                    f"{p}val/macro_f1": val_report.macro_f1,
                    f"{p}val/fpr": val_report.fpr,
                    f"{p}val/tpr": val_report.tpr,
                    f"{p}val/ece": val_report.ece,
                    f"{p}val/threshold": val_report.threshold,
                }
                if len(self.optimizer.param_groups) > 1:
                    log_payload[f"{p}train/backbone_lr"] = float(self.optimizer.param_groups[1]["lr"])
                if "sync_gap" in va_losses:
                    log_payload[f"{p}val/sync_gap"] = va_losses["sync_gap"]
                wandb_run.log(log_payload, step=wandb_step_offset + epoch)

            if score > self.best_score:
                self.best_score = score
                self.best_epoch = epoch
                self.best_val_report = val_report
                self.best_state = copy.deepcopy(self.model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1

            logger.info(
                "Epoch %3d/%d | train_loss=%.4f | val_loss=%.4f | val_auc=%.4f | val_f1=%.4f | thr=%.3f",
                epoch,
                self.epochs,
                tr_losses["total_loss"],
                va_losses["total_loss"],
                val_report.auc_roc,
                val_report.macro_f1,
                val_report.threshold,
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

        ckpt_path = self.checkpoint_dir / f"fusion_seed{seed}.pt"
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
                json.dumps(self.best_val_report.to_dict(), indent=2),
                encoding="utf-8",
            )
        return ckpt_path


def aggregate_seed_summaries(
    results: List[Dict[str, Any]],
    selection_metric: str = "auc_roc",
) -> Dict[str, Any]:
    """Compute mean/std validation metrics across seeds and identify the best seed."""
    if not results:
        return {}

    aucs = [float(r["val_report"]["auc_roc"]) for r in results]
    f1s = [float(r["val_report"]["macro_f1"]) for r in results]
    eces = [float(r["val_report"]["ece"]) for r in results]
    epochs = [float(r["best_epoch"]) for r in results]

    def _score(r: Dict[str, Any]) -> float:
        val = float(r["val_report"].get(selection_metric, float("nan")))
        if math.isnan(val):
            return float(r["val_report"].get("macro_f1", float("-inf")))
        return val

    best_res = max(results, key=_score)
    return {
        "num_seeds": len(results),
        "mean_val_auc_roc": float(np.nanmean(aucs)),
        "std_val_auc_roc": float(np.nanstd(aucs)),
        "mean_val_macro_f1": float(np.nanmean(f1s)),
        "std_val_macro_f1": float(np.nanstd(f1s)),
        "mean_val_ece": float(np.nanmean(eces)),
        "std_val_ece": float(np.nanstd(eces)),
        "mean_best_epoch": float(np.mean(epochs)),
        "best_seed": best_res["seed"],
        "best_epoch": best_res["best_epoch"],
        "best_selection_metric": _score(best_res),
        "selection_metric_name": selection_metric,
        "best_val_auc_roc": float(best_res["val_report"]["auc_roc"]),
        "best_val_macro_f1": float(best_res["val_report"]["macro_f1"]),
        "best_val_ece": float(best_res["val_report"]["ece"]),
        "checkpoint_path": best_res["checkpoint"],
    }


def run_from_config(
    config_or_path: Union[str, Path, Dict[str, Any]],
    *,
    eval_test: bool = False,
    seed_override: Optional[int] = None,
    device_override: Optional[str] = None,
    root: Optional[Union[str, Path]] = None,
    use_wandb: bool = False,
    wandb_entity: str = DEFAULT_WANDB_ENTITY,
    wandb_project: str = DEFAULT_WANDB_PROJECT,
    round_name: Optional[str] = None,
    owner: Optional[str] = None,
    parent_hash: str = "root-baseline",
    hypothesis: Optional[str] = None,
    force_duplicate: bool = False,
    push_hf: bool = False,
    hf_org: str = DEFAULT_HF_ORG,
    hf_min_auc: Optional[float] = None,
    hf_staging_dir: Union[str, Path] = "tmp/hf_staging",
    keep_hf_staging: bool = False,
) -> Dict[str, Any]:
    """Run full YAML-configured multimodal training (and optional frozen test evaluation)."""
    if push_hf and (not hf_org or not str(hf_org).strip()):
        raise ValueError("--push-hf requires a non-empty Hugging Face org. Pass --hf-org or set HF_ORG.")

    cfg = copy.deepcopy(load_fusion_config(config_or_path))
    train_cfg = cfg.setdefault("train", {})
    eval_cfg = cfg.setdefault("eval", {})

    if device_override is not None:
        train_cfg["device"] = device_override

    if seed_override is not None:
        seeds = [int(seed_override)]
    elif "seeds" in train_cfg and train_cfg["seeds"]:
        seeds = [int(s) for s in train_cfg["seeds"]]
    else:
        seeds = [int(train_cfg.get("seed", 42))]

    run_test = bool(eval_test or eval_cfg.get("run_test", False))
    splits = ("train", "val", "test") if run_test else ("train", "val")

    resolved_cfg = build_resolved_config(config_or_path, root=root)
    resolved_cfg.setdefault("train", {})["seeds"] = seeds
    config_hash = compute_config_hash(resolved_cfg)

    config_stem = Path(config_or_path).stem if not isinstance(config_or_path, dict) else "dict"
    name_parts = [p for p in (round_name, owner, config_stem, config_hash) if p]
    run_name = sanitize_run_name("_".join(name_parts))

    wandb_mode = os.getenv("WANDB_MODE", "online").strip().lower()
    wandb_enabled = bool(use_wandb) and wandb_mode != "disabled"
    wandb_mod: Any = None
    wandb_run: Any = None

    if wandb_enabled:
        if not force_duplicate:
            check_duplicate_wandb_run(config_hash, wandb_entity, wandb_project, allow_retry_failed=True)
        import wandb as wandb_mod

        tags = ["rounds-0-1", f"parent:{parent_hash}"]
        if round_name:
            tags.append(round_name)
        if owner:
            tags.append(owner)
        wandb_run = wandb_mod.init(
            entity=wandb_entity,
            project=wandb_project,
            name=run_name,
            group=round_name,
            tags=tags,
            config={
                **resolved_cfg,
                "config_hash": config_hash,
                "parent_hash": parent_hash,
                "hypothesis": hypothesis or "",
                "owner": owner or "",
            },
        )

    results: List[Dict[str, Any]] = []
    wandb_step_offset = 0
    is_multi_seed = len(seeds) > 1
    selection_metric = str(train_cfg.get("selection_metric", "auc_roc"))
    aggregate: Dict[str, Any] = {}
    try:
        for seed in seeds:
            cfg_seed = copy.deepcopy(cfg)
            cfg_seed["train"]["seed"] = seed
            set_seed(seed)

            datasets, loaders = build_dataloaders(cfg_seed, splits=splits, root=root)
            model = MultimodalFusionNet.from_config(cfg_seed)
            criterion = build_criterion(cfg_seed, train_dataset=datasets["train"])

            trainer = FusionTrainer(cfg_seed, model=model, criterion=criterion, root=root)
            wandb_prefix = f"seed_{seed}/" if is_multi_seed else ""
            history_df = trainer.fit(
                loaders["train"],
                loaders["val"],
                seed=seed,
                wandb_run=wandb_run,
                wandb_step_offset=wandb_step_offset,
                wandb_prefix=wandb_prefix,
            )
            wandb_step_offset += len(history_df)

            val_losses, val_report, val_preds = trainer.evaluate(
                loaders["val"], tune_threshold=True, seed=seed
            )
            val_preds.to_csv(trainer.outputs_dir / f"val_predictions_seed{seed}.csv", index=False)

            ckpt_path = str(trainer.checkpoint_dir / f"fusion_seed{seed}.pt")
            seed_summary: Dict[str, Any] = {
                "seed": seed,
                "best_epoch": trainer.best_epoch,
                "checkpoint": ckpt_path,
                "val_losses": val_losses,
                "val_report": val_report.to_dict(),
                "history_rows": len(history_df),
            }

            if push_hf:
                best_auc = float(val_report.auc_roc)
                if hf_min_auc is not None and (math.isnan(best_auc) or best_auc < float(hf_min_auc)):
                    logger.info(
                        "Skipping HF Hub upload: val_auc_roc=%.4f < hf_min_auc=%.4f.",
                        best_auc,
                        float(hf_min_auc),
                    )
                else:
                    try:
                        hf_repo_id = push_run_to_hf(
                            hf_org=hf_org,
                            run_name=run_name,
                            config_hash=config_hash,
                            parent_hash=parent_hash,
                            hypothesis=hypothesis,
                            resolved_cfg=resolved_cfg,
                            val_metrics={"val_report": val_report.to_dict(), "val_losses": val_losses},
                            wandb_url=getattr(wandb_run, "url", None) if wandb_run is not None else None,
                            checkpoint_path=ckpt_path,
                            staging_root=hf_staging_dir,
                            private=True,
                            cleanup_after_upload=not keep_hf_staging,
                        )
                        seed_summary["hf_repo_id"] = hf_repo_id
                        if wandb_run is not None:
                            wandb_run.summary["hf_repo_id"] = hf_repo_id
                        logger.info("Uploaded fusion run to Hugging Face Hub: %s", hf_repo_id)
                    except Exception as exc:
                        logger.error(
                            "Hugging Face Hub upload failed (%s: %s). Local checkpoint preserved at %s.",
                            type(exc).__name__,
                            exc,
                            ckpt_path,
                        )

            if run_test:
                test_losses, test_report, test_preds = trainer.evaluate(
                    loaders["test"],
                    threshold=val_report.threshold,
                    run_bootstrap=True,
                    seed=seed,
                )
                (trainer.outputs_dir / f"test_report_seed{seed}.json").write_text(
                    json.dumps(test_report.to_dict(), indent=2),
                    encoding="utf-8",
                )
                test_preds.to_csv(trainer.outputs_dir / f"test_predictions_seed{seed}.csv", index=False)
                seed_summary["test_losses"] = test_losses
                seed_summary["test_report"] = test_report.to_dict()

            results.append(seed_summary)

        aggregate = aggregate_seed_summaries(results, selection_metric=selection_metric)
        if wandb_run is not None and aggregate:
            wandb_run.summary.update(
                {
                    **aggregate,
                    "config_hash": config_hash,
                    "parent_hash": parent_hash,
                }
            )
    finally:
        if wandb_mod is not None and wandb_run is not None:
            wandb_mod.finish()

    return {"config_hash": config_hash, "aggregate": aggregate, "seeds": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MultimodalFusionNet from a YAML config.")
    parser.add_argument("--config", default="configs/train_fusion.yaml", help="Path to fusion YAML config.")
    parser.add_argument("--eval-test", action="store_true", help="Evaluate frozen best checkpoint on test split.")
    parser.add_argument("--seed", type=int, default=None, help="Override seed(s) in config.")
    parser.add_argument("--device", default=None, help="Override device (auto | cuda | cpu).")
    parser.add_argument("--use-wandb", dest="use_wandb", action="store_true", default=False, help="Enable W&B logging.")
    parser.add_argument("--no-wandb", dest="use_wandb", action="store_false", help="Disable W&B logging.")
    parser.add_argument("--wandb-entity", default=DEFAULT_WANDB_ENTITY, help="W&B entity name.")
    parser.add_argument("--wandb-project", default=DEFAULT_WANDB_PROJECT, help="W&B project name.")
    parser.add_argument("--round", dest="round_name", default=None, help="Experiment round tag (e.g., round-0).")
    parser.add_argument("--owner", default=None, help="Teammate/owner tag (e.g., youssef).")
    parser.add_argument("--parent-hash", default="root-baseline", help="Parent config hash for lineage.")
    parser.add_argument("--hypothesis", default="", help="Short description of what this run tests.")
    parser.add_argument("--force-duplicate", action="store_true", help="Bypass W&B duplicate-run check.")
    parser.add_argument("--push-hf", action="store_true", default=False, help="Upload completed run to HF Hub.")
    parser.add_argument("--hf-org", default=DEFAULT_HF_ORG, help="Hugging Face organization slug.")
    parser.add_argument("--hf-min-auc", type=float, default=None, help="Only push to HF if best val AUC >= threshold.")
    parser.add_argument("--hf-staging-dir", default="tmp/hf_staging", help="Local gitignored staging directory.")
    parser.add_argument("--keep-hf-staging", action="store_true", default=False, help="Keep staging folder after upload.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = run_from_config(
        args.config,
        eval_test=args.eval_test,
        seed_override=args.seed,
        device_override=args.device,
        use_wandb=args.use_wandb,
        wandb_entity=args.wandb_entity,
        wandb_project=args.wandb_project,
        round_name=args.round_name,
        owner=args.owner,
        parent_hash=args.parent_hash,
        hypothesis=args.hypothesis,
        force_duplicate=args.force_duplicate,
        push_hf=args.push_hf,
        hf_org=args.hf_org,
        hf_min_auc=args.hf_min_auc,
        hf_staging_dir=args.hf_staging_dir,
        keep_hf_staging=args.keep_hf_staging,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
