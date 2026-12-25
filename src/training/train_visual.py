"""YAML-driven visual training entrypoint wrapping VisualConfig + Experiment.

Usage:
    python -m src.training.train_visual --config configs/base_config.yaml
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np

import pandas as pd
import torch

from src.common.visual_config import VisualConfig
from src.dataset.visual_dataset import HFDatasetLoader, VideoCatalog
from src.extractors.visual.export_visual import export_visual_features
from src.extractors.visual.features import FeatureStore
from src.extractors.visual.openface_store import OpenFaceTableStore
from src.extractors.visual.visual_feature_extractor import VisualFeatureExtractor
from src.training.visual.dataset import CachedFeatureLoader, FeatureSelector
from src.training.visual.experiment import Experiment


def load_visual_sequence_data(cfg: VisualConfig):
    """Load cached OpenFace-derived visual SequenceData using settings in VisualConfig."""
    loader = HFDatasetLoader(cfg.hf_repo_id, os.path.join(cfg.data_dir, "raw"), cfg.hf_folders)
    paths = loader.local_video_paths()
    if not paths:
        raise RuntimeError(f"No local videos found in {loader.local_dir}. Run HFDatasetLoader.download() first.")

    meta_df = VideoCatalog(loader.local_dir).build(paths)
    extractor = VisualFeatureExtractor(
        openface_bin_path=cfg.openface_bin,
        device=cfg.device,
        min_confidence=cfg.conf_thresh,
    )
    tables = OpenFaceTableStore(extractor, cfg.openface_cache_dir, workers=cfg.openface_workers)
    store = FeatureStore(extractor, tables, cfg.feature_cache_dir, target_t=cfg.target_t)
    quality_df = pd.read_csv(cfg.quality_report_path) if (cfg.use_quality_gate and os.path.exists(cfg.quality_report_path)) else None
    selector = FeatureSelector(cfg.include_prefixes, cfg.exclude_prefixes) if (cfg.include_prefixes or cfg.exclude_prefixes) else None
    return CachedFeatureLoader(store).load(meta_df, quality_df=quality_df, selector=selector)


def manifest_visual_splits(data, splits_csv: str) -> Dict[str, np.ndarray]:
    """Map the shared manifest's split assignment onto cached visual video IDs."""
    path = Path(splits_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Visual split manifest not found: {path}")
    manifest = pd.read_csv(path)
    required = {"relative_path", "split"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest {path} missing required columns: {sorted(missing)}")

    def key(value: object) -> str:
        value = str(value).replace("\\", "/").lstrip("/")
        return value.removeprefix("data/raw/")

    assignments = {}
    for row in manifest.itertuples(index=False):
        split = str(row.split).lower().strip()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Manifest {path} has unsupported split {split!r}")
        video_id = key(row.relative_path)
        if video_id in assignments:
            raise ValueError(f"Manifest contains duplicate relative_path {video_id!r}")
        assignments[video_id] = split

    result = {name: [] for name in ("train", "val", "test")}
    unknown = []
    for index, video_id in enumerate(data.video_ids):
        split = assignments.get(key(video_id))
        if split is None:
            unknown.append(video_id)
        else:
            result[split].append(index)
    if unknown:
        raise ValueError(f"{len(unknown)} visual videos are absent from {path}, e.g. {unknown[:3]}")
    if any(not indices for indices in result.values()):
        raise ValueError(f"Manifest {path} leaves an empty visual split")
    return {name: np.asarray(indices, dtype=int) for name, indices in result.items()}


def train_visual_from_config(
    config_path: str = "configs/base_config.yaml",
    *,
    seed_override: Optional[int] = None,
    device_override: Optional[str] = None,
) -> Path:
    overrides = {}
    if seed_override is not None:
        overrides["seed"] = seed_override
    if device_override is not None:
        overrides["device"] = device_override

    cfg = VisualConfig.from_yaml(config_path, **overrides)
    data = load_visual_sequence_data(cfg)
    if cfg.fusion_export_dir or cfg.splits_csv:
        if not (cfg.fusion_export_dir and cfg.splits_csv):
            raise ValueError("visual.fusion_export_dir and visual.splits_csv must be set together")
        export_visual_features(data, cfg.splits_csv, cfg.fusion_export_dir)
    split_indices = manifest_visual_splits(data, cfg.splits_csv) if cfg.splits_csv else None
    result = Experiment(cfg).run(data, splits=split_indices)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.metrics.to_csv(out_dir / f"metrics_{cfg.rnn_type}_seed{result.seed}.csv")
    result.predictions.to_csv(out_dir / f"predictions_{cfg.rnn_type}_seed{result.seed}.csv", index=False)

    ckpt_path = out_dir / f"visual_{cfg.rnn_type}_seed{result.seed}.pt"
    torch.save({"model_state_dict": result.model.state_dict(), "seed": result.seed, "config": cfg.__dict__}, ckpt_path)
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train visual RNNClassifier from base_config.yaml.")
    parser.add_argument("--config", default="configs/base_config.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    ckpt = train_visual_from_config(args.config, seed_override=args.seed, device_override=args.device)
    print(f"Saved visual checkpoint to {ckpt}")


if __name__ == "__main__":
    main()
