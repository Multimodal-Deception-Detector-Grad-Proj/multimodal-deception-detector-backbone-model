"""Write visual features in the manifest-keyed format consumed by fusion.

The visual extraction cache intentionally uses parameter-dependent hashed file
names. That is ideal for cache invalidation but unsuitable as a multimodal
join key. This module is the small, explicit bridge between those concerns.
"""
from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Dict, Union

import numpy as np
import pandas as pd
import torch

if TYPE_CHECKING:
    from src.training.visual.dataset import SequenceData


def _normalise_relative_path(value: object) -> str:
    """Normalise a manifest/video id without allowing an absolute-path join."""
    return PurePosixPath(str(value).replace("\\", "/")).as_posix().lstrip("/")


def _path_keys(value: object) -> set[str]:
    """Return the manifest form and, when present, its path below ``data/raw``."""
    path = _normalise_relative_path(value)
    keys = {path}
    parts = PurePosixPath(path).parts
    for index in range(len(parts) - 1):
        if parts[index:index + 2] == ("data", "raw"):
            keys.add(PurePosixPath(*parts[index + 2:]).as_posix())
            break
    return keys


def _manifest_video_ids(splits_csv: Union[str, Path]) -> Dict[str, str]:
    manifest = Path(splits_csv)
    if not manifest.is_file():
        raise FileNotFoundError(f"Splits CSV not found: {manifest}")

    df = pd.read_csv(manifest)
    required = {"clip_id", "relative_path", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest {manifest} missing required columns: {sorted(missing)}")

    mapping: Dict[str, str] = {}
    for row in df.itertuples(index=False):
        clip_id = str(row.clip_id)
        for video_id in _path_keys(row.relative_path):
            existing = mapping.setdefault(video_id, clip_id)
            if existing != clip_id:
                raise ValueError(f"Manifest maps {video_id!r} to more than one clip_id")
    return mapping


def export_visual_features(
    data: "SequenceData",
    splits_csv: Union[str, Path],
    output_dir: Union[str, Path],
) -> int:
    """Export ``SequenceData`` into fusion's ``<clip_id>.pt`` artifact format.

    ``data.video_ids`` must be relative paths matching the manifest's
    ``relative_path`` values (or the portion below ``data/raw``). This
    deliberate path join prevents accidental basename collisions from joining
    features to the wrong subject or label.
    """
    if len(data.video_ids) != len(data.X) or len(data.mask) != len(data.X):
        raise ValueError("SequenceData video_ids, X, and mask must have the same number of clips")

    clip_ids = _manifest_video_ids(splits_csv)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    written = 0

    for video_id, features, mask in zip(data.video_ids, data.X, data.mask):
        matching_clip_ids = {clip_ids[key] for key in _path_keys(video_id) if key in clip_ids}
        if len(matching_clip_ids) != 1:
            raise ValueError(
                f"Visual video_id {video_id!r} has no unambiguous relative_path match in {splits_csv}"
            )
        clip_id = matching_clip_ids.pop()

        features = np.asarray(features, dtype=np.float32)
        mask = np.asarray(mask, dtype=bool)
        if features.ndim != 2 or mask.shape != features.shape[:1]:
            raise ValueError(
                f"Invalid visual sample for {video_id!r}: features {features.shape}, mask {mask.shape}"
            )
        finite_frames = np.isfinite(features).all(axis=-1)
        mask = mask & finite_frames
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        features[~mask] = 0.0

        torch.save(
            {
                "visual_feats": torch.from_numpy(features),
                "visual_mask": torch.from_numpy(mask),
                "clip_id": clip_id,
            },
            destination / f"{clip_id}.pt",
        )
        written += 1
    return written
