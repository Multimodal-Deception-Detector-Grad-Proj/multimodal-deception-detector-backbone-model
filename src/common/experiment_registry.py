"""Experiment configuration hashing and W&B duplicate-run prevention."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

logger = logging.getLogger(__name__)

DEFAULT_WANDB_ENTITY = os.getenv("WANDB_ENTITY", "multimodal-deception-detector-backbone-model")
DEFAULT_WANDB_PROJECT = os.getenv("WANDB_PROJECT", "multimodal-deception-detector-backbone-model")

_FUSION_IGNORED_PATHS = (
    ("train", "device"),
    ("train", "num_workers"),
    ("train", "checkpoint_dir"),
    ("train", "outputs_dir"),
    ("eval", "n_bootstraps"),
)

_BACKBONE_IGNORED_KEYS = {
    "openface_bin",
    "device",
    "output_dir",
    "outputs_dir",
    "checkpoint_dir",
    "data_dir",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _strip_keys_recursive(obj: Any, ignored_keys: set[str]) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_keys_recursive(v, ignored_keys) for k, v in obj.items() if k not in ignored_keys}
    if isinstance(obj, list):
        return [_strip_keys_recursive(v, ignored_keys) for v in obj]
    return obj


def _delete_path(d: Dict[str, Any], path: tuple[str, ...]) -> None:
    cur: Any = d
    for key in path[:-1]:
        if not isinstance(cur, dict) or key not in cur:
            return
        cur = cur[key]
    if isinstance(cur, dict):
        cur.pop(path[-1], None)


def sanitize_run_name(name: str) -> str:
    """Keep run names concise and safe across W&B/filesystems."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-")
    return cleaned or "fusion-run"


def build_resolved_config(
    fusion_cfg_path: Union[str, Path, Dict[str, Any]],
    *,
    root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load fusion YAML and merge referenced backbone configs + splits CSV checksum."""
    root_path = Path(root) if root is not None else Path.cwd()
    if isinstance(fusion_cfg_path, dict):
        fusion_cfg = copy.deepcopy(fusion_cfg_path)
    else:
        cfg_path = Path(fusion_cfg_path)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Fusion config not found: {cfg_path}")
        fusion_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    resolved: Dict[str, Any] = copy.deepcopy(fusion_cfg)
    backbone_cfg_refs = (
        fusion_cfg.get("model", {}).get("backbone_config", {})
        if isinstance(fusion_cfg.get("model"), dict)
        else {}
    )
    backbone_configs: Dict[str, Any] = {}
    if isinstance(backbone_cfg_refs, dict):
        for ref_key, ref_val in backbone_cfg_refs.items():
            if not ref_val:
                continue
            ref_path = Path(str(ref_val))
            if not ref_path.is_absolute():
                ref_path = root_path / ref_path
            if ref_path.is_file():
                backbone_configs[ref_key] = yaml.safe_load(ref_path.read_text(encoding="utf-8")) or {}
    if backbone_configs:
        resolved["backbone_configs"] = backbone_configs

    splits_val = fusion_cfg.get("data", {}).get("splits_csv") if isinstance(fusion_cfg.get("data"), dict) else None
    if splits_val:
        splits_path = Path(str(splits_val))
        if not splits_path.is_absolute():
            splits_path = root_path / splits_path
        if splits_path.is_file():
            resolved["splits_csv_sha256"] = _sha256_file(splits_path)

    return resolved


def compute_config_hash(resolved_cfg: Dict[str, Any]) -> str:
    """Return a deterministic 10-char lowercase SHA-256 hex digest ignoring runtime-only keys."""
    canonical = copy.deepcopy(resolved_cfg)
    for path in _FUSION_IGNORED_PATHS:
        _delete_path(canonical, path)

    if isinstance(canonical.get("backbone_configs"), dict):
        canonical["backbone_configs"] = _strip_keys_recursive(
            canonical["backbone_configs"], _BACKBONE_IGNORED_KEYS
        )

    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:10]


def check_duplicate_wandb_run(
    config_hash: str,
    entity: str,
    project: str,
    allow_retry_failed: bool = True,
) -> None:
    """Abort if a running/finished W&B run already exists with the same config_hash."""
    mode = os.getenv("WANDB_MODE", "online").strip().lower()
    if mode in ("offline", "disabled"):
        logger.info("Skipping W&B duplicate check because WANDB_MODE=%s.", mode)
        return

    import wandb

    api = wandb.Api()
    runs = api.runs(f"{entity}/{project}", filters={"config.config_hash": config_hash})
    blocked_states = {"running", "finished"} if allow_retry_failed else {"running", "finished", "crashed", "failed"}

    for run in runs:
        if str(run.state).lower() in blocked_states:
            raise RuntimeError(
                f"Duplicate W&B run detected for config_hash={config_hash}: "
                f"name={run.name!r}, state={run.state!r}, url={run.url}. "
                "Pass --force-duplicate to override."
            )
