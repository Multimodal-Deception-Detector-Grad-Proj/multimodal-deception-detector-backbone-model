"""Experiment configuration hashing and W&B duplicate-run prevention."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

logger = logging.getLogger(__name__)

DEFAULT_WANDB_ENTITY = os.getenv("WANDB_ENTITY", "multimodal-deception-detector-backbone-model")
DEFAULT_WANDB_PROJECT = os.getenv("WANDB_PROJECT", "multimodal-deception-detector-backbone-model")
DEFAULT_HF_ORG = os.getenv("HF_ORG", "multimodal-deception-detector-backbone-mod")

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


def check_duplicate_hf_repo(config_hash: str, hf_org: str) -> bool:
    """Return True if `{hf_org}/mdd-fusion-{config_hash}` already exists on Hugging Face Hub."""
    from huggingface_hub import HfApi

    repo_id = f"{hf_org}/mdd-fusion-{config_hash}"
    api = HfApi()
    return bool(api.repo_exists(repo_id=repo_id, repo_type="model"))


def _build_hf_model_card(
    *,
    run_name: str,
    config_hash: str,
    parent_hash: Optional[str],
    hypothesis: Optional[str],
    resolved_cfg: Dict[str, Any],
    val_metrics: Dict[str, Any],
    wandb_url: Optional[str],
    private: bool,
) -> str:
    frontmatter = {
        "library_name": "pytorch",
        "tags": [
            "multimodal-deception-detection",
            "dolos",
            "fusion",
            f"config-hash-{config_hash}",
        ],
        "private": bool(private),
    }
    fm_yaml = yaml.safe_dump(frontmatter, sort_keys=False).strip()
    metrics_yaml = yaml.safe_dump(val_metrics, sort_keys=False).strip()
    cfg_yaml = yaml.safe_dump(resolved_cfg, sort_keys=False).strip()

    lines = [
        "---",
        fm_yaml,
        "---",
        "",
        f"# {run_name}",
        "",
        "## Experiment Metadata",
        f"- **config_hash:** `{config_hash}`",
        f"- **parent_hash:** `{parent_hash or 'none'}`",
        f"- **hypothesis:** {hypothesis or 'N/A'}",
        f"- **W&B Run:** {wandb_url or 'N/A'}",
        "",
        "## Validation Metrics",
        "```yaml",
        metrics_yaml,
        "```",
        "",
        "## Resolved Configuration",
        "```yaml",
        cfg_yaml,
        "```",
        "",
    ]
    return "\n".join(lines)


def push_run_to_hf(
    *,
    hf_org: str,
    run_name: str,
    config_hash: str,
    parent_hash: Optional[str],
    hypothesis: Optional[str],
    resolved_cfg: Dict[str, Any],
    val_metrics: Dict[str, Any],
    wandb_url: Optional[str],
    checkpoint_path: Union[str, Path],
    staging_root: Union[str, Path] = "tmp/hf_staging",
    private: bool = True,
    cleanup_after_upload: bool = True,
) -> str:
    """Stage checkpoint + metadata + model card and upload to a private Hugging Face Hub model repo."""
    if not hf_org or not str(hf_org).strip():
        raise ValueError("hf_org is empty. Pass --hf-org or set the HF_ORG environment variable.")

    from huggingface_hub import HfApi

    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found for HF upload: {ckpt}")

    safe_run = sanitize_run_name(run_name)
    stage_dir = Path(staging_root) / f"{safe_run}_{config_hash}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    repo_id = f"{hf_org.strip()}/mdd-fusion-{config_hash}"

    try:
        shutil.copy2(ckpt, stage_dir / ckpt.name)
        (stage_dir / "config_resolved.yaml").write_text(
            yaml.safe_dump(resolved_cfg, sort_keys=False),
            encoding="utf-8",
        )
        (stage_dir / "val_metrics.json").write_text(
            json.dumps(val_metrics, indent=2, default=str),
            encoding="utf-8",
        )
        model_card = _build_hf_model_card(
            run_name=run_name,
            config_hash=config_hash,
            parent_hash=parent_hash,
            hypothesis=hypothesis,
            resolved_cfg=resolved_cfg,
            val_metrics=val_metrics,
            wandb_url=wandb_url,
            private=private,
        )
        (stage_dir / "README.md").write_text(model_card, encoding="utf-8")

        api = HfApi()
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(folder_path=str(stage_dir), repo_id=repo_id, repo_type="model")
        return repo_id
    finally:
        if cleanup_after_upload and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
