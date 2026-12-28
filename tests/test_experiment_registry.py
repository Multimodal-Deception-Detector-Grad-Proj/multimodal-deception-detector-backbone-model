"""Unit tests for deterministic experiment hashing and W&B duplicate-check behavior."""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import types

import yaml

from src.common.experiment_registry import (
    build_resolved_config,
    check_duplicate_hf_repo,
    check_duplicate_wandb_run,
    compute_config_hash,
    push_run_to_hf,
)


def _sample_resolved_cfg() -> dict:
    return {
        "data": {"splits_csv": "data/splits/subject_isolated_splits.csv", "d_vis": 58},
        "model": {"use_interaction": True, "d_model": 128},
        "loss": {"lambda_aux": 0.3, "lambda_conflict": 0.0},
        "train": {
            "device": "cuda",
            "num_workers": 4,
            "checkpoint_dir": "checkpoints/fusion",
            "outputs_dir": "outputs/fusion",
            "seeds": [42],
        },
        "eval": {"n_bootstraps": 1000, "run_test": False},
        "backbone_configs": {
            "audio_config": {
                "audio": {
                    "data_dir": "/home/userA/data",
                    "checkpoint_dir": "/home/userA/ckpts",
                    "model": {"prosody_only": True, "d_hidden": 48},
                }
            },
            "visual_config": {
                "visual": {
                    "openface_bin": "/usr/local/bin/FeatureExtraction",
                    "device": "cuda",
                    "output_dir": "/home/userA/out",
                    "hidden_dim": 64,
                }
            },
        },
    }


def test_compute_config_hash_ignores_runtime_keys():
    cfg_a = _sample_resolved_cfg()
    cfg_b = copy.deepcopy(cfg_a)
    cfg_b["train"]["device"] = "cpu"
    cfg_b["train"]["num_workers"] = 0
    cfg_b["train"]["checkpoint_dir"] = "/tmp/other_ckpts"
    cfg_b["train"]["outputs_dir"] = "/tmp/other_outputs"
    cfg_b["eval"]["n_bootstraps"] = 50
    cfg_b["backbone_configs"]["audio_config"]["audio"]["data_dir"] = "/other/data"
    cfg_b["backbone_configs"]["audio_config"]["audio"]["checkpoint_dir"] = "/other/ckpts"
    cfg_b["backbone_configs"]["visual_config"]["visual"]["openface_bin"] = "/other/OpenFace"
    cfg_b["backbone_configs"]["visual_config"]["visual"]["device"] = "cpu"
    cfg_b["backbone_configs"]["visual_config"]["visual"]["output_dir"] = "/other/out"

    h_a = compute_config_hash(cfg_a)
    h_b = compute_config_hash(cfg_b)
    assert len(h_a) == 10
    assert h_a == h_b


def test_compute_config_hash_changes_on_hyperparameters_and_seeds():
    base = _sample_resolved_cfg()
    base_hash = compute_config_hash(base)

    c1 = copy.deepcopy(base)
    c1["model"]["use_interaction"] = False
    assert compute_config_hash(c1) != base_hash

    c2 = copy.deepcopy(base)
    c2["loss"]["lambda_conflict"] = 0.2
    assert compute_config_hash(c2) != base_hash

    c3 = copy.deepcopy(base)
    c3["train"]["seeds"] = [42, 123, 7]
    assert compute_config_hash(c3) != base_hash

    c4 = copy.deepcopy(base)
    c4["backbone_configs"]["audio_config"]["audio"]["model"]["prosody_only"] = False
    assert compute_config_hash(c4) != base_hash


def test_build_resolved_config_merges_backbone_and_splits_hash(tmp_path: Path):
    splits = tmp_path / "splits.csv"
    splits.write_text("clip_id,split\nc1,train\n", encoding="utf-8")

    backbone = tmp_path / "base_config.yaml"
    backbone.write_text(yaml.safe_dump({"audio": {"model": {"prosody_only": True}}}), encoding="utf-8")

    fusion = tmp_path / "train_fusion.yaml"
    fusion.write_text(
        yaml.safe_dump(
            {
                "data": {"splits_csv": str(splits)},
                "model": {"backbone_config": {"audio_config": str(backbone)}},
            }
        ),
        encoding="utf-8",
    )

    resolved = build_resolved_config(fusion, root=tmp_path)
    assert "splits_csv_sha256" in resolved
    assert resolved["backbone_configs"]["audio_config"]["audio"]["model"]["prosody_only"] is True


def test_duplicate_check_skips_when_offline_or_disabled(monkeypatch):
    for mode in ("offline", "disabled"):
        monkeypatch.setenv("WANDB_MODE", mode)
        check_duplicate_wandb_run("abc1234567", "ent", "proj")


def test_push_run_to_hf_stages_files_and_cleans_up(tmp_path: Path, monkeypatch):
    ckpt = tmp_path / "fusion_seed42.pt"
    ckpt.write_bytes(b"fake-checkpoint")
    staging_root = tmp_path / "tmp" / "hf_staging"

    recorded = {}

    class FakeHfApi:
        def create_repo(self, repo_id, repo_type, private, exist_ok):
            recorded["create_repo"] = (repo_id, repo_type, private, exist_ok)

        def upload_folder(self, folder_path, repo_id, repo_type):
            folder = Path(folder_path)
            recorded["stage_dir"] = folder
            recorded["files"] = sorted(p.name for p in folder.iterdir())
            recorded["readme"] = (folder / "README.md").read_text(encoding="utf-8")
            recorded["repo_id"] = repo_id
            recorded["repo_type"] = repo_type

        def repo_exists(self, repo_id, repo_type):
            return repo_id == "my-org/mdd-fusion-abc1234567" and repo_type == "model"

    fake_mod = types.SimpleNamespace(HfApi=FakeHfApi)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_mod)

    repo_id = push_run_to_hf(
        hf_org="my-org",
        run_name="round-0_youssef_r0_baseline_abc1234567",
        config_hash="abc1234567",
        parent_hash="root-baseline",
        hypothesis="Baseline fusion run",
        resolved_cfg={"model": {"use_interaction": True}},
        val_metrics={"auc_roc": 0.72},
        wandb_url="https://wandb.ai/org/proj/runs/xyz",
        checkpoint_path=ckpt,
        staging_root=staging_root,
        private=True,
        cleanup_after_upload=True,
    )

    assert repo_id == "my-org/mdd-fusion-abc1234567"
    assert recorded["create_repo"] == ("my-org/mdd-fusion-abc1234567", "model", True, True)
    assert recorded["files"] == ["README.md", "config_resolved.yaml", "fusion_seed42.pt", "val_metrics.json"]
    assert "abc1234567" in recorded["readme"]
    assert "https://wandb.ai/org/proj/runs/xyz" in recorded["readme"]
    assert "use_interaction: true" in recorded["readme"]
    assert not recorded["stage_dir"].exists()

    assert check_duplicate_hf_repo("abc1234567", "my-org") is True
    assert check_duplicate_hf_repo("0000000000", "my-org") is False
