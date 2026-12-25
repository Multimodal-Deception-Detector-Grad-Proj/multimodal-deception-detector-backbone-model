"""Concise tests for YAML-driven audio and visual config/training integration."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")

from src.common.constants import AUDIO_CHANNEL_INDEX, D_AUD, TARGET_T  # noqa: E402
from src.common.visual_config import VisualConfig  # noqa: E402
from src.extractors.audio.audio_cnn import AudioClassifier  # noqa: E402
from src.training.train_audio import train_audio_from_config  # noqa: E402
from src.training.visual.model import RNNClassifier  # noqa: E402


def test_visual_from_yaml_builds_model():
    cfg = VisualConfig.from_yaml("configs/base_config.yaml")
    model = RNNClassifier.from_config(cfg, input_dim=58)
    assert cfg.rnn_type == "gru"
    assert model.embedding_dim == cfg.hidden_dim


def test_visual_from_yaml_rejects_unknown_keys():
    with pytest.raises(ValueError, match="Unknown visual"):
        VisualConfig.from_yaml({"visual": {"bad_key": 123}})


def test_train_audio_from_config(tmp_path):
    data_dir = tmp_path / "audio"
    for split, items in [("train", [("c1_truth1", 0), ("c2_lie1", 1)]), ("val", [("c3_truth1", 0), ("c4_lie1", 1)])]:
        (data_dir / split).mkdir(parents=True, exist_ok=True)
        for cid, label in items:
            feats = torch.randn(TARGET_T, D_AUD)
            feats[:, AUDIO_CHANNEL_INDEX["valid"]] = 1.0
            torch.save(
                {
                    "audio_feats": feats,
                    "label": torch.tensor(label, dtype=torch.long),
                    "audio_present": torch.tensor(True, dtype=torch.bool),
                    "clip_id": cid,
                },
                data_dir / split / f"{cid}.pt",
            )

    cfg = {
        "audio": {
            "data_dir": str(data_dir),
            "checkpoint_dir": str(tmp_path / "ckpts"),
            "model": {"prosody_only": True, "d_hidden": 16, "dropout": 0.1, "d_latent": 32},
            "train": {"epochs": 2, "patience": 2, "batch_size": 2, "lr": 1e-3, "weight_decay": 0.0, "seeds": [3]},
            "augment": {"noise": 0.05, "max_time_mask": 4, "max_freq_mask": 2},
        }
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    summary = train_audio_from_config(cfg_path, device_override="cpu", root=tmp_path)
    ckpt = Path(summary["seeds"][0]["checkpoint"])
    assert ckpt.is_file()

    model = AudioClassifier.from_config(cfg_path)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
