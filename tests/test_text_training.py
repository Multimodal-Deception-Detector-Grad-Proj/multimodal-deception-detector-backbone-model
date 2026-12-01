"""Tests for YAML-driven unimodal text classification, dataset loading, and training."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
pd = pytest.importorskip("pandas")

from src.extractors.text.text_classifier import TextClassifier, text_model_kwargs  # noqa: E402
from src.training.train_text import run_text_from_config  # noqa: E402


def _write_dummy_text_dataset(root: Path, *, l_txt: int = 12, d_txt: int = 32) -> Path:
    txt_dir = root / "text"
    txt_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    specs = [
        ("train", "subj_tr_1", "subj_tr_1_truth1", 0),
        ("train", "subj_tr_1", "subj_tr_1_lie1", 1),
        ("train", "subj_tr_2", "subj_tr_2_truth1", 0),
        ("train", "subj_tr_2", "subj_tr_2_lie1", 1),
        ("val", "subj_va_1", "subj_va_1_truth1", 0),
        ("val", "subj_va_2", "subj_va_2_lie1", 1),
        ("test", "subj_te_1", "subj_te_1_truth1", 0),
        ("test", "subj_te_2", "subj_te_2_lie1", 1),
    ]

    for split, subj, clip_id, label in specs:
        rows.append(
            {
                "clip_id": clip_id,
                "relative_path": f"deception/{subj}/{clip_id}.mp4",
                "split": split,
                "label": label,
            }
        )
        torch.save(
            {
                "clip_id": clip_id,
                "split": split,
                "label": torch.tensor(label, dtype=torch.long),
                "text_feats": torch.randn(l_txt, d_txt),
                "text_mask": torch.ones(l_txt, dtype=torch.bool),
                "alignment_indices": torch.zeros(l_txt, 2, dtype=torch.long),
            },
            txt_dir / f"{clip_id}.pt",
        )

    splits_csv = root / "splits.csv"
    pd.DataFrame(rows).to_csv(splits_csv, index=False)

    cfg = {
        "text_encoder": {"model_name": "microsoft/deberta-v3-base", "max_len": l_txt},
        "export": {"text_dir": str(txt_dir)},
        "text": {
            "data_dir": str(txt_dir),
            "splits_csv": str(splits_csv),
            "checkpoint_dir": str(root / "checkpoints"),
            "outputs_dir": str(root / "outputs"),
            "model": {"d_in": d_txt, "d_model": 16, "dropout": 0.1},
            "train": {
                "epochs": 2,
                "patience": 2,
                "batch_size": 2,
                "num_workers": 0,
                "lr": 1e-3,
                "weight_decay": 1e-2,
                "grad_clip": 1.0,
                "label_smoothing": 0.05,
                "use_pos_weight": False,
                "amp": False,
                "device": "cpu",
                "selection_metric": "auc_roc",
                "seeds": [7],
            },
        },
    }
    cfg_path = root / "base_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def test_repository_base_config_builds_text_classifier():
    model = TextClassifier.from_config("configs/base_config.yaml")
    assert model.d_in == 768
    assert model.d_model == 128


def test_invalid_text_model_config_rejected():
    with pytest.raises(KeyError, match="text.model"):
        text_model_kwargs({"text": {}})
    with pytest.raises(ValueError, match="Unknown"):
        text_model_kwargs({"text": {"model": {"bad": 1}}})
    with pytest.raises(ValueError, match="d_model"):
        text_model_kwargs({"text": {"model": {"d_model": 1}}})
    with pytest.raises(ValueError, match="dropout"):
        text_model_kwargs({"text": {"model": {"dropout": 1.5}}})


def test_end_to_end_text_training_from_yaml(tmp_path):
    cfg_path = _write_dummy_text_dataset(tmp_path)
    summary = run_text_from_config(cfg_path, eval_test=True, root=tmp_path)

    assert len(summary["seeds"]) == 1
    seed_res = summary["seeds"][0]
    assert seed_res["history_rows"] == 2
    assert Path(seed_res["checkpoint"]).is_file()

    outputs_dir = tmp_path / "outputs"
    assert (outputs_dir / "history_seed7.csv").is_file()
    assert (outputs_dir / "val_report_seed7.json").is_file()
    assert (outputs_dir / "val_predictions_seed7.csv").is_file()
    assert (outputs_dir / "test_report_seed7.json").is_file()
    assert (outputs_dir / "test_predictions_seed7.csv").is_file()

    test_report = json.loads((outputs_dir / "test_report_seed7.json").read_text(encoding="utf-8"))
    assert test_report["num_clips"] == 2
    assert test_report["num_subjects"] == 2
