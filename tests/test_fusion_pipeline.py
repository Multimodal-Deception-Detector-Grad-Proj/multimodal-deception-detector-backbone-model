"""Tests for YAML-driven multimodal fusion config, dataset loading, and training."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
pd = pytest.importorskip("pandas")

from src.common.constants import AUDIO_CHANNEL_INDEX  # noqa: E402
from src.dataset.multimodal_dataset import MultimodalDataset, build_dataloaders  # noqa: E402
from src.models.fusion_net import MultimodalFusionNet, fusion_model_kwargs  # noqa: E402
from src.training.train_fusion import run_from_config  # noqa: E402


def _write_dummy_extracted_dataset(
    root: Path,
    *,
    t_frames: int = 40,
    l_txt: int = 12,
    d_vis: int = 10,
    d_aud: int = 64,
    d_txt: int = 32,
) -> Path:
    vis_dir = root / "visual"
    vis_mask_dir = root / "visual_masks"
    aud_dir = root / "audio"
    txt_dir = root / "text"
    for d in (vis_dir, vis_mask_dir, aud_dir, txt_dir):
        d.mkdir(parents=True, exist_ok=True)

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

    for idx, (split, subj, clip_id, label) in enumerate(specs):
        rows.append(
            {
                "clip_id": clip_id,
                "relative_path": f"deception/{subj}/{clip_id}.mp4",
                "split": split,
                "label": label,
            }
        )

        # Visual: test both dict format and (1, T, D) + sibling mask format
        v_feats = torch.randn(t_frames, d_vis)
        v_mask = torch.ones(t_frames, dtype=torch.bool)
        if idx == 0:
            torch.save({"visual_feats": v_feats, "visual_mask": v_mask}, vis_dir / f"{clip_id}.pt")
        else:
            torch.save(v_feats.unsqueeze(0), vis_dir / f"{clip_id}.pt")
            torch.save(v_mask.unsqueeze(0), vis_mask_dir / f"{clip_id}.pt")

        # Audio: make one sample have audio_present=False, others valid
        a_feats = torch.randn(t_frames, d_aud)
        a_present = idx != 1
        if a_present:
            a_feats[:, AUDIO_CHANNEL_INDEX["valid"]] = 1.0
        else:
            a_feats.zero_()
        (aud_dir / split).mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "audio_feats": a_feats,
                "audio_present": torch.tensor(a_present, dtype=torch.bool),
                "label": torch.tensor(label, dtype=torch.long),
                "clip_id": clip_id,
            },
            aud_dir / split / f"{clip_id}.pt",
        )

        # Text: omit one clip on purpose to test partial missing modality handling
        if idx != 2:
            t_feats = torch.randn(l_txt, d_txt)
            t_mask = torch.ones(l_txt, dtype=torch.bool)
            align = torch.zeros(l_txt, 2, dtype=torch.long)
            align[:, 0] = torch.arange(l_txt)
            align[:, 1] = torch.arange(l_txt) + 1
            torch.save(
                {
                    "text_feats": t_feats,
                    "text_mask": t_mask,
                    "alignment_indices": align,
                    "label": torch.tensor(label, dtype=torch.long),
                    "clip_id": clip_id,
                },
                txt_dir / f"{clip_id}.pt",
            )

    # Extra clip with no extracted files on disk -> should be skipped when require_any_modality=True
    rows.append(
        {
            "clip_id": "missing_all_truth1",
            "relative_path": "truth/subj_missing/missing_all_truth1.mp4",
            "split": "train",
            "label": 0,
        }
    )

    splits_csv = root / "splits.csv"
    pd.DataFrame(rows).to_csv(splits_csv, index=False)

    cfg = {
        "data": {
            "splits_csv": str(splits_csv),
            "visual_dir": str(vis_dir),
            "visual_mask_dir": str(vis_mask_dir),
            "audio_dir": str(aud_dir),
            "text_dir": str(txt_dir),
            "target_t": t_frames,
            "l_txt": l_txt,
            "d_vis": d_vis,
            "d_aud": d_aud,
            "d_txt": d_txt,
            "require_any_modality": True,
        },
        "model": {
            "d_model": 32,
            "conv_kernel_size": 3,
            "p_drop": 0.1,
            "use_softmax_gate": True,
            "use_interaction": True,
            "k_padding": 1,
            "use_span_qkv": False,
            "use_attentive_pool": True,
            "classifier_dropout": 0.1,
            "conflict_d_share": 16,
            "conflict_min_shift": 10,
        },
        "loss": {
            "lambda_aux": 0.3,
            "lambda_conflict": 0.1,
            "label_smoothing": 0.05,
            "apply_smoothing_to_aux": True,
            "use_pos_weight": True,
        },
        "train": {
            "seed": 7,
            "seeds": [7],
            "device": "cpu",
            "batch_size": 2,
            "num_workers": 0,
            "epochs": 2,
            "patience": 2,
            "lr": 1e-3,
            "weight_decay": 1e-2,
            "grad_clip": 1.0,
            "amp": False,
            "selection_metric": "auc_roc",
            "checkpoint_dir": str(root / "checkpoints"),
            "outputs_dir": str(root / "outputs"),
        },
        "eval": {
            "aggregation_mode": "prob_mean",
            "threshold_criterion": "macro_f1",
            "max_fpr": 0.10,
            "n_ece_bins": 5,
            "n_bootstraps": 10,
            "ci_level": 0.95,
            "run_test": False,
        },
    }
    cfg_path = root / "train_fusion.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def test_repository_fusion_config_builds_model():
    model = MultimodalFusionNet.from_config("configs/train_fusion.yaml")
    assert model.d_model == 128
    assert model.use_interaction is True


def test_invalid_fusion_configs_rejected():
    with pytest.raises(KeyError, match="model"):
        fusion_model_kwargs({"data": {"d_vis": 58}})
    with pytest.raises(ValueError, match="Unknown"):
        fusion_model_kwargs({"model": {"unknown_key": 1}})
    with pytest.raises(ValueError, match="odd integer"):
        fusion_model_kwargs({"model": {"conv_kernel_size": 4}})
    with pytest.raises(ValueError, match="d_model"):
        fusion_model_kwargs({"model": {"d_model": True}})
    with pytest.raises(ValueError, match="p_drop"):
        fusion_model_kwargs({"model": {"p_drop": 1.2}})


def test_multimodal_dataset_handles_missing_and_formats(tmp_path):
    cfg_path = _write_dummy_extracted_dataset(tmp_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    datasets, loaders = build_dataloaders(cfg, splits=("train", "val", "test"), root=tmp_path)
    assert len(datasets["train"]) == 4  # 5th clip had no files -> skipped
    assert len(datasets["val"]) == 2
    assert len(datasets["test"]) == 2

    # Sample 1 had audio_present=False -> all-False audio_mask
    s1 = datasets["train"][1]
    assert not s1["audio_mask"].any()
    assert torch.equal(s1["audio_feats"], torch.zeros_like(s1["audio_feats"]))

    # Sample 2 had missing text .pt -> all-False text_mask
    s2 = datasets["train"][2]
    assert not s2["text_mask"].any()
    assert s2["subject_id"] == "subj_tr_2"

    batch = next(iter(loaders["train"]))
    assert batch.visual_feats.shape == (2, 40, 10)
    assert batch.audio_feats.shape == (2, 40, 64)
    assert batch.text_feats.shape == (2, 12, 32)
    assert len(batch.clip_id) == 2


def test_end_to_end_fusion_training_from_yaml(tmp_path):
    cfg_path = _write_dummy_extracted_dataset(tmp_path)
    summary = run_from_config(cfg_path, eval_test=True, root=tmp_path)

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


def test_multi_seed_wandb_logging_monotonic_and_aggregate(tmp_path, monkeypatch):
    import sys
    import types

    cfg_path = _write_dummy_extracted_dataset(tmp_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["train"]["seeds"] = [7, 11]
    cfg["train"]["epochs"] = 2
    cfg["train"]["patience"] = 2
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    logged_steps = []
    logged_keys = []

    class FakeWandbRun:
        def __init__(self):
            self.url = "https://wandb.ai/org/proj/runs/fake"
            self.summary = {}

        def log(self, payload, step=None):
            logged_steps.append(step)
            logged_keys.append(set(payload.keys()))

    fake_run = FakeWandbRun()
    fake_wandb = types.SimpleNamespace(
        init=lambda **kwargs: fake_run,
        finish=lambda: None,
    )
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    summary = run_from_config(cfg_path, use_wandb=True, force_duplicate=True, root=tmp_path)
    assert len(summary["seeds"]) == 2
    assert logged_steps == [1, 2, 3, 4]
    assert all(a < b for a, b in zip(logged_steps, logged_steps[1:]))
    assert any(k.startswith("seed_7/") for k in logged_keys[0])
    assert any(k.startswith("seed_11/") for k in logged_keys[2])

    agg = summary["aggregate"]
    assert agg["num_seeds"] == 2
    assert "mean_val_auc_roc" in agg and "std_val_auc_roc" in agg
    assert "best_seed" in agg and "best_val_auc_roc" in agg
    assert fake_run.summary["num_seeds"] == 2
    assert fake_run.summary["mean_val_auc_roc"] == agg["mean_val_auc_roc"]
