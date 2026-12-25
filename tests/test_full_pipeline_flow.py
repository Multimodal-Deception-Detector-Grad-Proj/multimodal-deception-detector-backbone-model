"""Data-independent end-to-end flow test covering Audio, Text, Visual, and Multimodal pipelines."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pd = pytest.importorskip("pandas")

from src.common.constants import AUDIO_CHANNEL_INDEX, D_AUD, D_TXT, D_VIS, L_TXT, TARGET_T  # noqa: E402
from src.common.contracts import check_audio_sample, check_text_sample  # noqa: E402
from src.common.visual_config import VisualConfig  # noqa: E402
from src.extractors.audio.audio_cnn import AudioClassifier  # noqa: E402
from src.extractors.visual.export_visual import export_visual_features  # noqa: E402
from src.extractors.text.text_classifier import TextClassifier  # noqa: E402
from src.models.fusion_net import MultimodalFusionNet  # noqa: E402
from src.training.train_audio import train_audio_from_config  # noqa: E402
from src.training.train_fusion import run_from_config  # noqa: E402
from src.training.train_text import run_text_from_config  # noqa: E402
from src.training.visual.dataset import SequenceData  # noqa: E402
from src.training.visual.experiment import Experiment  # noqa: E402
from src.dataset.multimodal_dataset import MultimodalDataset  # noqa: E402


def test_visual_export_is_manifest_keyed_and_fusion_compatible(tmp_path):
    """The visual cache/data representation must cross the fusion hand-off intact."""
    manifest = tmp_path / "splits.csv"
    pd.DataFrame(
        [{
            "clip_id": "clip_truth1",
            "relative_path": "data/raw/deception/speaker_a/clip_truth1.mp4",
            "split": "train",
            "label": 0,
        }]
    ).to_csv(manifest, index=False)

    data = SequenceData(
        X=np.array([[[1.0, 2.0, 3.0], [np.nan, 4.0, 5.0]]], dtype=np.float32),
        y=np.array([0], dtype=np.int64),
        video_ids=["deception\\speaker_a\\clip_truth1.mp4"],
        speakers=["speaker_a"],
        feature_names=["f0", "f1", "f2"],
        mask=np.array([[True, True]]),
    )
    visual_dir = tmp_path / "visual"
    assert export_visual_features(data, manifest, visual_dir) == 1

    ds = MultimodalDataset(
        manifest,
        "train",
        visual_dir=visual_dir,
        target_t=2,
        d_vis=3,
        root=tmp_path,
    )
    sample = ds[0]
    assert sample["clip_id"] == "clip_truth1"
    assert sample["visual_mask"].tolist() == [True, False]
    assert torch.equal(sample["visual_feats"][1], torch.zeros(3))


def _build_synthetic_workspace(root: Path):
    vis_dir = root / "data/processed/visual"
    aud_dir = root / "data/processed/audio"
    txt_dir = root / "data/processed/text"
    for d in (vis_dir, aud_dir, txt_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 8 clips across 6 speakers (train: 4 clips / 2 speakers, val: 2 / 2, test: 2 / 2)
    specs = [
        ("train", "spk_tr1", "spk_tr1_truth1", 0),
        ("train", "spk_tr1", "spk_tr1_lie1", 1),
        ("train", "spk_tr2", "spk_tr2_truth1", 0),
        ("train", "spk_tr2", "spk_tr2_lie1", 1),
        ("val", "spk_va1", "spk_va1_truth1", 0),
        ("val", "spk_va2", "spk_va2_lie1", 1),
        ("test", "spk_te1", "spk_te1_truth1", 0),
        ("test", "spk_te2", "spk_te2_lie1", 1),
    ]

    rows = []
    for idx, (split, spk, cid, label) in enumerate(specs):
        rows.append(
            {
                "clip_id": cid,
                "relative_path": f"deception/{spk}/{cid}.mp4",
                "split": split,
                "label": label,
            }
        )

        # 1. Visual .pt
        torch.save(
            {
                "visual_feats": torch.randn(TARGET_T, D_VIS),
                "visual_mask": torch.ones(TARGET_T, dtype=torch.bool),
            },
            vis_dir / f"{cid}.pt",
        )

        # 2. Audio .pt (contract-checked)
        a_feats = torch.zeros(TARGET_T, D_AUD, dtype=torch.float32)
        a_present = idx != 1  # exercise audio_present=False on 1 sample
        if a_present:
            a_feats[:100] = torch.randn(100, D_AUD)
            a_feats[:100, AUDIO_CHANNEL_INDEX["valid"]] = 1.0
        a_sample = {
            "audio_feats": a_feats,
            "label": torch.tensor(label, dtype=torch.long),
            "audio_present": torch.tensor(a_present, dtype=torch.bool),
            "audio_issues": "" if a_present else "near_silent",
            "clip_id": cid,
            "n_valid_frames": 100 if a_present else 0,
        }
        check_audio_sample(a_sample)
        (aud_dir / split).mkdir(parents=True, exist_ok=True)
        torch.save(a_sample, aud_dir / split / f"{cid}.pt")

        # 3. Text .pt (contract-checked)
        t_mask = torch.zeros(L_TXT, dtype=torch.bool)
        t_mask[:10] = True
        align = torch.zeros(L_TXT, 2, dtype=torch.long)
        align[:10, 0] = torch.arange(10) * 5
        align[:10, 1] = torch.arange(10) * 5 + 3
        t_sample = {
            "input_ids": torch.ones(L_TXT, dtype=torch.long),
            "text_feats": torch.randn(L_TXT, D_TXT, dtype=torch.float32),
            "text_mask": t_mask,
            "alignment_indices": align,
        }
        check_text_sample(t_sample)
        torch.save(
            {"clip_id": cid, "split": split, "label": torch.tensor(label, dtype=torch.long), **t_sample},
            txt_dir / f"{cid}.pt",
        )

    splits_csv = root / "splits.csv"
    pd.DataFrame(rows).to_csv(splits_csv, index=False)

    base_cfg = {
        "audio": {
            "data_dir": str(aud_dir),
            "checkpoint_dir": str(root / "checkpoints/audio"),
            "model": {"prosody_only": True, "d_hidden": 16, "dropout": 0.1, "d_latent": 32},
            "train": {"epochs": 2, "patience": 2, "batch_size": 2, "lr": 1e-3, "weight_decay": 0.0, "seeds": [0]},
            "augment": {"noise": 0.05, "max_time_mask": 4, "max_freq_mask": 2},
        },
        "text_encoder": {"model_name": "microsoft/deberta-v3-base", "max_len": L_TXT},
        "export": {"text_dir": str(txt_dir)},
        "text": {
            "data_dir": str(txt_dir),
            "splits_csv": str(splits_csv),
            "checkpoint_dir": str(root / "checkpoints/text"),
            "outputs_dir": str(root / "outputs/text"),
            "model": {"d_in": D_TXT, "d_model": 32, "dropout": 0.1},
            "train": {
                "epochs": 2,
                "patience": 2,
                "batch_size": 2,
                "lr": 1e-3,
                "weight_decay": 0.0,
                "label_smoothing": 0.05,
                "amp": False,
                "device": "cpu",
                "seeds": [0],
            },
        },
        "visual": {
            "data_dir": str(root / "data"),
            "output_dir": str(root / "outputs/visual"),
            "target_t": TARGET_T,
            "hidden_dim": 16,
            "epochs": 2,
            "patience": 2,
            "batch_size": 2,
            "device": "cpu",
            "val_frac": 0.25,
            "test_frac": 0.25,
            "seed": 0,
        },
    }
    base_cfg_path = root / "base_config.yaml"
    base_cfg_path.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")

    fusion_cfg = {
        "data": {
            "splits_csv": str(splits_csv),
            "visual_dir": str(vis_dir),
            "audio_dir": str(aud_dir),
            "text_dir": str(txt_dir),
            "target_t": TARGET_T,
            "l_txt": L_TXT,
            "d_vis": D_VIS,
            "d_aud": D_AUD,
            "d_txt": D_TXT,
            "require_any_modality": True,
        },
        "model": {
            "d_model": 32,
            "conv_kernel_size": 3,
            "p_drop": 0.1,
            "use_softmax_gate": True,
            "use_interaction": True,
            "k_padding": 2,
            "use_span_qkv": False,
            "use_attentive_pool": True,
            "classifier_dropout": 0.1,
            "conflict_d_share": 16,
            "conflict_min_shift": 10,
        },
        "loss": {"lambda_aux": 0.3, "lambda_conflict": 0.1, "label_smoothing": 0.05},
        "train": {
            "seed": 0,
            "seeds": [0],
            "device": "cpu",
            "batch_size": 2,
            "epochs": 2,
            "patience": 2,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "grad_clip": 1.0,
            "amp": False,
            "checkpoint_dir": str(root / "checkpoints/fusion"),
            "outputs_dir": str(root / "outputs/fusion"),
        },
        "eval": {"n_ece_bins": 5, "n_bootstraps": 10},
    }
    fusion_cfg_path = root / "train_fusion.yaml"
    fusion_cfg_path.write_text(yaml.safe_dump(fusion_cfg), encoding="utf-8")
    return base_cfg_path, fusion_cfg_path


def test_full_pipeline_end_to_end_flow(tmp_path):
    base_cfg_path, fusion_cfg_path = _build_synthetic_workspace(tmp_path)

    # 1. Audio pipeline: train -> checkpoint -> reload
    aud_summary = train_audio_from_config(base_cfg_path, device_override="cpu", root=tmp_path)
    aud_ckpt = Path(aud_summary["seeds"][0]["checkpoint"])
    assert aud_ckpt.is_file()
    aud_model = AudioClassifier.from_config(base_cfg_path)
    aud_model.load_state_dict(torch.load(aud_ckpt, map_location="cpu"))

    # 2. Text pipeline: train -> val + frozen test -> reload
    txt_summary = run_text_from_config(base_cfg_path, eval_test=True, root=tmp_path)
    txt_ckpt = Path(txt_summary["seeds"][0]["checkpoint"])
    assert txt_ckpt.is_file()
    txt_model = TextClassifier.from_config(base_cfg_path)
    txt_model.load_state_dict(torch.load(txt_ckpt, map_location="cpu")["model_state_dict"])

    # 3. Visual pipeline: VisualConfig.from_yaml -> Experiment.run
    vis_cfg = VisualConfig.from_yaml(base_cfg_path)
    n_clips = 12
    speakers = [f"spk_{i // 2}" for i in range(n_clips)]
    y = np.array([i % 2 for i in range(n_clips)], dtype=np.int64)
    seq_data = SequenceData(
        X=np.random.randn(n_clips, TARGET_T, D_VIS).astype(np.float32),
        y=y,
        video_ids=[f"v_{i}" for i in range(n_clips)],
        speakers=speakers,
        feature_names=[f"f_{j}" for j in range(D_VIS)],
        mask=np.ones((n_clips, TARGET_T), dtype=bool),
    )
    vis_res = Experiment(vis_cfg).run(seq_data)
    assert set(vis_res.metrics.index) == {"train", "val", "test"}

    # 4. Full Multimodal Fusion pipeline: train -> val + frozen test -> reload
    fusion_summary = run_from_config(fusion_cfg_path, eval_test=True, root=tmp_path)
    fusion_ckpt = Path(fusion_summary["seeds"][0]["checkpoint"])
    assert fusion_ckpt.is_file()
    fusion_model = MultimodalFusionNet.from_config(fusion_cfg_path)
    fusion_model.load_state_dict(torch.load(fusion_ckpt, map_location="cpu")["model_state_dict"])

    test_report = json.loads((tmp_path / "outputs/fusion/test_report_seed0.json").read_text(encoding="utf-8"))
    assert test_report["num_clips"] == 2
    assert test_report["num_subjects"] == 2
