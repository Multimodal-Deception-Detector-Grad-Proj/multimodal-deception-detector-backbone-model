"""Regression tests for jointly trainable AudioCNN/GRU fusion backbones."""
from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from src.dataset.dummy_loader import get_dummy_dataloader  # noqa: E402
from src.evaluation.losses import MultimodalDeceptionLoss  # noqa: E402
from src.extractors.audio.audio_cnn import AudioClassifier  # noqa: E402
from src.models.fusion_net import MultimodalFusionNet  # noqa: E402
from src.training.train_fusion import FusionTrainer  # noqa: E402
from src.training.visual.model import RNNClassifier  # noqa: E402


def _model(post):
    return MultimodalFusionNet(
        d_vis=10,
        d_aud=64,
        d_txt=12,
        d_model=16,
        use_interaction=True,
        conflict_min_shift=2,
        post_backbone_encoder=post,
        audio_backbone={"d_hidden": 16, "d_latent": 32, "p_drop": 0.0, "prosody_only": True},
        visual_backbone={
            "hidden_dim": 12,
            "num_layers": 1,
            "rnn_type": "gru",
            "bidirectional": False,
            "dropout": 0.0,
            "pooling": "attention",
        },
    )


@pytest.mark.parametrize(
    "post",
    [
        {"audio": "projector", "visual": "projector", "text": "projector"},
        {"audio": "temporal_conv", "visual": "temporal_conv", "text": "temporal_conv"},
    ],
)
def test_post_backbone_choices_share_one_masked_output_contract(post):
    batch = next(iter(get_dummy_dataloader(
        batch_size=3, num_samples=3, t_frames=8, l_tokens=5, d_vis=10, d_aud=64, d_txt=12,
    )))
    model = _model(post)
    encoded = model.encoder_bank(batch)

    assert encoded.H_a.shape == (3, 8, 16)
    assert encoded.H_v.shape == (3, 8, 16)
    assert encoded.H_t.shape == (3, 5, 16)
    assert torch.equal(encoded.H_a[~batch.audio_mask], torch.zeros_like(encoded.H_a[~batch.audio_mask]))
    assert torch.equal(encoded.H_v[~batch.visual_mask], torch.zeros_like(encoded.H_v[~batch.visual_mask]))
    assert torch.equal(encoded.H_t[~batch.text_mask], torch.zeros_like(encoded.H_t[~batch.text_mask]))


def test_multimodal_loss_updates_cnn_and_gru_and_uses_audio_sequence():
    batch = next(iter(get_dummy_dataloader(
        batch_size=4, num_samples=4, t_frames=8, l_tokens=5, d_vis=10, d_aud=64, d_txt=12,
        allow_empty_modalities=False,
    )))
    model = _model({"audio": "projector", "visual": "projector", "text": "projector"})
    seen = {}

    def capture_projector_input(_module, args):
        seen["audio_post_input_width"] = args[0].shape[-1]

    hook = model.encoder_bank.audio_post.register_forward_pre_hook(capture_projector_input)
    out = model(batch)
    loss = MultimodalDeceptionLoss(lambda_aux=0.3, lambda_conflict=0.0)(out, batch.label).total_loss
    loss.backward()
    hook.remove()

    assert seen["audio_post_input_width"] == model.encoder_bank.audio_backbone.d_hidden
    assert seen["audio_post_input_width"] != model.encoder_bank.audio_backbone.proj[0].out_features
    assert model.encoder_bank.audio_backbone.stem.weight.grad is not None
    assert model.encoder_bank.audio_backbone.stem.weight.grad.abs().sum() > 0
    assert model.encoder_bank.visual_backbone.rnn.weight_ih_l0.grad is not None
    assert model.encoder_bank.visual_backbone.rnn.weight_ih_l0.grad.abs().sum() > 0


def test_standalone_encoder_checkpoints_load_without_classifier_heads(tmp_path):
    audio_source = AudioClassifier(d_hidden=16, d_latent=32, p_drop=0.0, prosody_only=True)
    audio_path = tmp_path / "audio.pt"
    torch.save(audio_source.state_dict(), audio_path)

    visual_source = RNNClassifier(
        input_dim=10, hidden_dim=12, num_layers=1, rnn_type="gru", bidirectional=False, dropout=0.0,
    )
    visual_path = tmp_path / "visual.pt"
    torch.save({"model_state_dict": visual_source.state_dict()}, visual_path)

    model = _model({"audio": "projector", "visual": "projector", "text": "projector"})
    cfg = {
        "train": {
            "device": "cpu", "epochs": 1, "patience": 1, "lr": 1e-3, "weight_decay": 0.0,
            "audio_checkpoint": str(audio_path), "visual_checkpoint": str(visual_path),
            "freeze_backbones_epochs": 1, "backbone_lr_scale": 0.1,
        }
    }
    FusionTrainer(cfg, model, MultimodalDeceptionLoss(), root=tmp_path)

    assert torch.equal(model.encoder_bank.audio_backbone.stem.weight, audio_source.encoder.stem.weight)
    assert torch.equal(model.encoder_bank.visual_backbone.rnn.weight_ih_l0, visual_source.rnn.weight_ih_l0)
    assert not any(p.requires_grad for p in model.encoder_bank.audio_backbone.parameters())
    assert not any(p.requires_grad for p in model.encoder_bank.visual_backbone.parameters())
