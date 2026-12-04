"""Trainable modality backbones plus interchangeable shared-space adapters."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.extractors.audio.audio_cnn import AudioCNN
from src.training.visual.model import RNNClassifier

from .conv_encoder import TemporalConvEncoder
from .pooling import Masked3DPooling
from .projector import ModalityProjector


@dataclass
class EncoderOutputs:
    """Shared-dimension sequence and pooled outputs for all three modalities."""
    H_v: torch.Tensor
    H_a: torch.Tensor
    H_t: torch.Tensor
    P_v_raw: torch.Tensor
    P_a_raw: torch.Tensor
    P_t_raw: torch.Tensor
    vis_mask: torch.Tensor
    aud_mask: torch.Tensor
    txt_mask: torch.Tensor


_MODALITIES = ("audio", "visual", "text")
_POST_ENCODERS = {"projector", "temporal_conv"}


def _choice_map(values: Optional[Dict[str, str]]) -> Dict[str, str]:
    values = values or {}
    unknown = set(values) - set(_MODALITIES)
    if unknown:
        raise ValueError(f"Unknown post-backbone modalities: {sorted(unknown)}")
    choices = {name: str(values.get(name, "projector")) for name in _MODALITIES}
    invalid = {name: value for name, value in choices.items() if value not in _POST_ENCODERS}
    if invalid:
        raise ValueError(f"post_backbone_encoder values must be {sorted(_POST_ENCODERS)}, got {invalid}")
    return choices


class TemporalEncoderBank(nn.Module):
    """Encode raw modality tensors for fusion.

    AudioCNN and the visual GRU are part of this module, so gradients from the
    multimodal loss train them. Their learned temporal outputs are followed by
    exactly one adapter: a lightweight projector *or* a TCN. Text starts with
    fixed/precomputed DeBERTa embeddings and uses the selected adapter.
    """

    def __init__(
        self,
        d_vis: int,
        d_aud: int,
        d_txt: int,
        d_model: int,
        conv_kernel_size: int = 3,
        post_backbone_encoder: Optional[Dict[str, str]] = None,
        projector_dropout: float = 0.0,
        audio_backbone: Optional[Dict[str, Any]] = None,
        visual_backbone: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.post_backbone_encoder = _choice_map(post_backbone_encoder)

        audio_cfg = {
            "d_hidden": 48,
            "d_latent": 256,
            "p_drop": 0.0,
            "prosody_only": False,
            **(audio_backbone or {}),
        }
        allowed_audio = {"d_hidden", "d_latent", "p_drop", "prosody_only"}
        unknown_audio = set(audio_cfg) - allowed_audio
        if unknown_audio:
            raise ValueError(f"Unknown audio_backbone settings: {sorted(unknown_audio)}")
        self.audio_backbone = AudioCNN(d_in=d_aud, **audio_cfg)

        visual_cfg = {
            "hidden_dim": 64,
            "num_layers": 1,
            "rnn_type": "gru",
            "bidirectional": False,
            "dropout": 0.0,
            "pooling": "attention",
            **(visual_backbone or {}),
        }
        allowed_visual = {"hidden_dim", "num_layers", "rnn_type", "bidirectional", "dropout", "pooling"}
        unknown_visual = set(visual_cfg) - allowed_visual
        if unknown_visual:
            raise ValueError(f"Unknown visual_backbone settings: {sorted(unknown_visual)}")
        self.visual_backbone = RNNClassifier(input_dim=d_vis, **visual_cfg)

        self.audio_post = self._make_post_encoder(
            self.post_backbone_encoder["audio"], self.audio_backbone.d_hidden, d_model,
            projector_dropout, conv_kernel_size,
        )
        self.visual_post = self._make_post_encoder(
            self.post_backbone_encoder["visual"], self.visual_backbone.embedding_dim, d_model,
            projector_dropout, conv_kernel_size,
        )
        self.text_post = self._make_post_encoder(
            self.post_backbone_encoder["text"], d_txt, d_model, projector_dropout, conv_kernel_size,
        )

        self.vis_pool = Masked3DPooling(d_model)
        self.aud_pool = Masked3DPooling(d_model)
        self.txt_pool = Masked3DPooling(d_model)

    @staticmethod
    def _make_post_encoder(
        kind: str, d_in: int, d_model: int, projector_dropout: float, conv_kernel_size: int,
    ) -> nn.Module:
        if kind == "projector":
            return ModalityProjector(d_in, d_model, dropout=projector_dropout)
        return TemporalConvEncoder(d_in, d_model, conv_kernel_size)

    # Compatibility aliases. These name the selected adapters, while the CNN
    # and GRU are exposed as audio_backbone and visual_backbone.
    @property
    def vis_encoder(self) -> nn.Module:
        return self.visual_post

    @property
    def aud_encoder(self) -> nn.Module:
        return self.audio_post

    @property
    def txt_encoder(self) -> nn.Module:
        return self.text_post

    def backbone_modules(self) -> tuple[nn.Module, nn.Module]:
        return self.audio_backbone, self.visual_backbone

    def set_backbones_trainable(self, trainable: bool) -> None:
        for module in self.backbone_modules():
            for parameter in module.parameters():
                parameter.requires_grad_(trainable)

    def forward(self, batch) -> EncoderOutputs:
        get = (lambda k: getattr(batch, k)) if hasattr(batch, "visual_feats") else (lambda k: batch[k])
        vis_feats, vis_mask = get("visual_feats"), get("visual_mask").bool()
        aud_feats, aud_mask = get("audio_feats"), get("audio_mask").bool()
        txt_feats, txt_mask = get("text_feats"), get("text_mask").bool()

        # AudioCNN reads the standard valid-channel mask. Set it from the
        # dataset mask so missing/padded audio stays correct in all callers.
        audio_for_backbone = aud_feats
        if self.audio_backbone.valid_idx < aud_feats.shape[-1]:
            audio_for_backbone = aud_feats.clone()
            audio_for_backbone[..., self.audio_backbone.valid_idx] = aud_mask.to(aud_feats.dtype)
        _, audio_sequence = self.audio_backbone(audio_for_backbone)
        visual_sequence = self.visual_backbone.encode(
            vis_feats, vis_mask, return_sequence=True,
        )["sequence"]

        H_a = self.audio_post(audio_sequence, aud_mask)
        H_v = self.visual_post(visual_sequence, vis_mask)
        H_t = self.text_post(txt_feats, txt_mask)

        return EncoderOutputs(
            H_v=H_v,
            H_a=H_a,
            H_t=H_t,
            P_v_raw=self.vis_pool(H_v, vis_mask),
            P_a_raw=self.aud_pool(H_a, aud_mask),
            P_t_raw=self.txt_pool(H_t, txt_mask),
            vis_mask=vis_mask,
            aud_mask=aud_mask,
            txt_mask=txt_mask,
        )
