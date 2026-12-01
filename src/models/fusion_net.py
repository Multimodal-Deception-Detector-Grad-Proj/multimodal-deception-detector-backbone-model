from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union
import torch
import torch.nn as nn
import yaml

from src.common.constants import D_AUD, D_TXT, D_VIS
from .encoders import TemporalEncoderBank
from .modality_dropout import ModalityDropoutAndGate
from .span_interaction import SpanInteraction
from .conflict_heads import ConflictHead, ConflictOutput


DEFAULT_FUSION_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "train_fusion.yaml"

_FUSION_MODEL_KEYS = {
    "d_vis",
    "d_aud",
    "d_txt",
    "d_model",
    "conv_kernel_size",
    "p_drop",
    "use_softmax_gate",
    "use_interaction",
    "k_padding",
    "use_span_qkv",
    "use_attentive_pool",
    "classifier_dropout",
    "conflict_d_share",
    "conflict_temperature",
    "conflict_min_shift",
    "conflict_detach_inputs",
    "conflict_validated",
}


def load_fusion_config(config_or_path: Union[str, Path, Dict[str, Any], None] = None) -> Dict[str, Any]:
    """Load a YAML fusion config file or return an already-parsed config dict."""
    if isinstance(config_or_path, dict):
        return config_or_path
    path = Path(config_or_path) if config_or_path is not None else DEFAULT_FUSION_CONFIG
    if not path.exists():
        raise FileNotFoundError(f"Fusion config file not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(cfg).__name__}")
    return cfg


def fusion_model_kwargs(config_or_path: Union[str, Path, Dict[str, Any], None] = None) -> Dict[str, Any]:
    """Validate and extract MultimodalFusionNet constructor arguments from a YAML config."""
    cfg = load_fusion_config(config_or_path)
    model_cfg = cfg.get("model")
    if not isinstance(model_cfg, dict):
        raise KeyError("Fusion config has no 'model' section")

    unknown = set(model_cfg) - _FUSION_MODEL_KEYS
    if unknown:
        raise ValueError(f"Unknown model settings {sorted(unknown)}; allowed: {sorted(_FUSION_MODEL_KEYS)}")

    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data"), dict) else {}
    kwargs: Dict[str, Any] = {
        "d_vis": model_cfg.get("d_vis", data_cfg.get("d_vis", D_VIS)),
        "d_aud": model_cfg.get("d_aud", data_cfg.get("d_aud", D_AUD)),
        "d_txt": model_cfg.get("d_txt", data_cfg.get("d_txt", D_TXT)),
    }
    for key in _FUSION_MODEL_KEYS - {"d_vis", "d_aud", "d_txt"}:
        if key in model_cfg:
            kwargs[key] = model_cfg[key]

    for dim_key in ("d_vis", "d_aud", "d_txt"):
        val = kwargs[dim_key]
        if isinstance(val, bool) or not (isinstance(val, int) and val > 0):
            raise ValueError(f"model.{dim_key} must be a positive integer, got {val!r}")

    d_model = kwargs.get("d_model", 128)
    if isinstance(d_model, bool) or not (isinstance(d_model, int) and d_model >= 2):
        raise ValueError(f"model.d_model must be an integer >= 2, got {d_model!r}")

    conv_k = kwargs.get("conv_kernel_size", 3)
    if isinstance(conv_k, bool) or not (isinstance(conv_k, int) and conv_k > 0 and conv_k % 2 == 1):
        raise ValueError(f"model.conv_kernel_size must be a positive odd integer, got {conv_k!r}")

    for prob_key in ("p_drop", "classifier_dropout"):
        if prob_key in kwargs:
            val = kwargs[prob_key]
            if isinstance(val, bool) or not (isinstance(val, (int, float)) and 0.0 <= val < 1.0):
                raise ValueError(f"model.{prob_key} must be in [0, 1), got {val!r}")

    return kwargs


@dataclass
class FusionNetOutput:
    """Complete forward pass output container for loss computation and inference."""
    logits: torch.Tensor                        # (B,) Main deception logit (Block 7)
    aux_logits: Dict[str, torch.Tensor]         # {"visual": (B,), "audio": (B,), "text": (B,)} (Block 8)
    Z: torch.Tensor                             # (B, D) Fused latent representation (Block 6)
    P: torch.Tensor                             # (B, D) Global modality-gated representation (Block 4)
    S: torch.Tensor                             # (B, D) Span interaction representation (Block 5)
    gate_g: Optional[torch.Tensor]              # (B, D) Residual gate values (None if interaction off)
    modality_weights: torch.Tensor            # (B, 3) Weights [V, A, T] from Block 4
    natural_mask: torch.Tensor                # (B, 3) Naturally available modalities [V, A, T]
    active_mask: torch.Tensor                 # (B, 3) Shared post-dropout availability mask [V, A, T]
    conflict: ConflictOutput                    # Block 10 schema stub (validated=False)


class MultimodalFusionNet(nn.Module):
    """
    End-to-end downstream multimodal deception architecture (Blocks 2–7 & 10):
      - Blocks 2 & 3: TemporalEncoderBank -> H_m, P_m_raw
      - Block 4: ModalityDropoutAndGate -> P, active_mask
      - Block 5: SpanInteraction -> S (optional via `use_interaction`)
      - Block 6: Residual fusion g = sigmoid(W_g[P; S] + b_g), Z = P + g * S (or Z = P)
      - Block 7: Classifier LN -> Linear(D -> D/2) -> GELU -> Dropout -> Linear(D/2 -> 1)
      - Block 8 support: Unimodal aux heads reading undropped P_m_raw
      - Block 10: Conflict hook stub
    """
    def __init__(
        self,
        d_vis: int,
        d_aud: int,
        d_txt: int,
        d_model: int = 128,
        conv_kernel_size: int = 3,
        p_drop: float = 0.2,
        use_softmax_gate: bool = True,
        use_interaction: bool = True,
        k_padding: int = 2,
        use_span_qkv: bool = False,
        use_attentive_pool: bool = True,
        classifier_dropout: float = 0.2,
        conflict_d_share: int = 64,
        conflict_temperature: float = 0.07,
        conflict_min_shift: int = 30,
        conflict_detach_inputs: bool = True,
        conflict_validated: bool = False,
    ):
        super().__init__()
        assert d_model >= 2, "d_model must be at least 2 for D -> D/2 classifier bottleneck."

        self.d_model = d_model
        self.use_interaction = use_interaction

        # Blocks 2 & 3: Modality encoders and NaN-safe masked pooling
        self.encoder_bank = TemporalEncoderBank(
            d_vis=d_vis,
            d_aud=d_aud,
            d_txt=d_txt,
            d_model=d_model,
            conv_kernel_size=conv_kernel_size,
        )

        # Block 4: Shared modality dropout and global gating
        self.modality_gate = ModalityDropoutAndGate(
            d_model=d_model,
            p_drop=p_drop,
            use_softmax_gate=use_softmax_gate,
        )

        # Block 5 & Block 6: Word-span interaction path and residual fusion gate
        if self.use_interaction:
            self.span_interaction = SpanInteraction(
                d_model=d_model,
                k_padding=k_padding,
                use_span_qkv=use_span_qkv,
                use_attentive_pool=use_attentive_pool,
            )
            # g = sigmoid(W_g[P; S] + b_g)
            self.residual_gate = nn.Linear(2 * d_model, d_model)

        # Block 7: Main classifier head
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(d_model // 2, 1),
        )

        # Block 8 support: Auxiliary unimodal heads reading undropped P_m_raw
        self.aux_head_v = nn.Linear(d_model, 1)
        self.aux_head_a = nn.Linear(d_model, 1)
        self.aux_head_t = nn.Linear(d_model, 1)

        # Block 10: Conflict hook stub
        self.conflict_hook = ConflictHead(
            d_model=d_model,
            d_share=conflict_d_share,
            temperature=conflict_temperature,
            min_shift=conflict_min_shift,
            detach_inputs=conflict_detach_inputs,
            validated=conflict_validated,
        )

    @classmethod
    def from_config(
        cls,
        config_or_path: Union[str, Path, Dict[str, Any], None] = None,
        **overrides: Any,
    ) -> "MultimodalFusionNet":
        """Build MultimodalFusionNet from a YAML config file or parsed config dict."""
        kwargs = {**fusion_model_kwargs(config_or_path), **overrides}
        return cls(**kwargs)

    def forward(self, batch) -> FusionNetOutput:
        """
        Accepts either a MultimodalBatch dataclass or a dict matching the contract.
        """
        get = (lambda k: getattr(batch, k)) if hasattr(batch, "visual_feats") else (lambda k: batch[k])

        visual_mask = get("visual_mask")
        audio_mask = get("audio_mask")
        text_mask = get("text_mask")
        alignment_indices = get("alignment_indices")

        # Blocks 2 & 3: Encode sequences & compute undropped P_m_raw
        enc = self.encoder_bank(batch)

        # Block 4: Sample shared active_mask and compute global path P
        gate_out = self.modality_gate(
            P_v_raw=enc.P_v_raw,
            P_a_raw=enc.P_a_raw,
            P_t_raw=enc.P_t_raw,
            visual_mask=visual_mask,
            audio_mask=audio_mask,
            text_mask=text_mask,
        )
        P = gate_out.P

        # Blocks 5 & 6: Interaction path S and Residual Fusion Z = P + g * S
        if self.use_interaction:
            S = self.span_interaction(
                H_v=enc.H_v,
                H_a=enc.H_a,
                H_t=enc.H_t,
                alignment_indices=alignment_indices,
                visual_mask=visual_mask,
                audio_mask=audio_mask,
                text_mask=text_mask,
                active_mask=gate_out.active_mask,
            )
            g = torch.sigmoid(self.residual_gate(torch.cat([P, S], dim=-1)))
            Z = P + g * S
        else:
            S = torch.zeros_like(P)
            g = None
            Z = P

        # Block 7: Main binary deception logit (squeeze(-1) preserves (B,) even when B=1)
        logits = self.classifier(Z).squeeze(-1)

        # Block 8: Unimodal auxiliary logits from undropped P_m_raw
        aux_logits = {
            "visual": self.aux_head_v(enc.P_v_raw).squeeze(-1),
            "audio": self.aux_head_a(enc.P_a_raw).squeeze(-1),
            "text": self.aux_head_t(enc.P_t_raw).squeeze(-1),
        }

        # Block 10: Unvalidated conflict schema hook
        conflict = self.conflict_hook(
            encoder_outputs=enc,
            natural_mask=gate_out.natural_mask,
            active_mask=gate_out.active_mask,
            alignment_indices=alignment_indices,
        )

        return FusionNetOutput(
            logits=logits,
            aux_logits=aux_logits,
            Z=Z,
            P=P,
            S=S,
            gate_g=g,
            modality_weights=gate_out.weights,
            natural_mask=gate_out.natural_mask,
            active_mask=gate_out.active_mask,
            conflict=conflict,
        )