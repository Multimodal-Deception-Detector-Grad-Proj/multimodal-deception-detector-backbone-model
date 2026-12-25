"""Fast environment, dependency, binary, and contract smoke test."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_core_python_packages():
    """Verifies required Python libraries (including OpenCV) import cleanly."""
    import numpy as np
    import pandas as pd
    import scipy
    import sklearn
    import torch
    import torchaudio
    import cv2  # Catches missing opencv-python before visual_dataset import

    assert torch.__version__
    assert cv2.__version__
    assert np.__version__ and pd.__version__ and scipy.__version__ and sklearn.__version__
    assert torchaudio.__version__


def test_cuda_and_cublas_execution():
    """Verifies GPU visibility and runs a small forward/backward matmul on CUDA."""
    import torch

    require_cuda = os.environ.get("REQUIRE_CUDA", "0") == "1"
    has_cuda = torch.cuda.is_available()

    if require_cuda:
        assert has_cuda, "REQUIRE_CUDA=1 is set, but torch.cuda.is_available() is False."

    if not has_cuda:
        pytest.skip("CUDA not available; running in CPU-only mode.")

    device = torch.device("cuda:0")
    layer = torch.nn.Linear(64, 64).to(device)
    x = torch.randn(8, 64, device=device, requires_grad=True)
    loss = layer(x).sum()
    loss.backward()

    assert x.grad is not None and not torch.isnan(x.grad).any()


def test_system_binaries_ffmpeg_and_openface():
    """Verifies ffmpeg and OpenFace FeatureExtraction are installed and executable."""
    ffmpeg_path = shutil.which("ffmpeg")
    assert ffmpeg_path is not None, "ffmpeg not found on PATH. Run: sudo apt install -y ffmpeg"

    openface_bin = shutil.which("FeatureExtraction")
    base_cfg_path = REPO_ROOT / "configs/base_config.yaml"

    if openface_bin is None and base_cfg_path.is_file():
        cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8")) or {}
        configured_bin = cfg.get("visual", {}).get("openface_bin")
        if configured_bin:
            candidate = Path(configured_bin).expanduser()
            if candidate.is_file() and os.access(candidate, os.X_OK):
                openface_bin = str(candidate)

    assert openface_bin is not None, (
        "OpenFace FeatureExtraction binary not found on PATH or in "
        "configs/base_config.yaml (visual.openface_bin)."
    )


def test_repo_imports_and_no_circular_dependencies():
    """Verifies all core src modules import cleanly without circular import errors."""
    from src.common import constants, contracts
    from src.dataset import visual_dataset  # Guards against notebooks <-> src circular import
    from src.evaluation.losses import MultimodalDeceptionLoss
    from src.evaluation.metrics import DeceptionEvaluator
    from src.models.conflict_heads import ConflictHead
    from src.models.fusion_net import MultimodalFusionNet

    assert constants.TARGET_T > 0
    assert constants.L_TXT > 0
    assert all(
        obj is not None
        for obj in (
            contracts,
            visual_dataset,
            MultimodalDeceptionLoss,
            DeceptionEvaluator,
            ConflictHead,
            MultimodalFusionNet,
        )
    )


def test_config_alignment_and_smoke_step():
    """
    Verifies YAML configs match src/common/constants.py and executes a 1-step
    synthetic train + eval pass on the active device.
    """
    import torch
    from src.common.constants import D_AUD, D_TXT, D_VIS, L_TXT, TARGET_T
    from src.evaluation.losses import MultimodalDeceptionLoss
    from src.evaluation.metrics import DeceptionEvaluator
    from src.models.fusion_net import MultimodalFusionNet

    fusion_cfg_path = REPO_ROOT / "configs/train_fusion.yaml"
    if fusion_cfg_path.is_file():
        cfg = yaml.safe_load(fusion_cfg_path.read_text(encoding="utf-8")) or {}
        data_cfg = cfg.get("data", {})
        if "target_t" in data_cfg:
            assert data_cfg["target_t"] == TARGET_T
        if "l_txt" in data_cfg:
            assert data_cfg["l_txt"] == L_TXT
        if "d_vis" in data_cfg:
            assert data_cfg["d_vis"] == D_VIS
        if "d_aud" in data_cfg:
            assert data_cfg["d_aud"] == D_AUD
        if "d_txt" in data_cfg:
            assert data_cfg["d_txt"] == D_TXT

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B = 4

    align = torch.zeros(B, L_TXT, 2, dtype=torch.long, device=device)
    align[:, :8, 0] = torch.arange(8, device=device) * 10
    align[:, :8, 1] = torch.arange(8, device=device) * 10 + 5

    txt_mask = torch.zeros(B, L_TXT, dtype=torch.bool, device=device)
    txt_mask[:, :8] = True

    batch = {
        "visual_feats": torch.randn(B, TARGET_T, D_VIS, device=device),
        "visual_mask": torch.ones(B, TARGET_T, dtype=torch.bool, device=device),
        "audio_feats": torch.randn(B, TARGET_T, D_AUD, device=device),
        "audio_mask": torch.ones(B, TARGET_T, dtype=torch.bool, device=device),
        "text_feats": torch.randn(B, L_TXT, D_TXT, device=device),
        "text_mask": txt_mask,
        "alignment_indices": align,
        "label": torch.tensor([0, 1, 0, 1], dtype=torch.long, device=device),
    }

    if fusion_cfg_path.is_file() and hasattr(MultimodalFusionNet, "from_config"):
        model = MultimodalFusionNet.from_config(fusion_cfg_path).to(device)
    else:
        model = MultimodalFusionNet(
            d_vis=D_VIS,
            d_aud=D_AUD,
            d_txt=D_TXT,
            d_model=64,
        ).to(device)

    criterion = MultimodalDeceptionLoss(lambda_aux=0.3, lambda_conflict=0.1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # 1. Train step
    model.train()
    optimizer.zero_grad(set_to_none=True)
    out = model(batch)
    losses = criterion(out, batch["label"])
    assert not torch.isnan(losses.total_loss)
    losses.total_loss.backward()
    optimizer.step()

    # 2. Eval step
    model.eval()
    evaluator = DeceptionEvaluator(n_bootstraps=10)
    with torch.no_grad():
        eval_out = model(batch)
        evaluator.update(
            logits=eval_out.logits,
            labels=batch["label"],
            subject_ids=["spk_1", "spk_2", "spk_3", "spk_4"],
        )
    report = evaluator.compute(tune_threshold=True)
    assert 0.0 < report.threshold < 1.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))