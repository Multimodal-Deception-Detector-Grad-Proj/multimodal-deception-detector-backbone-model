"""Real multimodal dataset loading pre-extracted visual, audio, and text tensors."""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.common.constants import AUDIO_CHANNEL_INDEX, D_AUD, D_TXT, D_VIS, L_TXT, TARGET_T
from src.dataset.dummy_loader import MultimodalBatch, collate_multimodal_batch

logger = logging.getLogger(__name__)

_LIE_WORDS = {"lie", "deception", "deceptive", "lies", "false"}
_TRUTH_WORDS = {"truth", "truthful", "true"}
_LABEL_RE = re.compile(r"(?i)(?:^|_)(lie|deception|deceptive|truth|truthful|true)_?\d*$")


def _resolve_path(path_val: Union[str, Path], root: Path) -> Path:
    p = Path(path_val)
    return p if p.is_absolute() else (root / p)


def parse_multimodal_label(clip_id: str, value: Any = None) -> int:
    """Resolve binary deception label (0 = truth, 1 = lie) from column value or clip_id."""
    if value is not None and not (isinstance(value, float) and math.isnan(value)):
        v = str(value).strip().lower()
        if v in ("1", "1.0") or v in _LIE_WORDS:
            return 1
        if v in ("0", "0.0") or v in _TRUTH_WORDS:
            return 0
        raise ValueError(f"{clip_id}: unrecognized label {value!r}")

    clean_id = re.sub(r"\s+", "", str(clip_id)).lower()
    match = _LABEL_RE.search(clean_id)
    if match:
        return 1 if match.group(1) in _LIE_WORDS else 0
    if "lie" in clean_id or "deception" in clean_id or "deceptive" in clean_id:
        return 1
    if "truth" in clean_id or "true" in clean_id:
        return 0
    raise ValueError(f"Cannot infer label from clip_id={clip_id!r}")


def resolve_subject_id(row: Any) -> str:
    """Resolve subject/speaker identifier from manifest row without leaking clip identity when possible."""
    for col in ("subject_id", "speaker", "speaker_id"):
        val = getattr(row, col, None)
        if val is not None and not (isinstance(val, float) and math.isnan(val)):
            s = str(val).strip()
            if s and s.lower() != "nan":
                return s

    rel = getattr(row, "relative_path", None)
    if rel is not None and not (isinstance(rel, float) and math.isnan(rel)):
        parts = PurePosixPath(str(rel).replace("\\", "/")).parts
        if len(parts) >= 2:
            return parts[-2]

    return str(getattr(row, "clip_id"))


def _find_clip_file(base_dir: Optional[Path], clip_id: str, split: str) -> Optional[Path]:
    if base_dir is None or not base_dir.exists():
        return None
    safe_id = clip_id.replace(" ", "")
    candidates = [
        base_dir / split / f"{clip_id}.pt",
        base_dir / split / f"{safe_id}.pt",
        base_dir / f"{clip_id}.pt",
        base_dir / f"{safe_id}.pt",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


class MultimodalDataset(Dataset):
    """
    Loads aligned pre-extracted Visual, Audio, and Text `.pt` samples for a manifest split.

    Missing or unusable modalities are represented cleanly as zero tensors + all-False masks
    so `MultimodalFusionNet` handles them via `natural_mask`.
    """

    def __init__(
        self,
        splits_csv: Union[str, Path],
        split: str,
        visual_dir: Optional[Union[str, Path]] = None,
        visual_mask_dir: Optional[Union[str, Path]] = None,
        audio_dir: Optional[Union[str, Path]] = None,
        text_dir: Optional[Union[str, Path]] = None,
        target_t: int = TARGET_T,
        l_txt: int = L_TXT,
        d_vis: int = D_VIS,
        d_aud: int = D_AUD,
        d_txt: int = D_TXT,
        require_any_modality: bool = True,
        root: Optional[Union[str, Path]] = None,
    ):
        self.root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
        self.split = str(split).strip().lower()
        self.target_t = int(target_t)
        self.l_txt = int(l_txt)
        self.d_vis = int(d_vis)
        self.d_aud = int(d_aud)
        self.d_txt = int(d_txt)
        self.require_any_modality = bool(require_any_modality)

        self.visual_dir = _resolve_path(visual_dir, self.root) if visual_dir else None
        if visual_mask_dir:
            self.visual_mask_dir = _resolve_path(visual_mask_dir, self.root)
        elif self.visual_dir is not None:
            self.visual_mask_dir = Path(str(self.visual_dir).rstrip("/\\") + "_masks")
        else:
            self.visual_mask_dir = None
        self.audio_dir = _resolve_path(audio_dir, self.root) if audio_dir else None
        self.text_dir = _resolve_path(text_dir, self.root) if text_dir else None

        csv_path = _resolve_path(splits_csv, self.root)
        if not csv_path.is_file():
            raise FileNotFoundError(f"Splits CSV not found: {csv_path}")

        df = pd.read_csv(csv_path)
        missing_cols = {"clip_id", "split"} - set(df.columns)
        if missing_cols:
            raise ValueError(f"Manifest {csv_path} missing required columns: {sorted(missing_cols)}")

        df["split"] = df["split"].astype(str).str.lower().str.strip()
        df = df[df["split"] == self.split].reset_index(drop=True)

        self.records: List[Dict[str, Any]] = []
        skipped_empty = 0

        for row in df.itertuples(index=False):
            clip_id = str(row.clip_id)
            raw_label = getattr(row, "label", None)
            label = parse_multimodal_label(clip_id, raw_label)
            subject_id = resolve_subject_id(row)

            vis_path = _find_clip_file(self.visual_dir, clip_id, self.split)
            aud_path = _find_clip_file(self.audio_dir, clip_id, self.split)
            txt_path = _find_clip_file(self.text_dir, clip_id, self.split)

            if self.require_any_modality and vis_path is None and aud_path is None and txt_path is None:
                skipped_empty += 1
                continue

            self.records.append(
                {
                    "clip_id": clip_id,
                    "subject_id": subject_id,
                    "label": label,
                    "vis_path": vis_path,
                    "aud_path": aud_path,
                    "txt_path": txt_path,
                }
            )

        if skipped_empty > 0:
            logger.warning(
                "Split '%s': skipped %d clips with no extracted files across visual/audio/text.",
                self.split,
                skipped_empty,
            )

        if not self.records:
            raise RuntimeError(
                f"No samples found for split='{self.split}' in {csv_path} "
                f"(visual={self.visual_dir}, audio={self.audio_dir}, text={self.text_dir})."
            )

    @classmethod
    def from_config(
        cls,
        cfg: Dict[str, Any],
        split: str,
        root: Optional[Union[str, Path]] = None,
    ) -> "MultimodalDataset":
        data_cfg = cfg.get("data", {})
        if not isinstance(data_cfg, dict) or "splits_csv" not in data_cfg:
            raise KeyError("Fusion config must define 'data.splits_csv'")
        return cls(
            splits_csv=data_cfg["splits_csv"],
            split=split,
            visual_dir=data_cfg.get("visual_dir"),
            visual_mask_dir=data_cfg.get("visual_mask_dir"),
            audio_dir=data_cfg.get("audio_dir"),
            text_dir=data_cfg.get("text_dir"),
            target_t=data_cfg.get("target_t", TARGET_T),
            l_txt=data_cfg.get("l_txt", L_TXT),
            d_vis=data_cfg.get("d_vis", D_VIS),
            d_aud=data_cfg.get("d_aud", D_AUD),
            d_txt=data_cfg.get("d_txt", D_TXT),
            require_any_modality=data_cfg.get("require_any_modality", True),
            root=root,
        )

    @property
    def labels(self) -> List[int]:
        return [r["label"] for r in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def _load_visual(self, path: Optional[Path]) -> Tuple[torch.Tensor, torch.Tensor]:
        if path is None:
            return (
                torch.zeros(self.target_t, self.d_vis, dtype=torch.float32),
                torch.zeros(self.target_t, dtype=torch.bool),
            )

        payload = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict):
            feats = payload.get("visual_feats", payload.get("features"))
            mask = payload.get("visual_mask", payload.get("mask", payload.get("masks")))
            if feats is None:
                raise KeyError(f"Visual file {path} dict lacks 'visual_feats'/'features'")
        else:
            feats = payload
            mask = None
            if self.visual_mask_dir is not None:
                try:
                    rel = path.relative_to(self.visual_dir)
                    mask_path = self.visual_mask_dir / rel
                except ValueError:
                    mask_path = self.visual_mask_dir / path.name
                if mask_path.is_file():
                    mask = torch.load(mask_path, map_location="cpu", weights_only=False)

        feats = feats.float()
        if feats.ndim == 3 and feats.shape[0] == 1:
            feats = feats.squeeze(0)
        if feats.shape != (self.target_t, self.d_vis):
            raise ValueError(
                f"Visual tensor shape mismatch in {path}: {tuple(feats.shape)} != {(self.target_t, self.d_vis)}"
            )

        if mask is None:
            mask = torch.isfinite(feats).all(dim=-1)
        else:
            mask = mask.bool()
            if mask.ndim == 2 and mask.shape[0] == 1:
                mask = mask.squeeze(0)
            if mask.shape != (self.target_t,):
                raise ValueError(
                    f"Visual mask shape mismatch in {path}: {tuple(mask.shape)} != {(self.target_t,)}"
                )

        finite_frames = torch.isfinite(feats).all(dim=-1)
        mask = mask & finite_frames
        feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
        feats = feats * mask.unsqueeze(-1).float()
        return feats, mask

    def _load_audio(self, path: Optional[Path]) -> Tuple[torch.Tensor, torch.Tensor]:
        if path is None:
            return (
                torch.zeros(self.target_t, self.d_aud, dtype=torch.float32),
                torch.zeros(self.target_t, dtype=torch.bool),
            )

        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or "audio_feats" not in payload:
            raise KeyError(f"Audio file {path} must be a dict containing 'audio_feats'")

        feats = payload["audio_feats"].float()
        if feats.ndim == 3 and feats.shape[0] == 1:
            feats = feats.squeeze(0)
        if feats.shape != (self.target_t, self.d_aud):
            raise ValueError(
                f"Audio tensor shape mismatch in {path}: {tuple(feats.shape)} != {(self.target_t, self.d_aud)}"
            )

        audio_present = bool(payload.get("audio_present", True))
        if not audio_present:
            return (
                torch.zeros(self.target_t, self.d_aud, dtype=torch.float32),
                torch.zeros(self.target_t, dtype=torch.bool),
            )

        valid_idx = AUDIO_CHANNEL_INDEX["valid"]
        if valid_idx < self.d_aud:
            mask = feats[:, valid_idx] > 0.5
        else:
            mask = feats.abs().sum(dim=-1) > 0

        finite_frames = torch.isfinite(feats).all(dim=-1)
        mask = mask & finite_frames
        feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
        feats = feats * mask.unsqueeze(-1).float()
        return feats, mask

    def _load_text(self, path: Optional[Path]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if path is None:
            return (
                torch.zeros(self.l_txt, self.d_txt, dtype=torch.float32),
                torch.zeros(self.l_txt, dtype=torch.bool),
                torch.zeros(self.l_txt, 2, dtype=torch.long),
            )

        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise KeyError(f"Text file {path} must be a dict")

        feats = payload["text_feats"].float()
        mask = payload["text_mask"].bool()
        align = payload["alignment_indices"].long()

        if feats.shape != (self.l_txt, self.d_txt):
            raise ValueError(
                f"Text feats shape mismatch in {path}: {tuple(feats.shape)} != {(self.l_txt, self.d_txt)}"
            )
        if mask.shape != (self.l_txt,):
            raise ValueError(
                f"Text mask shape mismatch in {path}: {tuple(mask.shape)} != {(self.l_txt,)}"
            )
        if align.shape != (self.l_txt, 2):
            raise ValueError(
                f"Alignment indices shape mismatch in {path}: {tuple(align.shape)} != {(self.l_txt, 2)}"
            )

        finite_tokens = torch.isfinite(feats).all(dim=-1)
        mask = mask & finite_tokens
        feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
        feats = feats * mask.unsqueeze(-1).float()

        align = align.clamp(min=0, max=self.target_t - 1)
        align[:, 1] = torch.maximum(align[:, 0], align[:, 1])
        return feats, mask, align

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        vis_feats, vis_mask = self._load_visual(rec["vis_path"])
        aud_feats, aud_mask = self._load_audio(rec["aud_path"])
        txt_feats, txt_mask, align = self._load_text(rec["txt_path"])

        return {
            "visual_feats": vis_feats,
            "visual_mask": vis_mask,
            "audio_feats": aud_feats,
            "audio_mask": aud_mask,
            "text_feats": txt_feats,
            "text_mask": txt_mask,
            "alignment_indices": align,
            "label": torch.tensor(rec["label"], dtype=torch.long),
            "subject_id": rec["subject_id"],
            "clip_id": rec["clip_id"],
        }


def compute_pos_weight(dataset: MultimodalDataset) -> Optional[torch.Tensor]:
    """Compute scalar BCE pos_weight = n_neg / n_pos from training labels only."""
    labels = dataset.labels
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return None
    return torch.tensor(float(n_neg) / float(n_pos), dtype=torch.float32)


def build_dataloaders(
    cfg: Dict[str, Any],
    splits: Sequence[str] = ("train", "val"),
    root: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, MultimodalDataset], Dict[str, DataLoader]]:
    """Construct split datasets and PyTorch DataLoaders from fusion config."""
    train_cfg = cfg.get("train", {})
    batch_size = int(train_cfg.get("batch_size", 32))
    num_workers = int(train_cfg.get("num_workers", 0))
    seed = int(train_cfg.get("seed", 42))

    datasets: Dict[str, MultimodalDataset] = {}
    loaders: Dict[str, DataLoader] = {}
    generator = torch.Generator().manual_seed(seed)

    for split in splits:
        ds = MultimodalDataset.from_config(cfg, split=split, root=root)
        datasets[split] = ds
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            collate_fn=collate_multimodal_batch,
            generator=generator if split == "train" else None,
        )

    return datasets, loaders
