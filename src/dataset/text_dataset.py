"""Dataset and DataLoader utilities for pre-extracted text (.pt) features."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.common.constants import D_TXT, L_TXT
from src.dataset.multimodal_dataset import _find_clip_file, parse_multimodal_label, resolve_subject_id

logger = logging.getLogger(__name__)


@dataclass
class TextBatch:
    text_feats: torch.FloatTensor  # (B, L, D_txt)
    text_mask: torch.BoolTensor    # (B, L)
    label: torch.LongTensor        # (B,)
    subject_id: List[str]
    clip_id: List[str]

    def to(self, device: torch.device) -> "TextBatch":
        return TextBatch(
            text_feats=self.text_feats.to(device),
            text_mask=self.text_mask.to(device),
            label=self.label.to(device),
            subject_id=self.subject_id,
            clip_id=self.clip_id,
        )


def collate_text_batch(batch_list: List[Dict[str, Any]]) -> TextBatch:
    return TextBatch(
        text_feats=torch.stack([b["text_feats"] for b in batch_list]),
        text_mask=torch.stack([b["text_mask"] for b in batch_list]),
        label=torch.stack([b["label"] for b in batch_list]),
        subject_id=[b["subject_id"] for b in batch_list],
        clip_id=[b["clip_id"] for b in batch_list],
    )


class TextDataset(Dataset):
    """Loads pre-extracted text `.pt` files written by `src/extractors/text/export_text.py`."""

    def __init__(
        self,
        splits_csv: Union[str, Path],
        data_dir: Union[str, Path],
        split: str,
        l_txt: int = L_TXT,
        d_txt: int = D_TXT,
        root: Optional[Union[str, Path]] = None,
    ):
        self.root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
        self.split = str(split).strip().lower()
        self.l_txt = int(l_txt)
        self.d_txt = int(d_txt)

        csv_p = Path(splits_csv)
        csv_path = csv_p if csv_p.is_absolute() else (self.root / csv_p)
        if not csv_path.is_file():
            raise FileNotFoundError(f"Splits CSV not found: {csv_path}")

        dir_p = Path(data_dir)
        self.data_dir = dir_p if dir_p.is_absolute() else (self.root / dir_p)

        df = pd.read_csv(csv_path)
        missing = {"clip_id", "split"} - set(df.columns)
        if missing:
            raise ValueError(f"Manifest {csv_path} missing required columns: {sorted(missing)}")

        df["split"] = df["split"].astype(str).str.lower().str.strip()
        df = df[df["split"] == self.split].reset_index(drop=True)

        self.records: List[Dict[str, Any]] = []
        skipped = 0
        for row in df.itertuples(index=False):
            clip_id = str(row.clip_id)
            pt_path = _find_clip_file(self.data_dir, clip_id, self.split)
            if pt_path is None:
                skipped += 1
                continue
            label = parse_multimodal_label(clip_id, getattr(row, "label", None))
            subject_id = resolve_subject_id(row)
            self.records.append(
                {
                    "clip_id": clip_id,
                    "subject_id": subject_id,
                    "label": label,
                    "path": pt_path,
                }
            )

        if skipped > 0:
            logger.warning("Text split '%s': skipped %d clips missing in %s.", self.split, skipped, self.data_dir)
        if not self.records:
            raise RuntimeError(f"No extracted text .pt files found for split='{self.split}' in {self.data_dir}.")

    @classmethod
    def from_config(
        cls,
        cfg: Dict[str, Any],
        split: str,
        root: Optional[Union[str, Path]] = None,
    ) -> "TextDataset":
        text_cfg = cfg.get("text", {})
        enc_cfg = cfg.get("text_encoder", {})
        export_cfg = cfg.get("export", {})
        model_cfg = text_cfg.get("model", {})
        return cls(
            splits_csv=text_cfg.get("splits_csv", "data/splits/subject_isolated_splits.csv"),
            data_dir=text_cfg.get("data_dir", export_cfg.get("text_dir", "data/processed/text")),
            split=split,
            l_txt=int(enc_cfg.get("max_len", L_TXT)),
            d_txt=int(model_cfg.get("d_in", D_TXT)),
            root=root,
        )

    @property
    def labels(self) -> List[int]:
        return [r["label"] for r in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        payload = torch.load(rec["path"], map_location="cpu", weights_only=False)
        feats = payload["text_feats"].float()
        mask = payload["text_mask"].bool()

        if feats.shape != (self.l_txt, self.d_txt):
            raise ValueError(f"Text feats shape mismatch in {rec['path']}: {tuple(feats.shape)}")
        if mask.shape != (self.l_txt,):
            raise ValueError(f"Text mask shape mismatch in {rec['path']}: {tuple(mask.shape)}")

        mask = mask & torch.isfinite(feats).all(dim=-1)
        feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0) * mask.unsqueeze(-1).float()

        return {
            "text_feats": feats,
            "text_mask": mask,
            "label": torch.tensor(rec["label"], dtype=torch.long),
            "subject_id": rec["subject_id"],
            "clip_id": rec["clip_id"],
        }


def compute_text_pos_weight(dataset: TextDataset) -> Optional[torch.Tensor]:
    labels = dataset.labels
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return None
    return torch.tensor(float(n_neg) / float(n_pos), dtype=torch.float32)


def build_text_dataloaders(
    cfg: Dict[str, Any],
    splits: Sequence[str] = ("train", "val"),
    root: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[str, TextDataset], Dict[str, DataLoader]]:
    train_cfg = cfg.get("text", {}).get("train", {})
    batch_size = int(train_cfg.get("batch_size", 32))
    num_workers = int(train_cfg.get("num_workers", 0))
    seed = int(train_cfg.get("seed", 42))

    datasets: Dict[str, TextDataset] = {}
    loaders: Dict[str, DataLoader] = {}
    generator = torch.Generator().manual_seed(seed)

    for split in splits:
        ds = TextDataset.from_config(cfg, split=split, root=root)
        datasets[split] = ds
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            collate_fn=collate_text_batch,
            generator=generator if split == "train" else None,
        )

    return datasets, loaders
