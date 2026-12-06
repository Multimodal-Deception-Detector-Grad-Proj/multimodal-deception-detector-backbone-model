"""Build a deterministic speaker-isolated train/validation/test manifest.

Expected raw-data layout (as provided by the Hugging Face dataset)::

    data/raw/{deception,truth}/{dataset}/{gender}/{speaker}/{clip}.mp4

The resulting CSV is the one shared manifest consumed by audio extraction,
text export, visual/fusion export, and multimodal training.
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "splits" / "subject_isolated_splits.csv"
LABELS = {"truth": 0, "deception": 1}


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _records(raw_dir: Path) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    seen_ids: set[str] = set()
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".mp4":
            continue
        relative = path.relative_to(raw_dir)
        if len(relative.parts) < 5 or relative.parts[0].lower() not in LABELS:
            continue

        label_name, dataset, gender, speaker = relative.parts[:4]
        # Include source and gender in the group key: two datasets may use the
        # same display name for different people, while truth/lie clips from the
        # same source speaker stay in exactly one split.
        subject_id = "__".join(_slug(part) for part in (dataset, gender, speaker))
        clip_id = _slug("__".join(relative.with_suffix("").parts))
        if clip_id in seen_ids:
            clip_id = f"{clip_id}__{hashlib.sha1(relative.as_posix().encode()).hexdigest()[:10]}"
        seen_ids.add(clip_id)
        records.append(
            {
                "clip_id": clip_id,
                "relative_path": (Path("data") / "raw" / relative).as_posix(),
                "split": "",
                "label": LABELS[label_name.lower()],
                "subject_id": subject_id,
                "dataset": dataset,
                "gender": gender,
                "speaker": speaker,
            }
        )
    if not records:
        raise RuntimeError(f"No .mp4 files under expected label folders in {raw_dir}")
    return records


def build_splits(raw_dir: Path, output_path: Path, n_splits: int = 7, seed: int = 42) -> pd.DataFrame:
    """Create approximately 71/14/14 subject-isolated stratified splits."""
    if n_splits < 3:
        raise ValueError("n_splits must be >= 3 so train, validation, and test can be disjoint")
    records = _records(raw_dir)
    df = pd.DataFrame(records)
    group_count = df["subject_id"].nunique()
    if group_count < n_splits:
        raise ValueError(f"Need at least {n_splits} subjects, found {group_count}")

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [held for _, held in splitter.split(df, df["label"], df["subject_id"])]
    # Two disjoint held-out folds give validation and final test. The remaining
    # five folds are training when n_splits=7.
    df.loc[folds[0], "split"] = "test"
    df.loc[folds[1], "split"] = "val"
    df.loc[df["split"] == "", "split"] = "train"

    group_splits = df.groupby("subject_id")["split"].nunique()
    if (group_splits != 1).any():
        raise AssertionError("Subject leakage while assigning splits")
    if set(df["split"]) != {"train", "val", "test"}:
        raise AssertionError("One or more required splits are empty")
    for split, part in df.groupby("split"):
        if part["label"].nunique() != 2:
            raise ValueError(f"Split {split!r} does not contain both labels")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-splits", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = build_splits(args.raw_dir, args.output, args.n_splits, args.seed)
    summary = df.groupby("split").agg(clips=("clip_id", "size"), subjects=("subject_id", "nunique"), lies=("label", "sum"))
    print(summary.assign(truths=summary["clips"] - summary["lies"]).to_string())
    print(f"Wrote {len(df)} clips to {args.output}")


if __name__ == "__main__":
    main()
