from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CANONICAL_DATA_DIR = RAW_DATA_DIR / "cell_images"
CLASS_TO_LABEL = {"Parasitized": 1, "Uninfected": 0}


@dataclass(frozen=True)
class DatasetSummary:
    total_samples: int
    class_counts: dict[str, int]
    split_counts: dict[str, int]


def collect_image_records(data_dir: Path | str = CANONICAL_DATA_DIR) -> pd.DataFrame:
    data_dir = Path(data_dir)
    records: list[dict[str, str | int]] = []

    for class_name, label in CLASS_TO_LABEL.items():
        class_dir = data_dir / class_name
        for image_path in sorted(class_dir.glob("*.png")):
            absolute_image_path = (PROJECT_ROOT / image_path).resolve()
            records.append(
                {
                    "filepath": str(absolute_image_path.relative_to(PROJECT_ROOT)),
                    "filename": image_path.name,
                    "class_name": class_name,
                    "label": label,
                }
            )

    return pd.DataFrame.from_records(records)


def build_split_manifest(
    data_dir: Path | str = CANONICAL_DATA_DIR,
    output_csv: Path | str = PROCESSED_DATA_DIR / "splits.csv",
    random_state: int = 42,
    train_size: float = 0.7,
    val_size: float = 0.15,
    test_size: float = 0.15,
) -> tuple[pd.DataFrame, DatasetSummary]:
    if round(train_size + val_size + test_size, 5) != 1.0:
        raise ValueError("train_size + val_size + test_size must sum to 1.0")

    df = collect_image_records(data_dir)
    if df.empty:
        raise FileNotFoundError(
            "No PNG images were found. Verify the dataset was extracted into data/raw/cell_images."
        )

    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_size),
        random_state=random_state,
        stratify=df["label"],
    )

    relative_val_size = val_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - relative_val_size),
        random_state=random_state,
        stratify=temp_df["label"],
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    manifest = (
        pd.concat([train_df, val_df, test_df], ignore_index=True)
        .sort_values(["split", "class_name", "filename"])
        .reset_index(drop=True)
    )

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_csv, index=False)

    summary = DatasetSummary(
        total_samples=len(manifest),
        class_counts=manifest["class_name"].value_counts().sort_index().to_dict(),
        split_counts=manifest["split"].value_counts().sort_index().to_dict(),
    )
    return manifest, summary


def summarize_manifest(manifest_csv: Path | str = PROCESSED_DATA_DIR / "splits.csv") -> DatasetSummary:
    manifest = pd.read_csv(manifest_csv)
    return DatasetSummary(
        total_samples=len(manifest),
        class_counts=manifest["class_name"].value_counts().sort_index().to_dict(),
        split_counts=manifest["split"].value_counts().sort_index().to_dict(),
    )


def require_torch() -> Callable:
    try:
        import torch

        return torch
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PyTorch is required for model training. Install dependencies from requirements.txt."
        ) from exc
