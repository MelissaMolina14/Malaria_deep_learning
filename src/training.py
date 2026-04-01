from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.data_utils import require_torch
from src.modeling import BaselineCNN, ResidualCNN, TransferLearningConfig, build_transfer_model

torch = require_torch()
nn = torch.nn
DataLoader = torch.utils.data.DataLoader
Dataset = torch.utils.data.Dataset
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_CSV = PROJECT_ROOT / "data" / "processed" / "splits.csv"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports" / "experiments"


class MalariaDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform=None) -> None:
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image_path = Path(row["filepath"])
        if not image_path.is_absolute():
            image_path = PROJECT_ROOT / image_path
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = int(row["label"])
        return image, label


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_name: str
    model_name: str
    backbone: str = "resnet18"
    pretrained: bool = True
    freeze_backbone: bool = True
    batch_size: int = 64
    image_size: int = 128
    epochs: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    random_state: int = 42
    num_workers: int = 0


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_transforms(image_size: int, train: bool):
    try:
        from torchvision import transforms
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("torchvision is required for image transforms.") from exc

    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def build_model(config: ExperimentConfig):
    model_name = config.model_name
    if model_name == "baseline_cnn":
        return BaselineCNN()
    if model_name == "residual_cnn":
        return ResidualCNN()
    if model_name == "transfer_resnet18":
        return build_transfer_model(
            TransferLearningConfig(
                backbone=config.backbone,
                pretrained=config.pretrained,
                freeze_backbone=config.freeze_backbone,
            )
        )
    if model_name == "transfer_mobilenet_v3":
        return build_transfer_model(
            TransferLearningConfig(
                backbone="mobilenet_v3_small",
                pretrained=config.pretrained,
                freeze_backbone=config.freeze_backbone,
            )
        )
    raise ValueError(f"Unsupported model_name: {model_name}")


def create_dataloaders(
    manifest_csv: Path | str,
    batch_size: int,
    image_size: int,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    manifest_csv = Path(manifest_csv)
    if not manifest_csv.is_absolute():
        manifest_csv = PROJECT_ROOT / manifest_csv
    frame = pd.read_csv(manifest_csv)
    loaders = {}
    for split in ["train", "val", "test"]:
        split_frame = frame.loc[frame["split"] == split].reset_index(drop=True)
        dataset = MalariaDataset(split_frame, transform=get_transforms(image_size, train=(split == "train")))
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
        )
    return loaders


def run_epoch(model, loader, criterion, optimizer=None, device="cpu"):
    is_train = optimizer is not None
    model.train(is_train)
    running_loss = 0.0
    all_labels = []
    all_preds = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if is_train:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                outputs = model(images)
                loss = criterion(outputs, labels)

        preds = outputs.argmax(dim=1)
        running_loss += loss.item() * images.size(0)
        all_labels.extend(labels.detach().cpu().numpy().tolist())
        all_preds.extend(preds.detach().cpu().numpy().tolist())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    epoch_f1 = f1_score(all_labels, all_preds)
    return {"loss": epoch_loss, "accuracy": epoch_acc, "f1": epoch_f1}


def evaluate_model(model, loader, device="cpu"):
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    report = classification_report(all_labels, all_preds, target_names=["Uninfected", "Parasitized"])
    matrix = confusion_matrix(all_labels, all_preds).tolist()
    metrics = {
        "accuracy": accuracy_score(all_labels, all_preds),
        "f1": f1_score(all_labels, all_preds),
        "classification_report": report,
        "confusion_matrix": matrix,
    }
    return metrics


def train_experiment(
    config: ExperimentConfig,
    manifest_csv: Path | str = DEFAULT_MANIFEST_CSV,
    output_dir: Path | str = DEFAULT_REPORTS_DIR,
):
    set_seed(config.random_state)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaders = create_dataloaders(
        manifest_csv=manifest_csv,
        batch_size=config.batch_size,
        image_size=config.image_size,
        num_workers=config.num_workers,
    )
    model = build_model(config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history = []
    best_state = None
    best_val_f1 = -1.0

    for epoch in range(1, config.epochs + 1):
        train_metrics = run_epoch(model, loaders["train"], criterion, optimizer=optimizer, device=device)
        val_metrics = run_epoch(model, loaders["val"], criterion, optimizer=None, device=device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "train_f1": train_metrics["f1"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_f1": val_metrics["f1"],
            }
        )
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate_model(model, loaders["test"], device=device)

    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir = output_dir / config.experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)

    history_df = pd.DataFrame(history)
    history_df.to_csv(output_dir / "history.csv", index=False)
    torch.save(model.state_dict(), output_dir / "model.pt")

    summary = {
        "config": asdict(config),
        "device": device,
        "best_val_f1": best_val_f1,
        "test_metrics": test_metrics,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    return history_df, summary


def run_benchmark(configs: Iterable[ExperimentConfig], manifest_csv: Path | str = DEFAULT_MANIFEST_CSV):
    results = []
    for config in configs:
        _, summary = train_experiment(config, manifest_csv=manifest_csv)
        results.append(
            {
                "experiment_name": config.experiment_name,
                "model_name": config.model_name,
                "best_val_f1": summary["best_val_f1"],
                "test_accuracy": summary["test_metrics"]["accuracy"],
                "test_f1": summary["test_metrics"]["f1"],
            }
        )
    return pd.DataFrame(results).sort_values("test_f1", ascending=False).reset_index(drop=True)
