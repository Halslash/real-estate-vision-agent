
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.multimodal_dataset import (
    load_multimodal_records,
    fit_labels,
    fit_metadata_preprocessing,
    apply_metadata_preprocessing,
)


CSV_PATH = Path(
    "/home/islem/datasets/real-estate/Real_estatewith_image/"
    "archive-2/socal2.csv"
)
IMAGES_DIR = Path(
    "/home/islem/datasets/real-estate/Real_estatewith_image/"
    "archive-2/socal2/socal_pics"
)
SPLIT_DIR = Path("/home/islem/DMPROJ-v2-runs/split")
OUTPUT_DIR = Path(
    "/home/islem/DMPROJ-v2-runs/experiments_v2/"
    "tabular_only_bed_bath_city"
)

NUM_CLASSES = 3
LABEL_CONFIG_VERSION = "v2_log_shrunk"
SHRINKAGE_K = 10.0


class TabularClassifier(nn.Module):
    def __init__(
        self,
        num_cities: int,
        num_numeric: int = 2,
        num_classes: int = NUM_CLASSES,
        city_embedding_dim: int = 16,
        dropout: float = 0.35,
    ):
        super().__init__()

        self.city_embedding = nn.Embedding(
            num_embeddings=num_cities,
            embedding_dim=city_embedding_dim,
            padding_idx=0,
        )

        self.classifier = nn.Sequential(
            nn.Linear(num_numeric + city_embedding_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(
        self,
        numeric_features: torch.Tensor,
        city_indices: torch.Tensor,
    ) -> torch.Tensor:
        city_features = self.city_embedding(city_indices)
        features = torch.cat(
            [numeric_features, city_features],
            dim=1,
        )
        return self.classifier(features)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_splits():
    split_path = SPLIT_DIR / "split_indices.json"
    manifest_path = SPLIT_DIR / "group_manifest.json"

    with split_path.open("r") as file:
        split_data = json.load(file)

    with manifest_path.open("r") as file:
        manifest = json.load(file)

    train_ids = [str(x) for x in split_data["train"]]
    val_ids = [str(x) for x in split_data["val"]]
    test_ids = [str(x) for x in split_data["test"]]

    group_map = manifest.get("group_of_image_id")
    if not isinstance(group_map, dict):
        raise ValueError(
            "group_manifest.json has no valid group_of_image_id mapping."
        )

    for name, ids in (
        ("train", train_ids),
        ("validation", val_ids),
        ("test", test_ids),
    ):
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate image IDs in " + name + " split.")
        missing = set(ids) - set(group_map)
        if missing:
            raise ValueError(
                "Missing group IDs for " + name + " split: "
                + str(list(missing)[:5])
            )

    train_groups = {group_map[x] for x in train_ids}
    val_groups = {group_map[x] for x in val_ids}
    test_groups = {group_map[x] for x in test_ids}

    if train_groups & val_groups:
        raise ValueError("Train and validation groups overlap.")
    if train_groups & test_groups:
        raise ValueError("Train and test groups overlap.")
    if val_groups & test_groups:
        raise ValueError("Validation and test groups overlap.")

    print("Canonical grouped split verified.")
    print("Train:", len(train_ids), "images")
    print("Validation:", len(val_ids), "images")
    print("Test:", len(test_ids), "images")
    print("Group overlap: none")

    return train_ids, val_ids, test_ids


def make_dataset(records: Sequence[Dict], device: torch.device):
    numeric = np.stack(
        [record["numeric_features"] for record in records]
    ).astype(np.float32)

    cities = np.asarray(
        [record["city_index"] for record in records],
        dtype=np.int64,
    )

    labels = np.asarray(
        [record["label"] for record in records],
        dtype=np.int64,
    )

    return TensorDataset(
        torch.as_tensor(numeric, dtype=torch.float32),
        torch.as_tensor(cities, dtype=torch.long),
        torch.as_tensor(labels, dtype=torch.long),
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer=None,
):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    targets = []
    predictions = []

    for numeric, cities, labels in loader:
        numeric = numeric.to(device)
        cities = cities.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(numeric, cities)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)
        targets.extend(labels.detach().cpu().numpy().tolist())
        predictions.extend(
            logits.argmax(dim=1).detach().cpu().numpy().tolist()
        )

    return {
        "loss": total_loss / max(1, len(loader.dataset)),
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(
            f1_score(
                targets,
                predictions,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            targets,
            predictions,
            labels=[0, 1, 2],
        ).tolist(),
    }


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        json.dump(data, file, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("=" * 65)
    print("TABULAR-ONLY BASELINE — BED, BATH, CITY")
    print("=" * 65)
    print("Device:", device)

    train_ids, val_ids, test_ids = load_splits()

    records = load_multimodal_records(
        csv_path=str(CSV_PATH),
        images_dir=str(IMAGES_DIR),
    )
    print("Loaded records:", len(records))

    records_by_id = {
        str(record["image_id"]): record
        for record in records
    }

    missing = (
        set(train_ids) | set(val_ids) | set(test_ids)
    ) - set(records_by_id)

    if missing:
        raise ValueError(
            "Split IDs missing from loaded records: "
            + str(list(missing)[:10])
        )

    train_records = [records_by_id[x] for x in train_ids]
    val_records = [records_by_id[x] for x in val_ids]

    # Target statistics are fitted using training records only.
    target_stats = fit_labels(
        records,
        train_ids,
        label_config_version=LABEL_CONFIG_VERSION,
        shrinkage_k=SHRINKAGE_K,
    )

    # Metadata statistics and city vocabulary use training records only.
    metadata_preprocessing = fit_metadata_preprocessing(
        train_records
    )
    apply_metadata_preprocessing(
        records,
        metadata_preprocessing,
    )

    train_dataset = make_dataset(train_records, device)
    val_dataset = make_dataset(val_records, device)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    train_eval_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    train_labels = np.asarray(
        [record["label"] for record in train_records],
        dtype=np.int64,
    )
    class_counts = np.bincount(
        train_labels,
        minlength=NUM_CLASSES,
    )

    if np.any(class_counts == 0):
        raise ValueError(
            "A class is absent from the training split: "
            + str(class_counts.tolist())
        )

    class_weights = len(train_labels) / (
        NUM_CLASSES * class_counts.astype(np.float64)
    )
    class_weights = class_weights / class_weights.mean()

    class_weights_tensor = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )

    num_cities = len(
        metadata_preprocessing["city_to_idx"]
    ) + 1

    model = TabularClassifier(
        num_cities=num_cities,
        num_numeric=2,
        num_classes=NUM_CLASSES,
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights_tensor
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    config = {
        "experiment": "tabular_only_bed_bath_city",
        "input_features": ["bed", "bath", "city_id_raw"],
        "excluded_features": [
            "price",
            "price_per_sqft",
            "sqft",
            "image",
            "street",
        ],
        "label_config_version": LABEL_CONFIG_VERSION,
        "shrinkage_k": SHRINKAGE_K,
        "num_classes": NUM_CLASSES,
        "num_cities": num_cities,
        "class_counts_train": class_counts.tolist(),
        "batch_size": args.batch_size,
        "epochs_max": args.epochs,
        "learning_rate": args.lr,
        "patience": args.patience,
        "seed": args.seed,
        "train_count": len(train_records),
        "validation_count": len(val_records),
        "test_count": len(test_ids),
        "test_evaluated": False,
        "preprocessing_fit_on": "train_only",
    }
    save_json(OUTPUT_DIR / "experiment_config.json", config)

    print("City vocabulary:", num_cities - 1)
    print("Train class counts:", class_counts.tolist())
    print("Trainable parameters:", sum(
        p.numel() for p in model.parameters() if p.requires_grad
    ))

    best_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        })
        save_json(OUTPUT_DIR / "history.json", history)

        print(
            "Epoch {:03d}: train F1={:.4f} | val F1={:.4f} | "
            "val accuracy={:.4f}".format(
                epoch,
                train_metrics["macro_f1"],
                val_metrics["macro_f1"],
                val_metrics["accuracy"],
            )
        )

        if val_metrics["macro_f1"] > best_f1 + 1e-6:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "best_val_macro_f1": best_f1,
                    "model_state_dict": model.state_dict(),
                    "metadata_preprocessing": metadata_preprocessing,
                    "target_stats": target_stats,
                    "model_config": {
                        "num_cities": num_cities,
                        "num_numeric": 2,
                        "num_classes": NUM_CLASSES,
                    },
                },
                OUTPUT_DIR / "best_model.pth",
            )
            print("Saved new best checkpoint.")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print("Early stopping.")
            break

    checkpoint = torch.load(
        OUTPUT_DIR / "best_model.pth",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    final_train = run_epoch(
        model,
        train_eval_loader,
        criterion,
        device,
    )
    final_val = run_epoch(
        model,
        val_loader,
        criterion,
        device,
    )

    results = {
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "train_macro_f1": final_train["macro_f1"],
        "train_accuracy": final_train["accuracy"],
        "validation_macro_f1": final_val["macro_f1"],
        "validation_accuracy": final_val["accuracy"],
        "validation_confusion_matrix": final_val["confusion_matrix"],
        "class_order": ["Low", "Average", "High"],
        "test_evaluated": False,
    }
    save_json(
        OUTPUT_DIR / "validation_results.json",
        results,
    )

    print("=" * 65)
    print("TABULAR-ONLY EXPERIMENT COMPLETE")
    print("=" * 65)
    print("Best epoch:", best_epoch)
    print("Best validation macro F1: {:.4f}".format(best_f1))
    print("Validation accuracy: {:.4f}".format(final_val["accuracy"]))
    print("Test set evaluated: NO")
    print("Checkpoint:", OUTPUT_DIR / "best_model.pth")
    print("Results:", OUTPUT_DIR / "validation_results.json")


if __name__ == "__main__":
    main()
