
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    classification_report,
)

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
RUNS_DIR = Path("/home/islem/DMPROJ-v2-runs/experiments_v2")

NUM_CLASSES = 3
LABEL_CONFIG_VERSION = "v2_log_shrunk"
SHRINKAGE_K = 10.0


class AblationClassifier(nn.Module):
    def __init__(
        self,
        feature_mode: str,
        num_cities: int,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.35,
    ):
        super().__init__()

        self.feature_mode = feature_mode

        if feature_mode == "city":
            self.city_embedding = nn.Embedding(
                num_embeddings=num_cities,
                embedding_dim=32,
                padding_idx=0,
            )
            input_dim = 32
        elif feature_mode == "bed_bath":
            self.city_embedding = None
            input_dim = 2
        else:
            raise ValueError("Unsupported feature mode: " + feature_mode)

        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if self.feature_mode == "city":
            features = self.city_embedding(features.long())
        else:
            features = features.float()

        return self.classifier(features)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_splits():
    with (SPLIT_DIR / "split_indices.json").open("r") as file:
        split_data = json.load(file)

    with (SPLIT_DIR / "group_manifest.json").open("r") as file:
        manifest = json.load(file)

    train_ids = [str(x) for x in split_data["train"]]
    val_ids = [str(x) for x in split_data["val"]]
    test_ids = [str(x) for x in split_data["test"]]

    group_map = manifest.get("group_of_image_id")
    if not isinstance(group_map, dict):
        raise ValueError("Missing group_of_image_id in group manifest.")

    for name, ids in (
        ("train", train_ids),
        ("validation", val_ids),
        ("test", test_ids),
    ):
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate IDs in " + name + " split.")

        missing = set(ids) - set(group_map)
        if missing:
            raise ValueError(
                "Missing group IDs in " + name + " split: "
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
    print("Train:", len(train_ids))
    print("Validation:", len(val_ids))
    print("Test:", len(test_ids))
    print("Group overlap: none")

    return train_ids, val_ids, test_ids


def make_dataset(records, feature_mode: str):
    if feature_mode == "city":
        features = torch.as_tensor(
            [record["city_index"] for record in records],
            dtype=torch.long,
        )
    else:
        features = torch.as_tensor(
            np.stack(
                [record["numeric_features"] for record in records]
            ),
            dtype=torch.float32,
        )

    labels = torch.as_tensor(
        [record["label"] for record in records],
        dtype=torch.long,
    )

    return TensorDataset(features, labels)


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    targets = []
    predictions = []

    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(features)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)
        targets.extend(labels.detach().cpu().tolist())
        predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())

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
        "targets": targets,
        "predictions": predictions,
    }


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        json.dump(data, file, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--features",
        choices=["city", "bed_bath"],
        required=True,
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    if args.features == "city":
        output_dir = RUNS_DIR / "tabular_ablation_city_only"
        feature_names = ["city_id_raw"]
    else:
        output_dir = RUNS_DIR / "tabular_ablation_bed_bath_only"
        feature_names = ["bed", "bath"]

    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("TABULAR ABLATION:", args.features.upper())
    print("=" * 65)
    print("Device:", device)
    print("Input features:", feature_names)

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

    all_split_ids = set(train_ids) | set(val_ids) | set(test_ids)
    missing = all_split_ids - set(records_by_id)

    if missing:
        raise ValueError(
            "Split IDs missing from records: "
            + str(list(missing)[:10])
        )

    train_records = [records_by_id[x] for x in train_ids]
    val_records = [records_by_id[x] for x in val_ids]

    # Target statistics are fitted on training records only.
    target_stats = fit_labels(
        records,
        train_ids,
        label_config_version=LABEL_CONFIG_VERSION,
        shrinkage_k=SHRINKAGE_K,
    )

    # Both numeric statistics and city vocabulary are train-fitted.
    metadata_preprocessing = fit_metadata_preprocessing(
        train_records
    )
    apply_metadata_preprocessing(
        records,
        metadata_preprocessing,
    )

    train_dataset = make_dataset(train_records, args.features)
    val_dataset = make_dataset(val_records, args.features)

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
        raise ValueError("A class is absent from the training split.")

    class_weights = len(train_labels) / (
        NUM_CLASSES * class_counts.astype(np.float64)
    )
    class_weights /= class_weights.mean()

    class_weights_tensor = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )

    num_cities = len(
        metadata_preprocessing["city_to_idx"]
    ) + 1

    model = AblationClassifier(
        feature_mode=args.features,
        num_cities=num_cities,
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
        "experiment": "tabular_ablation_" + args.features,
        "feature_mode": args.features,
        "input_features": feature_names,
        "excluded_features": [
            "price",
            "price_per_sqft",
            "sqft",
            "image",
            "street",
        ],
        "label_config_version": LABEL_CONFIG_VERSION,
        "shrinkage_k": SHRINKAGE_K,
        "class_counts_train": class_counts.tolist(),
        "num_cities_in_train_vocabulary": num_cities - 1,
        "batch_size": args.batch_size,
        "epochs_max": args.epochs,
        "learning_rate": args.lr,
        "patience": args.patience,
        "seed": args.seed,
        "train_count": len(train_records),
        "validation_count": len(val_records),
        "test_count": len(test_ids),
        "preprocessing_fit_on": "train_only",
        "test_evaluated": False,
    }
    save_json(output_dir / "experiment_config.json", config)

    print("Train class counts:", class_counts.tolist())
    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )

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
        save_json(output_dir / "history.json", history)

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
                    "feature_mode": args.features,
                    "metadata_preprocessing": metadata_preprocessing,
                    "target_stats": target_stats,
                    "num_cities": num_cities,
                },
                output_dir / "best_model.pth",
            )
            print("Saved new best checkpoint.")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print("Early stopping.")
            break

    checkpoint = torch.load(
        output_dir / "best_model.pth",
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

    report = classification_report(
        final_val["targets"],
        final_val["predictions"],
        labels=[0, 1, 2],
        target_names=["Low", "Average", "High"],
        output_dict=True,
        zero_division=0,
    )

    results = {
        "feature_mode": args.features,
        "input_features": feature_names,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "train_macro_f1": final_train["macro_f1"],
        "train_accuracy": final_train["accuracy"],
        "validation_macro_f1": final_val["macro_f1"],
        "validation_accuracy": final_val["accuracy"],
        "validation_confusion_matrix": final_val["confusion_matrix"],
        "validation_classification_report": report,
        "class_order": ["Low", "Average", "High"],
        "test_evaluated": False,
    }

    save_json(output_dir / "validation_results.json", results)

    print("=" * 65)
    print("ABLATION COMPLETE:", args.features.upper())
    print("=" * 65)
    print("Best epoch:", best_epoch)
    print("Best validation macro F1: {:.4f}".format(best_f1))
    print("Validation accuracy: {:.4f}".format(final_val["accuracy"]))
    print("Test set evaluated: NO")
    print("Checkpoint:", output_dir / "best_model.pth")
    print("Results:", output_dir / "validation_results.json")


if __name__ == "__main__":
    main()
