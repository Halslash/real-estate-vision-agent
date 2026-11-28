
"""Train a frozen-DINOv2 multimodal real-estate classifier.

Uses the existing canonical grouped split.
Fits target and metadata preprocessing on training records only.
Selects the best checkpoint using validation macro F1.
Does not evaluate on the test split.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import (
    build_train_transform,
    build_eval_transform,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from src.multimodal_dataset import (
    load_multimodal_records,
    fit_labels,
    fit_metadata_preprocessing,
    apply_metadata_preprocessing,
    MultimodalHouseDataset,
)
from src.multimodal_model import MultimodalFusionModel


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
    "multimodal_dinov2_regularized"
)

NUM_CLASSES = 3
LABEL_CONFIG_VERSION = "v2_log_shrunk"
SHRINKAGE_K = 10.0


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = True


def load_split():
    split_path = SPLIT_DIR / "split_indices.json"
    manifest_path = SPLIT_DIR / "group_manifest.json"

    with split_path.open() as file:
        splits = json.load(file)

    with manifest_path.open() as file:
        manifest = json.load(file)

    required = {"train", "val", "test"}
    if set(splits) != required:
        raise ValueError(f"Unexpected split keys: {list(splits)}")

    expected_counts = {
        "train": 10829,
        "val": 2337,
        "test": 2308,
    }

    for name, expected in expected_counts.items():
        actual = len(splits[name])
        if actual != expected:
            raise ValueError(
                f"{name} split has {actual} IDs; expected {expected}."
            )

    id_sets = {
        name: set(map(str, values))
        for name, values in splits.items()
    }

    if (
        id_sets["train"] & id_sets["val"]
        or id_sets["train"] & id_sets["test"]
        or id_sets["val"] & id_sets["test"]
    ):
        raise ValueError("Image IDs overlap between splits.")

    group_mapping = manifest["group_of_image_id"]

    groups = {
        name: {
            group_mapping[image_id]
            for image_id in ids
            if image_id in group_mapping
        }
        for name, ids in id_sets.items()
    }

    for name, ids in id_sets.items():
        missing = ids - set(group_mapping)
        if missing:
            raise ValueError(
                f"{len(missing)} {name} IDs are missing from group manifest."
            )

    if (
        groups["train"] & groups["val"]
        or groups["train"] & groups["test"]
        or groups["val"] & groups["test"]
    ):
        raise ValueError("Property groups overlap between splits.")

    print("Canonical split verified:")
    for name in ("train", "val", "test"):
        print(
            f"  {name}: {len(id_sets[name]):,} records, "
            f"{len(groups[name]):,} groups"
        )

    return splits


def make_loader(dataset, batch_size, workers, shuffle):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        drop_last=False,
    )


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
):
    training = optimizer is not None

    if training:
        model.train()
        # Keep the frozen visual backbone in evaluation mode.
        model.visual.eval()
    else:
        model.eval()

    total_loss = 0.0
    all_targets = []
    all_predictions = []

    for images, numeric, cities, labels in loader:
        images = images.to(device, non_blocking=True)
        numeric = numeric.to(device, non_blocking=True)
        cities = cities.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(images, numeric, cities)
                loss = criterion(logits, labels)

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )
                optimizer.step()

        total_loss += loss.item() * labels.size(0)

        predictions = logits.argmax(dim=1)

        all_targets.extend(labels.detach().cpu().tolist())
        all_predictions.extend(predictions.detach().cpu().tolist())

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(all_targets, all_predictions)
    macro_f1 = f1_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0,
    )

    return {
        "loss": float(average_loss),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "targets": all_targets,
        "predictions": all_predictions,
    }


def save_json(path: Path, data: Any):
    with path.open("w") as file:
        json.dump(data, file, indent=2, default=str)


def main():
    args = parse_args()
    set_seed(args.seed)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("MULTIMODAL TRAINING — FROZEN DINOV2")
    print("=" * 65)
    print("Device:", device)

    # ---------------------------------------------------------
    # 1. Load and verify canonical split
    # ---------------------------------------------------------
    splits = load_split()

    # ---------------------------------------------------------
    # 2. Load actual CSV and images
    # ---------------------------------------------------------
    records = load_multimodal_records(
        str(CSV_PATH),
        str(IMAGES_DIR),
    )

    record_by_id = {
        str(record["image_id"]): record
        for record in records
    }

    for name in ("train", "val", "test"):
        missing = set(map(str, splits[name])) - set(record_by_id)
        if missing:
            raise ValueError(
                f"{len(missing)} {name} IDs are missing from loaded records."
            )

    train_records = [
        record_by_id[str(image_id)]
        for image_id in splits["train"]
    ]
    val_records = [
        record_by_id[str(image_id)]
        for image_id in splits["val"]
    ]

    # ---------------------------------------------------------
    # 3. Fit target statistics on training data ONLY
    # ---------------------------------------------------------
    target_stats = fit_labels(
        records,
        splits["train"],
        label_config_version=LABEL_CONFIG_VERSION,
        shrinkage_k=SHRINKAGE_K,
    )

    # ---------------------------------------------------------
    # 4. Fit metadata preprocessing on training data ONLY
    # ---------------------------------------------------------
    metadata_preprocessing = fit_metadata_preprocessing(
        train_records
    )

    apply_metadata_preprocessing(
        records,
        metadata_preprocessing,
    )

    train_labels = np.asarray(
        [record["label"] for record in train_records],
        dtype=np.int64,
    )

    val_labels = np.asarray(
        [record["label"] for record in val_records],
        dtype=np.int64,
    )

    classes = np.unique(train_labels)

    if not np.array_equal(classes, np.arange(NUM_CLASSES)):
        raise ValueError(
            f"Training labels must contain classes 0, 1, 2. "
            f"Found: {classes.tolist()}"
        )

    print("\nTraining label distribution:")
    for label in range(NUM_CLASSES):
        print(
            f"  Class {label}: "
            f"{int((train_labels == label).sum()):,}"
        )

    print("\nValidation label distribution:")
    for label in range(NUM_CLASSES):
        print(
            f"  Class {label}: "
            f"{int((val_labels == label).sum()):,}"
        )

    # ---------------------------------------------------------
    # 5. Create datasets and loaders
    # ---------------------------------------------------------
    train_transform = build_train_transform(
        image_size=224,
        resize_size=256,
        augmentation="improved",
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    )

    eval_transform = build_eval_transform()

    train_dataset = MultimodalHouseDataset(
        train_records,
        transform=train_transform,
    )

    val_dataset = MultimodalHouseDataset(
        val_records,
        transform=eval_transform,
    )

    train_loader = make_loader(
        train_dataset,
        args.batch_size,
        args.workers,
        shuffle=True,
    )

    val_loader = make_loader(
        val_dataset,
        args.batch_size,
        args.workers,
        shuffle=False,
    )

    # ---------------------------------------------------------
    # 6. Build multimodal model
    # ---------------------------------------------------------
    num_cities = len(
        metadata_preprocessing["city_to_idx"]
    )

    model = MultimodalFusionModel(
        num_cities=num_cities,
        num_numeric=2,
        num_classes=NUM_CLASSES,
        architecture="dinov2_vitb14",
        pretrained=True,
        image_size=224,
        dropout=0.50,
    ).to(device)

    model.freeze_visual()

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    print("\nModel configuration:")
    print("  Architecture: DINOv2 ViT-B/14")
    print("  Cities:", num_cities)
    print("  Visual backbone frozen:", True)
    print(
        "  Trainable parameters:",
        f"{sum(p.numel() for p in trainable_parameters):,}",
    )

    # ---------------------------------------------------------
    # 7. Loss and optimizer
    # ---------------------------------------------------------
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_labels,
    )

    class_weights_tensor = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights_tensor,
        label_smoothing=0.05,
    )

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.lr,
        weight_decay=5e-4,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    # ---------------------------------------------------------
    # 8. Save experiment configuration
    # ---------------------------------------------------------
    config = {
        "architecture": "dinov2_vitb14",
        "pretrained": True,
        "visual_frozen": True,
        "label_config_version": LABEL_CONFIG_VERSION,
        "shrinkage_k": SHRINKAGE_K,
        "num_classes": NUM_CLASSES,
        "num_cities": num_cities,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "patience": args.patience,
        "seed": args.seed,
        "train_count": len(train_records),
        "validation_count": len(val_records),
        "test_evaluated": False,
    }

    save_json(OUTPUT_DIR / "experiment_config.json", config)

    # ---------------------------------------------------------
    # 9. Training loop
    # ---------------------------------------------------------
    best_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        print(f"\n{'=' * 65}")
        print(f"EPOCH {epoch}/{args.epochs}")
        print("=" * 65)

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            optimizer=None,
        )

        scheduler.step(val_metrics["macro_f1"])

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Train | loss {train_metrics['loss']:.4f} "
            f"| accuracy {train_metrics['accuracy']:.4f} "
            f"| macro F1 {train_metrics['macro_f1']:.4f}"
        )

        print(
            f"Val   | loss {val_metrics['loss']:.4f} "
            f"| accuracy {val_metrics['accuracy']:.4f} "
            f"| macro F1 {val_metrics['macro_f1']:.4f}"
        )

        print(f"Learning rate: {current_lr:.2e}")

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "learning_rate": current_lr,
        })

        save_json(OUTPUT_DIR / "history.json", history)

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0

            checkpoint = {
                "epoch": epoch,
                "best_val_macro_f1": best_f1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "target_stats": target_stats,
                "metadata_preprocessing": metadata_preprocessing,
                "config": config,
            }

            torch.save(
                checkpoint,
                OUTPUT_DIR / "best_model.pth",
            )

            print("Saved new best checkpoint.")
        else:
            epochs_without_improvement += 1
            print(
                "No improvement:",
                epochs_without_improvement,
                "/",
                args.patience,
            )

        if epochs_without_improvement >= args.patience:
            print("\nEarly stopping triggered.")
            break

    # ---------------------------------------------------------
    # 10. Report best validation checkpoint
    # ---------------------------------------------------------
    checkpoint = torch.load(
        OUTPUT_DIR / "best_model.pth",
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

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
        zero_division=0,
        output_dict=True,
    )

    results = {
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_f1,
        "validation_accuracy": final_val["accuracy"],
        "validation_macro_f1": final_val["macro_f1"],
        "validation_confusion_matrix": confusion_matrix(
            final_val["targets"],
            final_val["predictions"],
            labels=[0, 1, 2],
        ).tolist(),
        "validation_classification_report": report,
        "test_evaluated": False,
    }

    save_json(OUTPUT_DIR / "validation_results.json", results)

    print("\n" + "=" * 65)
    print("MULTIMODAL TRAINING COMPLETE")
    print("=" * 65)
    print("Best epoch:", best_epoch)
    print(f"Best validation macro F1: {best_f1:.4f}")
    print(f"Validation accuracy: {final_val['accuracy']:.4f}")
    print("Test set evaluated: NO")
    print("Checkpoint:", OUTPUT_DIR / "best_model.pth")
    print("Results:", OUTPUT_DIR / "validation_results.json")


if __name__ == "__main__":
    main()
