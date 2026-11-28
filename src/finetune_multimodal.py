
"""Fine-tune the last two DINOv2 blocks in the multimodal model."""

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.utils.class_weight import compute_class_weight
from torch import nn

from src.multimodal_model import MultimodalFusionModel
from src.multimodal_dataset import (
    load_multimodal_records,
    fit_labels,
    fit_metadata_preprocessing,
    apply_metadata_preprocessing,
    MultimodalHouseDataset,
)
from src.dataset import (
    build_train_transform,
    build_eval_transform,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

from src.train_multimodal import (
    CSV_PATH,
    IMAGES_DIR,
    SPLIT_DIR,
    NUM_CLASSES,
    LABEL_CONFIG_VERSION,
    SHRINKAGE_K,
    load_split,
    make_loader,
    run_epoch,
    save_json,
)


BASE_DIR = Path(
    "/home/islem/DMPROJ-v2-runs/experiments_v2/"
    "multimodal_dinov2_frozen"
)

OUTPUT_DIR = Path(
    "/home/islem/DMPROJ-v2-runs/experiments_v2/"
    "multimodal_dinov2_finetune"
)

EPOCHS = 12
BATCH_SIZE = 4
WORKERS = 2
PATIENCE = 5

VISUAL_LR = 1e-5
FUSION_LR = 1e-4
WEIGHT_DECAY = 1e-4


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("MULTIMODAL FINETUNING — LAST TWO DINOV2 BLOCKS")
    print("=" * 65)
    print("Device:", device)

    # -----------------------------------------------------
    # 1. Load the original frozen checkpoint
    # -----------------------------------------------------
    checkpoint_path = BASE_DIR / "best_model.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    print("Loaded frozen checkpoint:")
    print("  Best epoch:", checkpoint["epoch"])
    print(
        "  Validation macro F1:",
        checkpoint["best_val_macro_f1"],
    )

    # -----------------------------------------------------
    # 2. Load and verify the same canonical split
    # -----------------------------------------------------
    splits = load_split()

    # -----------------------------------------------------
    # 3. Load records and recreate training-only preprocessing
    # -----------------------------------------------------
    records = load_multimodal_records(
        str(CSV_PATH),
        str(IMAGES_DIR),
    )

    record_by_id = {
        str(record["image_id"]): record
        for record in records
    }

    for split_name in ("train", "val", "test"):
        missing = (
            set(map(str, splits[split_name]))
            - set(record_by_id)
        )
        if missing:
            raise ValueError(
                f"{len(missing)} {split_name} IDs are missing."
            )

    train_records = [
        record_by_id[str(image_id)]
        for image_id in splits["train"]
    ]

    val_records = [
        record_by_id[str(image_id)]
        for image_id in splits["val"]
    ]

    # Refit deterministically using the exact same training records.
    target_stats = fit_labels(
        records,
        splits["train"],
        label_config_version=LABEL_CONFIG_VERSION,
        shrinkage_k=SHRINKAGE_K,
    )

    metadata_preprocessing = fit_metadata_preprocessing(
        train_records
    )

    apply_metadata_preprocessing(
        records,
        metadata_preprocessing,
    )

    # Verify preprocessing matches the original checkpoint.
    if (
        target_stats != checkpoint["target_stats"]
        or metadata_preprocessing
        != checkpoint["metadata_preprocessing"]
    ):
        raise RuntimeError(
            "Preprocessing differs from the frozen checkpoint. "
            "Aborting to prevent inconsistent fine-tuning."
        )

    train_labels = np.asarray(
        [record["label"] for record in train_records],
        dtype=np.int64,
    )

    classes = np.unique(train_labels)

    # -----------------------------------------------------
    # 4. Build datasets and loaders
    # -----------------------------------------------------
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
        BATCH_SIZE,
        WORKERS,
        shuffle=True,
    )

    val_loader = make_loader(
        val_dataset,
        BATCH_SIZE,
        WORKERS,
        shuffle=False,
    )

    # -----------------------------------------------------
    # 5. Rebuild model and load the frozen checkpoint
    # -----------------------------------------------------
    num_cities = len(
        metadata_preprocessing["city_to_idx"]
    )

    model = MultimodalFusionModel(
        num_cities=num_cities,
        num_numeric=2,
        num_classes=NUM_CLASSES,
        architecture="dinov2_vitb14",
        pretrained=False,
        image_size=224,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device)

    # Unfreeze the last two visual transformer blocks.
    model.unfreeze_visual_last_blocks(
        number_of_blocks=2
    )

    visual_parameters = [
        p for p in model.visual.backbone.parameters()
        if p.requires_grad
    ]

    fusion_parameters = [
        p for name, p in model.named_parameters()
        if p.requires_grad and not name.startswith("visual.")
    ]

    if not visual_parameters or not fusion_parameters:
        raise RuntimeError(
            "Expected both visual and fusion parameters to train."
        )

    print("\nFine-tuning configuration:")
    print("  Unfrozen visual blocks: 2")
    print(
        "  Trainable visual parameters:",
        f"{sum(p.numel() for p in visual_parameters):,}",
    )
    print(
        "  Trainable fusion parameters:",
        f"{sum(p.numel() for p in fusion_parameters):,}",
    )
    print("  Visual learning rate:", VISUAL_LR)
    print("  Fusion learning rate:", FUSION_LR)

    # -----------------------------------------------------
    # 6. Loss and separate learning rates
    # -----------------------------------------------------
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_labels,
    )

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(
            class_weights,
            dtype=torch.float32,
            device=device,
        )
    )

    optimizer = torch.optim.AdamW(
        [
            {
                "params": visual_parameters,
                "lr": VISUAL_LR,
            },
            {
                "params": fusion_parameters,
                "lr": FUSION_LR,
            },
        ],
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    # -----------------------------------------------------
    # 7. Fine-tuning loop
    # -----------------------------------------------------
    best_f1 = float(checkpoint["best_val_macro_f1"])
    best_epoch = 0
    patience_counter = 0
    history = []

    print("\nStarting fine-tuning...")
    print("Initial baseline macro F1:", f"{best_f1:.4f}")

    for epoch in range(1, EPOCHS + 1):
        print(f"\n{'=' * 65}")
        print(f"FINETUNE EPOCH {epoch}/{EPOCHS}")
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
        )

        scheduler.step(val_metrics["macro_f1"])

        visual_lr = optimizer.param_groups[0]["lr"]
        fusion_lr = optimizer.param_groups[1]["lr"]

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

        print(
            f"Learning rates | visual {visual_lr:.2e} "
            f"| fusion {fusion_lr:.2e}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "visual_lr": visual_lr,
            "fusion_lr": fusion_lr,
        })

        save_json(OUTPUT_DIR / "history.json", history)

        # Only save if fine-tuning beats the frozen baseline.
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "epoch": epoch,
                    "best_val_macro_f1": best_f1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "target_stats": target_stats,
                    "metadata_preprocessing": metadata_preprocessing,
                    "config": {
                        "base_checkpoint": str(checkpoint_path),
                        "unfrozen_visual_blocks": 2,
                        "visual_lr": VISUAL_LR,
                        "fusion_lr": FUSION_LR,
                        "batch_size": BATCH_SIZE,
                        "test_evaluated": False,
                    },
                },
                OUTPUT_DIR / "best_model.pth",
            )

            print("New best: beats frozen baseline.")
            print("Fine-tuned checkpoint saved.")
        else:
            patience_counter += 1
            print(
                f"No improvement: {patience_counter}/{PATIENCE}"
            )

        if patience_counter >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    # -----------------------------------------------------
    # 8. Final validation using best fine-tuned model
    # -----------------------------------------------------
    finetuned_path = OUTPUT_DIR / "best_model.pth"

    if finetuned_path.exists():
        best_checkpoint = torch.load(
            finetuned_path,
            map_location=device,
            weights_only=False,
        )

        model.load_state_dict(
            best_checkpoint["model_state_dict"]
        )

        best_finetune_epoch = best_checkpoint["epoch"]

        print("\nBest fine-tuned checkpoint epoch:",
              best_finetune_epoch)
    else:
        # No fine-tuned epoch beat the original baseline.
        print("\nNo fine-tuned epoch beat the frozen baseline.")
        model.load_state_dict(
            checkpoint["model_state_dict"]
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
        zero_division=0,
        output_dict=True,
    )

    results = {
        "frozen_baseline_macro_f1": float(
            checkpoint["best_val_macro_f1"]
        ),
        "best_finetuned_macro_f1": float(best_f1),
        "best_finetuned_epoch": best_epoch,
        "final_validation_macro_f1": final_val["macro_f1"],
        "final_validation_accuracy": final_val["accuracy"],
        "confusion_matrix": confusion_matrix(
            final_val["targets"],
            final_val["predictions"],
            labels=[0, 1, 2],
        ).tolist(),
        "classification_report": report,
        "test_evaluated": False,
    }

    save_json(
        OUTPUT_DIR / "validation_results.json",
        results,
    )

    print("\n" + "=" * 65)
    print("FINE-TUNING COMPLETE")
    print("=" * 65)
    print(
        "Frozen baseline:",
        f"{checkpoint['best_val_macro_f1']:.4f}",
    )
    print("Best fine-tuned:", f"{best_f1:.4f}")
    print(
        "Final validation:",
        f"{final_val['macro_f1']:.4f}",
    )
    print("Test set evaluated: NO")
    print("Results:", OUTPUT_DIR / "validation_results.json")


if __name__ == "__main__":
    main()
