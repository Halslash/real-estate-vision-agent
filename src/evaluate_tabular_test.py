
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

from src.multimodal_dataset import (
    load_multimodal_records,
    apply_metadata_preprocessing,
)
from src.dataset import compute_labels
from src.train_tabular import TabularClassifier


from src.paths import (
    get_checkpoint_path,
    get_csv_path,
    get_images_dir,
    get_output_dir,
    get_split_dir,
)

CSV_PATH = get_csv_path()
IMAGES_DIR = get_images_dir()
SPLIT_DIR = get_split_dir()
CHECKPOINT_PATH = get_checkpoint_path()
OUTPUT_PATH = get_output_dir("experiments_v2/multiseed/tabular/seed_43/final_test_results.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-sealed-evaluation", action="store_true",
        help="Required explicitly: the held-out test was already evaluated once. Do not rerun it.",
    )
    parsed = parser.parse_args(argv)
    if not parsed.allow_sealed_evaluation:
        raise SystemExit(
            "Refusing to rerun the sealed held-out test evaluation. "
            "The documented result is in reports/experiments/multiseed/tabular/seed_43/final_test_results.json. "
            "Pass --allow-sealed-evaluation only under a separately documented protocol."
        )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)
    print("Loading selected checkpoint:", CHECKPOINT_PATH)

    with (SPLIT_DIR / "split_indices.json").open() as f:
        splits = json.load(f)

    with (SPLIT_DIR / "group_manifest.json").open() as f:
        manifest = json.load(f)

    train_ids = [str(x) for x in splits["train"]]
    val_ids = [str(x) for x in splits["val"]]
    test_ids = [str(x) for x in splits["test"]]

    group_map = manifest["group_of_image_id"]
    train_groups = {group_map[x] for x in train_ids}
    val_groups = {group_map[x] for x in val_ids}
    test_groups = {group_map[x] for x in test_ids}

    assert not train_groups & val_groups
    assert not train_groups & test_groups
    assert not val_groups & test_groups
    assert len(test_ids) == len(set(test_ids))

    print("Grouped split integrity: verified.")
    print("Held-out test records:", len(test_ids))

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    records = load_multimodal_records(
        csv_path=str(CSV_PATH),
        images_dir=str(IMAGES_DIR),
    )

    records_by_id = {
        str(record["image_id"]): record
        for record in records
    }

    missing = set(train_ids + val_ids + test_ids) - set(records_by_id)
    if missing:
        raise ValueError(
            "Missing split IDs: " + str(list(missing)[:10])
        )

    # Reuse saved train-fitted target statistics.
    compute_labels(
        records,
        checkpoint["target_stats"],
        inplace=True,
    )

    # Reuse saved train-fitted numeric statistics and city vocabulary.
    apply_metadata_preprocessing(
        records,
        checkpoint["metadata_preprocessing"],
    )

    test_records = [records_by_id[x] for x in test_ids]

    features = torch.as_tensor(
        np.stack([
            record["numeric_features"]
            for record in test_records
        ]),
        dtype=torch.float32,
    )
    cities = torch.as_tensor(
        [record["city_index"] for record in test_records],
        dtype=torch.long,
    )
    labels = torch.as_tensor(
        [record["label"] for record in test_records],
        dtype=torch.long,
    )

    dataset = TensorDataset(features, cities, labels)
    loader = DataLoader(
        dataset,
        batch_size=512,
        shuffle=False,
        num_workers=0,
    )

    model = TabularClassifier(
        **checkpoint["model_config"]
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    targets = []
    predictions = []

    with torch.no_grad():
        for numeric, city, label in loader:
            logits = model(
                numeric.to(device),
                city.to(device),
            )
            predictions.extend(
                logits.argmax(dim=1).cpu().tolist()
            )
            targets.extend(label.tolist())

    results = {
        "model": "tabular_only_bed_bath_city",
        "selected_seed": 43,
        "selected_checkpoint_epoch": checkpoint["epoch"],
        "validation_macro_f1": checkpoint["best_val_macro_f1"],
        "test_count": len(targets),
        "test_accuracy": float(
            accuracy_score(targets, predictions)
        ),
        "test_macro_f1": float(
            f1_score(
                targets,
                predictions,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        ),
        "test_macro_precision": float(
            precision_score(
                targets,
                predictions,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        ),
        "test_macro_recall": float(
            recall_score(
                targets,
                predictions,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        ),
        "test_confusion_matrix": confusion_matrix(
            targets,
            predictions,
            labels=[0, 1, 2],
        ).tolist(),
        "test_classification_report": classification_report(
            targets,
            predictions,
            labels=[0, 1, 2],
            target_names=["Low", "Average", "High"],
            output_dict=True,
            zero_division=0,
        ),
        "class_order": ["Low", "Average", "High"],
        "preprocessing_fit_on": "train_only",
        "test_evaluated": True,
    }

    with OUTPUT_PATH.open("w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print("FINAL HELD-OUT TEST RESULTS")
    print("=" * 60)
    print("Test records:", results["test_count"])
    print("Accuracy: {:.4f}".format(results["test_accuracy"]))
    print("Macro F1: {:.4f}".format(results["test_macro_f1"]))
    print("Macro precision: {:.4f}".format(
        results["test_macro_precision"]
    ))
    print("Macro recall: {:.4f}".format(
        results["test_macro_recall"]
    ))
    print("Confusion matrix:")
    print(np.asarray(results["test_confusion_matrix"]))
    print("\nClassification report:")
    print(classification_report(
        targets,
        predictions,
        labels=[0, 1, 2],
        target_names=["Low", "Average", "High"],
        zero_division=0,
    ))
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
