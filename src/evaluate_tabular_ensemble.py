
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

from src.multimodal_dataset import load_multimodal_records, apply_metadata_preprocessing
from src.dataset import compute_labels
from src.train_tabular import TabularClassifier

BASE = Path("/home/islem/DMPROJ-v2-runs/experiments_v2/multiseed/tabular")
DATA = Path("/home/islem/datasets/real-estate/Real_estatewith_image/archive-2")
SPLIT = Path("/home/islem/DMPROJ-v2-runs/split")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with (SPLIT / "split_indices.json").open() as f:
        splits = json.load(f)

    val_ids = [str(x) for x in splits["val"]]

    checkpoints = []
    for seed in (42, 43, 44):
        path = BASE / f"seed_{seed}" / "best_model.pth"
        ckpt = torch.load(path, map_location=device, weights_only=False)
        checkpoints.append((seed, ckpt))

    reference = checkpoints[0][1]

    records = load_multimodal_records(
        csv_path=str(DATA / "socal2.csv"),
        images_dir=str(DATA / "socal2/socal_pics"),
    )

    compute_labels(records, reference["target_stats"], inplace=True)
    apply_metadata_preprocessing(records, reference["metadata_preprocessing"])

    by_id = {str(r["image_id"]): r for r in records}
    missing = set(val_ids) - set(by_id)
    if missing:
        raise ValueError(f"Missing validation IDs: {list(missing)[:5]}")

    val_records = [by_id[x] for x in val_ids]

    numeric = torch.tensor(
        np.stack([r["numeric_features"] for r in val_records]),
        dtype=torch.float32,
        device=device,
    )
    cities = torch.tensor(
        [r["city_index"] for r in val_records],
        dtype=torch.long,
        device=device,
    )
    targets = np.array([r["label"] for r in val_records])

    all_probabilities = []

    for seed, ckpt in checkpoints:
        if ckpt["target_stats"] != reference["target_stats"]:
            raise ValueError("Target preprocessing differs between seeds.")
        if ckpt["metadata_preprocessing"] != reference["metadata_preprocessing"]:
            raise ValueError("Metadata preprocessing differs between seeds.")
        if ckpt["model_config"] != reference["model_config"]:
            raise ValueError("Model configurations differ.")

        model = TabularClassifier(**ckpt["model_config"]).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        with torch.no_grad():
            probabilities = torch.softmax(model(numeric, cities), dim=1)
            probabilities = probabilities.cpu().numpy()

        all_probabilities.append(probabilities)

        pred = probabilities.argmax(axis=1)
        score = f1_score(targets, pred, average="macro", zero_division=0)
        print(f"Seed {seed} validation macro F1: {score:.4f}")

    ensemble_probabilities = np.mean(all_probabilities, axis=0)
    predictions = ensemble_probabilities.argmax(axis=1)

    results = {
        "model": "three_seed_tabular_probability_ensemble",
        "seeds": [42, 43, 44],
        "validation_count": len(targets),
        "validation_accuracy": float(accuracy_score(targets, predictions)),
        "validation_macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "validation_macro_precision": float(precision_score(targets, predictions, average="macro", zero_division=0)),
        "validation_macro_recall": float(recall_score(targets, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(targets, predictions, labels=[0, 1, 2]).tolist(),
        "test_evaluated": False,
    }

    output = BASE / "ensemble_validation_results.json"
    output.write_text(json.dumps(results, indent=2))

    print("\n===== THREE-SEED ENSEMBLE =====")
    print(f"Validation accuracy: {results["validation_accuracy"]:.4f}")
    print(f"Macro F1: {results["validation_macro_f1"]:.4f}")
    print(f"Macro precision: {results["validation_macro_precision"]:.4f}")
    print(f"Macro recall: {results["validation_macro_recall"]:.4f}")
    print("Confusion matrix:")
    print(np.asarray(results["confusion_matrix"]))
    print("Test evaluated: NO")
    print("Saved:", output)

if __name__ == "__main__":
    main()
