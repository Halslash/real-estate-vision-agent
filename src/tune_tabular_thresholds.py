
import json
from pathlib import Path

import numpy as np
import torch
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
from src.paths import get_checkpoint_path, get_csv_path, get_output_dir, get_split_dir


BASE = get_output_dir("experiments_v2/multiseed/tabular")
DATA = get_csv_path().parent
SPLIT = get_split_dir()
CHECKPOINT = get_checkpoint_path()
OUTPUT = get_output_dir("experiments_v2/multiseed/tabular/threshold_tuning_validation.json")


def metrics(targets, predictions):
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(
            targets, predictions, labels=[0, 1, 2],
            average="macro", zero_division=0
        )),
        "macro_precision": float(precision_score(
            targets, predictions, labels=[0, 1, 2],
            average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            targets, predictions, labels=[0, 1, 2],
            average="macro", zero_division=0
        )),
        "confusion_matrix": confusion_matrix(
            targets, predictions, labels=[0, 1, 2]
        ).tolist(),
    }


def search_biases(log_probabilities, targets, low, high, step, center=None):
    values = np.arange(low, high + step / 2, step)
    if center is None:
        values_1 = values
        values_2 = values
    else:
        values_1 = np.arange(max(low, center[1] - 0.10), min(high, center[1] + 0.10) + step / 2, step)
        values_2 = np.arange(max(low, center[2] - 0.10), min(high, center[2] + 0.10) + step / 2, step)

    best = None
    for bias_1 in values_1:
        for bias_2 in values_2:
            biases = np.array([0.0, bias_1, bias_2])
            predictions = (log_probabilities + biases).argmax(axis=1)
            score = f1_score(targets, predictions, labels=[0, 1, 2], average="macro", zero_division=0)
            recall = recall_score(targets, predictions, labels=[0, 1, 2], average="macro", zero_division=0)
            candidate = (float(score), float(recall), biases.copy())
            if best is None or candidate[0] > best[0] + 1e-12 or (abs(candidate[0] - best[0]) <= 1e-12 and candidate[1] > best[1]):
                best = candidate
    return best


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    with (SPLIT / "split_indices.json").open() as file:
        splits = json.load(file)
    val_ids = [str(x) for x in splits["val"]]

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False,
    )

    records = load_multimodal_records(
        csv_path=str(DATA / "socal2.csv"),
        images_dir=str(DATA / "socal2/socal_pics"),
    )
    compute_labels(records, checkpoint["target_stats"], inplace=True)
    apply_metadata_preprocessing(
        records,
        checkpoint["metadata_preprocessing"],
    )

    by_id = {str(r["image_id"]): r for r in records}
    missing = set(val_ids) - set(by_id)
    if missing:
        raise ValueError(
            "Missing validation IDs: " + str(list(missing)[:5])
        )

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
    targets = np.asarray(
        [r["label"] for r in val_records],
        dtype=np.int64,
    )

    model = TabularClassifier(
        **checkpoint["model_config"]
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        probabilities = torch.softmax(
            model(numeric, cities), dim=1
        ).cpu().numpy()

    log_probabilities = np.log(
        np.clip(probabilities, 1e-12, 1.0)
    )

    baseline_predictions = probabilities.argmax(axis=1)
    baseline = metrics(targets, baseline_predictions)

    # Coarse search, then a finer search around the best bias pair.
    coarse = search_biases(
        log_probabilities, targets,
        low=-2.0, high=2.0, step=0.05,
    )
    _, _, coarse_biases = coarse

    fine = search_biases(
        log_probabilities,
        targets,
        low=-2.0,
        high=2.0,
        step=0.01,
        center=coarse_biases,
    )

    best_f1, best_recall, biases = fine
    final_biases = biases.copy()

    tuned_predictions = (
        log_probabilities + final_biases
    ).argmax(axis=1)
    tuned = metrics(targets, tuned_predictions)

    results = {
        "model": "tabular_seed_43",
        "method": "class_specific_log_probability_bias",
        "class_order": ["Low", "Average", "High"],
        "validation_count": len(targets),
        "baseline_argmax": baseline,
        "tuned_validation": tuned,
        "class_biases": final_biases.tolist(),
        "thresholds_selected_on": "validation_only",
        "test_evaluated": False,
        "warning": (
            "Tuned validation performance is subject to selection "
            "optimism and is not an independent test estimate."
        ),
        "classification_report": classification_report(
            targets,
            tuned_predictions,
            labels=[0, 1, 2],
            target_names=["Low", "Average", "High"],
            output_dict=True,
            zero_division=0,
        ),
    }

    OUTPUT.write_text(json.dumps(results, indent=2))

    print("\n===== THRESHOLD TUNING RESULTS =====")
    print("Baseline macro F1: {:.4f}".format(baseline["macro_f1"]))
    print("Baseline macro recall: {:.4f}".format(baseline["macro_recall"]))
    print("Tuned macro F1: {:.4f}".format(tuned["macro_f1"]))
    print("Tuned macro recall: {:.4f}".format(tuned["macro_recall"]))
    print("Tuned accuracy: {:.4f}".format(tuned["accuracy"]))
    print("Class biases [Low, Average, High]:", final_biases.tolist())
    print("Confusion matrix:")
    print(np.asarray(tuned["confusion_matrix"]))
    print("Test evaluated: NO")
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
