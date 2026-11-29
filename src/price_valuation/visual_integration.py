"""Price valuation (Oussama Hamdaoui) — Task 2: integrate Member A's CNN visual-condition score.

    python src/price_valuation/visual_integration.py --split_file <member_a_split_indices.json>

Scores the exterior photo of every VALIDATION and TEST house with Member A's
final ``e0_reference_group_split`` checkpoint through the public
``VisionAgent`` API, and writes one row per image:

    image_id, split, condition_score, p_low, p_average, p_high, label,
    confidence, model, checkpoint, checkpoint_sha256, visual_source

Task 3 joins this file to the Random Forest predictions on ``image_id``.

Leakage rules (docs/MEMBER_A_TECHNICAL_HANDOFF.md §3, §7):
  * e0 trained on Member A's TRAIN partition, so its scores are honest only for
    val/test rows of THAT EXACT split. Before scoring, the split is verified
    against the checkpoint's own fingerprint (``label_stats``: number of train
    records, per-city train counts for all cities, global train median of
    log(price/sqft)). A mismatch refuses to run.
  * TRAIN rows are never scored with e0 (they would be in-sample). If
    group-aware OOF scores exist (``src/oof_predict.py`` contract) they can be
    attached with ``--oof_csv``; they are validated and labelled
    ``group_aware_oof``. Otherwise train rows simply have no visual score and
    Task 3 fits on the validation partition.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.oof_contract import OOF_COLUMNS  # noqa: E402
from src.price_valuation.visual_scores import (  # noqa: E402
    condition_score_from_probabilities,
    make_visual_row,
)
from src.price_valuation.data import (  # noqa: E402
    utf8_console,
    DEFAULT_CSV_PATH,
    DEFAULT_IMAGES_DIR,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_SPLIT_FILE,
    assign_split,
    dump_json,
    ensure_dir,
    load_split,
    load_structural_frame,
    sha256_file,
    split_summary,
)

DEFAULT_CHECKPOINT = os.path.join(_REPO_ROOT, "checkpoints", "member_a_cnn_e0_reference_group_split_best.pth")
E0_SHA256 = "9ffd1952fca3f18627d5070a3f3d7eeb8781f101a245d9675efa285d98d7cd4b"
HELDOUT_SOURCE = "e0_final_checkpoint_heldout"
UNVERIFIED_SOURCE = "e0_unverified_split"  # rejected by Tasks 3 and 4
OOF_SOURCE = "group_aware_oof"
VISUAL_COLUMNS = ["image_id", "split", "condition_score", "p_low", "p_average", "p_high", "label",
                  "confidence", "model", "checkpoint", "checkpoint_sha256", "visual_source"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv_path", default=DEFAULT_CSV_PATH)
    p.add_argument("--images_dir", default=DEFAULT_IMAGES_DIR)
    p.add_argument("--split_file", default=DEFAULT_SPLIT_FILE)
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--output_dir", default=os.path.join(DEFAULT_OUTPUT_ROOT, "visual"))
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--oof_csv", default=None, help="Optional group-aware OOF scores for TRAIN rows.")
    p.add_argument("--allow_unverified_split", action="store_true",
                   help="DANGEROUS: score even if the split does not match the checkpoint fingerprint.")
    return p


# ---------------------------------------------------------------------------
# Leakage guards (pure, unit-tested)
# ---------------------------------------------------------------------------
def checkpoint_fingerprint_problems(label_stats: Mapping[str, Any], train: pd.DataFrame) -> List[str]:
    """Compare the split's TRAIN rows with statistics frozen in the checkpoint.

    Returns a list of human-readable mismatches (empty list = verified).
    """
    problems: List[str] = []
    n_expected = label_stats.get("n_train_records")
    if n_expected is None or int(n_expected) != len(train):
        problems.append(f"n_train_records: checkpoint {n_expected} vs split train {len(train)}")
    expected_counts = {str(k): int(v) for k, v in (label_stats.get("city_counts") or {}).items()}
    actual_counts = train["city"].dropna().astype(str).value_counts().to_dict()
    if not expected_counts:
        problems.append("checkpoint has no city_counts fingerprint")
    elif expected_counts != {k: int(v) for k, v in actual_counts.items()}:
        differing = sorted(set(expected_counts) ^ set(actual_counts)) or sorted(
            c for c in expected_counts if expected_counts[c] != actual_counts.get(c))
        problems.append(f"per-city train counts differ (e.g. {differing[:5]})")
    log_pps = np.log(train["price"].to_numpy(float) / train["sqft"].to_numpy(float))
    if len(log_pps):
        p1, p99 = (float(v) for v in np.percentile(log_pps, [1, 99]))
        actual = {"clip_log_p1": p1, "clip_log_p99": p99,
                  "global_median_log": float(np.median(np.clip(log_pps, p1, p99)))}
        for key, value in actual.items():
            expected = label_stats.get(key)
            if expected is not None and not np.isclose(value, float(expected), rtol=0, atol=1e-9):
                problems.append(f"{key}: checkpoint {expected} vs split train {value}")
    return problems


def score_heldout(agent: Any, rows: pd.DataFrame, checkpoint: str, checkpoint_sha: str,
                  batch_size: int) -> pd.DataFrame:
    """Score val/test rows with ``agent.score_batch``; refuses any train row."""
    if (rows["split"] == "train").any():
        raise ValueError("Refusing to score TRAIN rows with the final checkpoint (in-sample leakage).")
    results = agent.score_batch(list(rows["image_path"]), batch_size=batch_size)
    if len(results) != len(rows):
        raise RuntimeError("Visual scorer returned a different number of results than inputs.")
    out = []
    for (_, row), result in zip(rows.iterrows(), results):
        record = make_visual_row(row["image_id"], row["split"], result, checkpoint,
                                 checkpoint_sha, HELDOUT_SOURCE)
        out.append(record)
    return pd.DataFrame(out)[VISUAL_COLUMNS]


def load_oof_scores(path: str, train_ids: Sequence[str], heldout_ids: Sequence[str],
                    final_checkpoint_sha: str) -> pd.DataFrame:
    """Validate Member A's OOF CSV contract and return it in VISUAL_COLUMNS form."""
    oof = pd.read_csv(path, dtype={"image_id": str})
    missing = [c for c in OOF_COLUMNS if c not in oof.columns]
    if missing:
        raise KeyError(f"OOF CSV is missing columns {missing}.")
    if oof["image_id"].duplicated().any():
        raise ValueError("OOF CSV has duplicate image_id rows.")
    ids = set(oof["image_id"])
    if ids & set(heldout_ids):
        raise ValueError("OOF CSV contains validation/test ids — refusing.")
    if ids != set(train_ids):
        raise ValueError(f"OOF CSV must cover exactly the train rows "
                         f"(missing {len(set(train_ids) - ids)}, extra {len(ids - set(train_ids))}).")
    if oof["fold"].nunique() < 2:
        raise ValueError("OOF CSV must come from at least two folds.")
    for ckpt in oof["checkpoint"].unique():
        if os.path.isfile(str(ckpt)) and sha256_file(str(ckpt)) == final_checkpoint_sha:
            raise ValueError("OOF rows were scored with the final checkpoint, which trained on them.")
    out = oof.assign(split="train", checkpoint_sha256="", visual_source=OOF_SOURCE)
    return out[VISUAL_COLUMNS]


def run(args: argparse.Namespace, agent: Optional[Any] = None) -> Dict[str, Any]:
    utf8_console()
    out_dir = ensure_dir(args.output_dir)
    frame = assign_split(load_structural_frame(args.csv_path, args.images_dir), load_split(args.split_file))
    counts = split_summary(frame)
    print(f"Split counts: {counts}")

    # An injected agent (e.g. synthetic tests) may not have a real checkpoint
    # file. Derive a deterministic SHA from the path so the contract stays
    # complete without fabricating a model weight fingerprint.
    if agent is not None and not os.path.isfile(args.checkpoint):
        import hashlib
        checkpoint_sha = hashlib.sha256(args.checkpoint.encode("utf-8")).hexdigest()
        print("NOTE: injected scorer with no checkpoint file; using a path-derived fingerprint.")
    else:
        checkpoint_sha = sha256_file(args.checkpoint)

    if agent is None:
        from src.price_valuation.visual_scores import MultimodalVisualScorer
        try:
            agent = MultimodalVisualScorer(args.checkpoint, device=args.device)
            print(f"Loaded multimodal checkpoint: {args.checkpoint}")
        except (ValueError, KeyError) as exc:
            raise ValueError(
                f"{exc}\nProvide a real multimodal checkpoint (DMPROJ_MULTIMODAL_CHECKPOINT) "
                "or use --oof_csv to import precomputed scores. The tabular checkpoint "
                "is not a visual model and will never be substituted."
            ) from exc
    label_stats = getattr(agent, "label_stats", {}) or {}

    problems = checkpoint_fingerprint_problems(label_stats, frame[frame["split"] == "train"])
    if problems:
        message = ("Split does NOT match the checkpoint's training split:\n  - " + "\n  - ".join(problems) +
                   "\nScoring val/test with this checkpoint could leak training images.")
        if not args.allow_unverified_split:
            raise ValueError(message)
        print("WARNING (overridden by --allow_unverified_split): " + message)
    else:
        print("Checkpoint fingerprint verified: split train == checkpoint training data "
              f"({label_stats.get('n_train_records')} rows, {len(label_stats.get('city_counts', {}))} cities).")
    if checkpoint_sha != E0_SHA256:
        print(f"NOTE: checkpoint SHA-256 {checkpoint_sha} is not the documented e0 release.")

    heldout = frame[frame["split"].isin(["val", "test"])].reset_index(drop=True)
    print(f"Scoring {len(heldout)} val/test images with {args.checkpoint}")
    scores = score_heldout(agent, heldout, os.path.abspath(args.checkpoint), checkpoint_sha, args.batch_size)
    if problems:  # overridden: keep the scores for inspection, but Tasks 3/4 will refuse them
        scores["visual_source"] = UNVERIFIED_SOURCE

    if args.oof_csv:
        train_ids = frame.loc[frame["split"] == "train", "image_id"].tolist()
        oof = load_oof_scores(args.oof_csv, train_ids, heldout["image_id"].tolist(), checkpoint_sha)
        scores = pd.concat([oof, scores], ignore_index=True)
        print(f"Attached {len(oof)} group-aware OOF train scores from {args.oof_csv}")

    path = os.path.join(out_dir, "visual_scores.csv")
    scores.to_csv(path, index=False)
    summary = {
        "task": "task2_cnn_integration",
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "split_file_sha256": sha256_file(args.split_file),
        "split_counts": counts,
        "fingerprint_problems": problems,
        "fingerprint_verified": not problems,
        "rows_by_source": scores["visual_source"].value_counts().to_dict(),
        "rows_by_split": scores["split"].value_counts().to_dict(),
        "condition_score_by_split": scores.groupby("split")["condition_score"].describe().to_dict("index"),
        "label_distribution_by_split": scores.groupby("split")["label"].value_counts().unstack(fill_value=0).to_dict("index"),
        "visual_scores_sha256": sha256_file(path),
    }
    dump_json(os.path.join(out_dir, "visual_manifest.json"), summary)
    print(f"Wrote {len(scores)} rows -> {path}")
    return summary


def main(argv=None) -> Dict[str, Any]:
    utf8_console()
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
