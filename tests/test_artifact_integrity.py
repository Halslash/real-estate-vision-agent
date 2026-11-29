"""Checksums for sealed results and trusted checkpoints must never drift."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPECTED = {
    "artifacts/tabular_seed43_best_model.pth": "babf83bbbab11cd5f3f257dd35089ad09e333e5e01a169033deabed23678be8d",
    "checkpoints/member_a_cnn_e0_reference_group_split_best.pth": (
        "9ffd1952fca3f18627d5070a3f3d7eeb8781f101a245d9675efa285d98d7cd4b"
    ),
    "docs/price_valuation/results/price_evaluation_gate.json": (
        "d48c49958be8ea224a683c7eaea98b1d4136b9b254d52a9b456a672f753b4eb9"
    ),
    "reports/split/split_indices.json": "e811b69f3e6fcb58d4d8ccd77b19bcf1772c221f6fcd99644940e6ee7363710d",
}


def test_trusted_artifact_checksums_unchanged():
    for relative, expected in EXPECTED.items():
        digest = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        assert digest == expected, relative
