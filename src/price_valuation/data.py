"""Price valuation (Oussama Hamdaoui) — shared, torch-free data layer for the price-valuation pipeline.

Responsibilities:
  * load the raw ``socal2.csv`` with its STRUCTURAL columns (bed, bath, sqft,
    city, street) and the price target;
  * apply the same row-validity rules as Member A (positive price and sqft,
    unique image id, optional existing image file) so that ids line up with
    Member A's ``split_indices.json``;
  * attach a train / val / test partition from a split file and FAIL CLOSED on
    overlap, duplicates, unknown ids or missing coverage;
  * expose property-group keys (normalized full address) for group-aware inner
    cross-validation, so the same house never sits on both sides of a CV fold.

Nothing here imports torch, so the structural model, the linear regression and
the evaluation can run anywhere the CSV is available.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.group_split import normalize_address  # noqa: E402  (PIL/pandas only)

# Paths used by Member A's final e0 run (checkpoint train_config).
DEFAULT_CSV_PATH = (
    "/kaggle/input/datasets/nikhilkushwaha2529/real-estate-with-image/"
    "Real_estatewith_image/archive-2/socal2.csv"
)
DEFAULT_IMAGES_DIR = (
    "/kaggle/input/datasets/nikhilkushwaha2529/real-estate-with-image/"
    "Real_estatewith_image/archive-2/socal2/socal_pics/"
)
DEFAULT_SPLIT_FILE = "/kaggle/working/output/leakage_resistant_split/split_indices.json"
DEFAULT_OUTPUT_ROOT = "/kaggle/working/output/price_valuation"

# Member A's final property-disjoint split (README / handoff). Used only as a
# warning-level sanity check: a regenerated split must reproduce these counts.
EXPECTED_MEMBER_A_COUNTS = {"train": 10829, "val": 2337, "test": 2308}

SPLITS = ("train", "val", "test")
MISSING_TOKENS = {"", "nan", "none", "null", "na"}

# Canonical name -> accepted CSV headers (normalized, lower-case).
COLUMN_ALIASES: Dict[str, Sequence[str]] = {
    "image_id": ("image_id", "imageid", "id", "img_id"),
    "street": ("street", "address", "street_address"),
    "city": ("citi", "city", "city_name"),
    "city_code": ("n_citi", "nciti", "city_code"),
    "bed": ("bed", "beds", "bedrooms"),
    "bath": ("bath", "baths", "bathrooms"),
    "sqft": ("sqft", "sq_ft", "square_feet", "living_area"),
    "price": ("price", "sale_price", "listing_price"),
}
REQUIRED_COLUMNS = ("image_id", "bed", "bath", "sqft", "price")


# ---------------------------------------------------------------------------
# Small helpers (mirrors src/dataset.py so ids match, without importing torch)
# ---------------------------------------------------------------------------
def _normalize_name(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def normalize_image_id(value: Any) -> Optional[str]:
    """Map '42', 42.0, '42.jpg' or 'a/b/42.jpg' to the stem '42' (as Member A)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip().replace("\\", "/")
    if _normalize_name(text) in MISSING_TOKENS:
        return None
    stem = os.path.splitext(os.path.basename(text))[0].strip()
    if _normalize_name(stem) in MISSING_TOKENS:
        return None
    try:
        number = float(stem)
        if np.isfinite(number) and number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass
    return stem


def _positive_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number) or number <= 0:
        return None
    return number


def _non_negative_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(number) or number < 0:
        return float("nan")
    return number


def _city_key(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    return None if _normalize_name(text) in MISSING_TOKENS else text


def id_sort_key(image_id: str):
    return (0, int(image_id)) if str(image_id).isdigit() else (1, str(image_id))


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_columns(frame: pd.DataFrame) -> Dict[str, Optional[str]]:
    normalized = {_normalize_name(column): column for column in frame.columns}
    detected: Dict[str, Optional[str]] = {}
    for role, aliases in COLUMN_ALIASES.items():
        detected[role] = next((normalized[a] for a in aliases if a in normalized), None)
    missing = [role for role in REQUIRED_COLUMNS if detected[role] is None]
    if missing:
        raise KeyError(
            f"Could not detect required column(s) {missing}. "
            f"Available columns: {list(frame.columns)}"
        )
    return detected


# ---------------------------------------------------------------------------
# CSV -> clean structural frame
# ---------------------------------------------------------------------------
def load_structural_frame(
    csv_path: str,
    images_dir: Optional[str] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Load the CSV into one validated row per ``image_id``.

    Row rules match ``src.dataset.load_and_validate_records`` (positive price and
    sqft, first occurrence of an id wins, optional image-file existence), so the
    surviving ids are exactly the ids Member A's split covers. ``bed``/``bath``
    may be missing or zero (studios); missing values become NaN and are imputed
    later from TRAIN statistics only.
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if images_dir is not None and not os.path.isdir(images_dir):
        raise NotADirectoryError(f"Images directory not found: {images_dir}")

    raw = pd.read_csv(csv_path)
    cols = detect_columns(raw)
    rows: List[Dict[str, Any]] = []
    seen = set()
    skipped = 0
    for record in raw.to_dict("records"):
        image_id = normalize_image_id(record[cols["image_id"]])
        price = _positive_float(record[cols["price"]])
        sqft = _positive_float(record[cols["sqft"]])
        if image_id is None or price is None or sqft is None or image_id in seen:
            skipped += 1
            continue
        image_path = None
        if images_dir is not None:
            image_path = os.path.join(images_dir, f"{image_id}.jpg")
            if not os.path.isfile(image_path):
                skipped += 1
                continue
        seen.add(image_id)
        street = record[cols["street"]] if cols["street"] else None
        rows.append({
            "image_id": image_id,
            "street": None if street is None or (isinstance(street, float) and np.isnan(street)) else str(street),
            "city": _city_key(record[cols["city"]]) if cols["city"] else None,
            "bed": _non_negative_float(record[cols["bed"]]),
            "bath": _non_negative_float(record[cols["bath"]]),
            "sqft": sqft,
            "price": price,
            "image_path": image_path,
        })
    if not rows:
        raise ValueError("No valid rows survived CSV validation.")
    frame = pd.DataFrame(rows)
    frame["log_price"] = np.log(frame["price"])
    frame["group_key"] = [property_group_key(s, i) for s, i in zip(frame["street"], frame["image_id"])]
    frame = frame.sort_values("image_id", key=lambda s: s.map(id_sort_key)).reset_index(drop=True)
    frame.attrs["skipped_rows"] = skipped
    frame.attrs["detected_columns"] = cols
    if verbose:
        print(f"Loaded {len(frame)} valid rows from {csv_path} (skipped {skipped}).")
    return frame


def property_group_key(street: Any, image_id: str) -> str:
    """Group key for inner CV: normalized full address, else a singleton id key."""
    address = normalize_address(street)
    return f"addr:{address}" if address else f"id:{image_id}"


# ---------------------------------------------------------------------------
# Split handling — fail closed
# ---------------------------------------------------------------------------
def load_split(split_file: str) -> Dict[str, List[str]]:
    if not os.path.isfile(split_file):
        raise FileNotFoundError(
            f"Split file not found: {split_file}. Regenerate Member A's split with "
            "src/group_split.py (seed 42) — see docs/price_valuation/KAGGLE_GUIDE.md."
        )
    with open(split_file, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    split: Dict[str, List[str]] = {}
    for name in SPLITS:
        if name not in payload:
            raise ValueError(f"Split file is missing the '{name}' list.")
        ids = [normalize_image_id(i) for i in payload[name]]
        if any(i is None for i in ids):
            raise ValueError(f"Split '{name}' contains an empty/invalid id.")
        if len(ids) != len(set(ids)):
            raise ValueError(f"Split '{name}' contains duplicate ids.")
        split[name] = ids
    sets = {name: set(split[name]) for name in SPLITS}
    if sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]:
        raise ValueError("Split train/val/test ids overlap — refusing a leaking split.")
    return split


def assign_split(frame: pd.DataFrame, split: Mapping[str, Sequence[str]], strict: bool = True) -> pd.DataFrame:
    """Return a copy of ``frame`` with a ``split`` column.

    ``strict`` requires every valid CSV row to be in exactly one partition and
    every split id to exist in the CSV (the Member A contract). Also checks that
    no property group (address) is divided across partitions.
    """
    owner = {image_id: name for name in SPLITS for image_id in split[name]}
    out = frame.copy()
    out["split"] = out["image_id"].map(owner)
    unknown = sorted(set(owner) - set(out["image_id"]))
    unassigned = int(out["split"].isna().sum())
    if strict and (unknown or unassigned):
        raise ValueError(
            f"Split/CSV mismatch: {len(unknown)} split ids absent from the CSV, "
            f"{unassigned} valid CSV rows absent from the split. Use the same CSV "
            "and image folder as Member A."
        )
    out = out[out["split"].notna()].reset_index(drop=True)
    crossing = out.groupby("group_key")["split"].nunique()
    crossing = crossing[crossing > 1]
    real_crossing = [g for g in crossing.index if g.startswith("addr:")]
    if real_crossing:
        raise ValueError(
            f"{len(real_crossing)} address groups cross partitions (e.g. {real_crossing[:3]}). "
            "The split is not property-disjoint."
        )
    return out


def apply_group_manifest(frame: pd.DataFrame, split_file: str) -> pd.DataFrame:
    """Use Member A's property groups (address + exact image hash) when available.

    ``src/group_split.py`` writes ``group_manifest.json`` next to
    ``split_indices.json``. Its ``group_of_image_id`` is a strictly finer-grained
    safety net than address alone, so inner CV folds inherit it. Without the
    manifest the address key from ``property_group_key`` is kept.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(split_file)), "group_manifest.json")
    if not os.path.isfile(path):
        print("No group_manifest.json next to the split file: inner CV groups = normalized address.")
        return frame
    groups = {normalize_image_id(k): str(v) for k, v in load_json(path)["group_of_image_id"].items()}
    out = frame.copy()
    mapped = out["image_id"].map(groups)
    if mapped.isna().any():
        raise ValueError(f"{int(mapped.isna().sum())} rows are missing from group_manifest.json.")
    out["group_key"] = "grp:" + mapped
    if (out.groupby("group_key")["split"].nunique() > 1).any():
        raise ValueError("A Member A property group crosses partitions.")
    print(f"Inner CV groups from {path} ({out['group_key'].nunique()} groups).")
    return out


def split_summary(frame: pd.DataFrame) -> Dict[str, int]:
    return {name: int((frame["split"] == name).sum()) for name in SPLITS}


def check_member_a_counts(counts: Mapping[str, int]) -> bool:
    """Warn (not fail) when counts differ from Member A's documented split."""
    ok = all(int(counts.get(k, -1)) == v for k, v in EXPECTED_MEMBER_A_COUNTS.items())
    if not ok:
        print(
            f"WARNING: split counts {dict(counts)} differ from Member A's documented "
            f"{EXPECTED_MEMBER_A_COUNTS}. The e0 checkpoint is only valid for val/test "
            "rows of the exact split it was trained on."
        )
    return ok


# ---------------------------------------------------------------------------
# Small I/O helpers
# ---------------------------------------------------------------------------
def utf8_console() -> None:
    """Avoid UnicodeEncodeError for ±, ², Δ on legacy Windows consoles (cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def dump_json(path: str, payload: Any) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=False, default=_json_default)


def load_json(path: str) -> Any:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _json_default(value: Any):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Not JSON serializable: {type(value)}")


def require_columns(frame: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise KeyError(f"{name} is missing columns {missing}.")
