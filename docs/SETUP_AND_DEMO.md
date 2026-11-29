# Setup and demo guide

This repository is a research handoff plus a small, honest demo API and UI.
It runs on CachyOS Linux with Python 3.14.10 and Node 26, with **no GPU and no
PyTorch preinstalled**. The sealed test set has already been evaluated once;
nothing in this guide reruns it.

## What is real and what is not

| Capability | Status | Source |
| --- | --- | --- |
| Structural condition classification (bed, bath, city) | **Real inference** from `artifacts/tabular_seed43_best_model.pth` | Seed-43 tabular checkpoint shipped with the handoff |
| Test metrics (51.08% macro F1, etc.) | **Reported**, never recomputed | `docs/FINAL_EXPERIMENT_REPORT.md` |
| Price metrics (MAE $119,689, R² 0.726) | **Reported**, never recomputed | `docs/price_valuation/README.md` |
| Image-based visual scoring | **Disabled** — no multimodal checkpoint in the handoff | `src/price_valuation/visual_scores.py` explains the contract |
| Live price estimate | **Disabled** — no fitted price model in the handoff | `src/price_valuation/price_regression.py` |

The UI shows a **Live model** badge for the tabular classifier and states
explicitly that image and price outputs are unavailable. No sample value is
ever presented as inference.

## 1. Python environment

```bash
cd /path/to/DMPROJ
uv venv --python /usr/bin/python3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python \
  --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.15.0+cpu' 'torchvision==0.29.2+cpu'
```

`uv` is available on the target machine. A plain `python3 -m venv .venv` plus
`pip install` works too, but pin the CPU PyTorch index so it does not pull CUDA
wheels.

## 2. Configurable paths

Every experiment script reads its paths from environment variables defined in
`src/paths.py`. Nothing is hardcoded to a teammate's home directory.

| Variable | Default | Purpose |
| --- | --- | --- |
| `DMPROJ_DATA_DIR` | `<repo>/data` | Root for the raw dataset |
| `DMPROJ_CSV_PATH` | `<data>/archive-2/socal2.csv` | Property CSV |
| `DMPROJ_IMAGES_DIR` | `<data>/archive-2/socal2/socal_pics` | Property images |
| `DMPROJ_SPLIT_DIR` | `<data>/splits` | Canonical split JSON |
| `DMPROJ_SPLIT_FILE` | `<split_dir>/split_indices.json` | Split file |
| `DMPROJ_TABULAR_CHECKPOINT` | `<repo>/artifacts/tabular_seed43_best_model.pth` | Tabular classifier |
| `DMPROJ_MULTIMODAL_CHECKPOINT` | unset | Optional real visual checkpoint |
| `DMPROJ_RUNS_DIR` | `<repo>/runs` | New experiment outputs |
| `DMPROJ_OUTPUT_ROOT` | `<runs>/price_valuation` | Price pipeline outputs |
| `DMPROJ_DEMO_MODE` | unset | Force demo-mode badge in the API |

Existing reports in `docs/price_valuation/results/` and
`reports/experiments/` are **never overwritten** by these defaults.

## 3. Run the API

```bash
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Endpoints:

- `GET /api/health` — liveness and demo-mode flag.
- `GET /api/status` — which models are actually available (no filesystem paths).
- `GET /api/model-info` — labelled metrics and documented limitations.
- `POST /api/analyze` — multipart form with `bed`, `bath`, `city_id` and an
  optional `image`. Returns structured JSON with provenance for every field.

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/analyze \
  -F bed=3 -F bath=2 -F city_id=42
```

Uploads are validated (type JPEG/PNG/WebP, 8 MiB limit, decoded with Pillow)
and never written to disk. Invalid inputs return HTTP 422.

City IDs are checked against the checkpoint's train-fitted vocabulary **before**
inference. An unknown city (for example `41`, which is numerically in range but
was absent from training) returns HTTP 422 with
`detail.error = "unsupported_city"`; it is never mapped to the padding index.
The frontend shows this as an explicit red "Unsupported city" warning and does
not display a prediction.

## 4. Run the frontend

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173, proxies /api to :8000
npm run build        # type-check + production bundle in frontend/dist
```

The UI has a hero, an interactive analyzer, a live result panel with animated
probability bars, and a methodology section populated from `/api/model-info`.
It is responsive (tested at 1440×900 and 390×844) and honours
`prefers-reduced-motion`.

## 5. Tests

```bash
.venv/bin/python -m pytest tests/ -q
```

- `tests/test_price_valuation.py` — data contract, leakage guards, metrics,
  synthetic end-to-end pipeline. Sealed-evaluation guards are covered.
- `tests/test_backend.py` — API health, status, validation and real inference.
- `tests/test_visual_scores.py` — visual-score contract, CSV validation, and
  the hard refusal to use the tabular checkpoint as a visual model.

Browser smoke checks (requires `npx playwright install chromium`):

```bash
cd frontend
node e2e/smoke.mjs     # form submission + result + methodology + mobile
node e2e/layout.mjs    # computed styles and responsive layout
node e2e/screenshots.mjs  # 1440x900 and 390x844 UI screenshots + unknown-city check
```

Screenshots are written to `/tmp/opencode/ui_*`.

## 6. Bringing your own data / checkpoints

1. Put the CSV and images under `data/` or set `DMPROJ_CSV_PATH` /
   `DMPROJ_IMAGES_DIR`.
2. Put the canonical split JSON in `data/splits/split_indices.json` or set
   `DMPROJ_SPLIT_FILE`.
3. To enable visual scoring, set `DMPROJ_MULTIMODAL_CHECKPOINT` to a checkpoint
   produced by `src/train_multimodal.py`. Its state dict must contain a
   `visual.*` branch; the adapter in `src/price_valuation/visual_scores.py`
   maps the three output logits to the documented `low/average/high`
   probability contract. A tabular checkpoint is explicitly rejected.
4. To enable live price estimates, run the price pipeline into
   `DMPROJ_OUTPUT_ROOT/price_model/` so `price_models.joblib` exists. Do **not**
   pass `--allow_reevaluation` to `price_evaluate.py`: the sealed test is final.

## 7. Files added or changed for integration

- `src/paths.py` — single source of truth for configurable paths.
- `src/{data_audit,group_split,label_thresholds,oof_contract,__init__}.py` —
  restored from the repository's own history; they were dropped by the merge
  but are required by Member B's code.
- `src/price_valuation/visual_scores.py` — real multimodal adapter and audited
  score import; replaces the obsolete `VisionAgent`-only interface while
  preserving the CSV contract.
- `backend/` — FastAPI service reusing the real checkpoint.
- `frontend/` — React/Vite UI with Framer Motion.
- `tests/test_backend.py`, `tests/test_visual_scores.py` — new safe tests.
