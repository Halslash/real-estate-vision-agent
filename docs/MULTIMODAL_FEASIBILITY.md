# Multimodal (DINOv2) feasibility and runbook

## Local status: blocked, by design

The API uses a real image-only e0 MobileNetV2 checkpoint for visual scoring. It
uses a DINOv2 + metadata checkpoint automatically **only if one is supplied** via
`DMPROJ_MULTIMODAL_CHECKPOINT`. No such checkpoint exists in this repository.

Training one locally is not a responsible use of this machine:

| Requirement | Local state |
| --- | --- |
| GPU / CUDA | None (`torch 2.15.0+cpu`, `torch.version.cuda is None`) |
| `timm` | Not installed; `src/backbones.py` needs it for DINOv2 |
| Pretrained ViT-B/14 weights | Not cached; first run needs a download |
| RAM | ~7.5 GiB total; ViT-B/14 batches risk swap/OOM |
| Dataset / split | Present and env-configurable via `src/paths.py` |

No training job was launched. The sealed test set is never touched by
`src/train_multimodal.py`; it fits train-only label/stat preprocessing and
selects on validation.

## Reproducible GPU run (recommended: Kaggle)

Current repo's frozen multimodal trainer (`src/train_multimodal.py`,
`dinov2_vitb14`, frozen backbone):

```bash
pip install timm
export DMPROJ_CSV_PATH=/path/to/socal2.csv
export DMPROJ_IMAGES_DIR=/path/to/socal_pics
export DMPROJ_SPLIT_DIR=/path/to/split_dir   # split_indices.json + group_manifest.json
export DMPROJ_RUNS_DIR=/path/to/runs
python src/train_multimodal.py \
  --epochs 20 --batch-size 8 --workers 4 --lr 3e-4 --patience 5 --seed 42
```

Expected output: `runs/experiments_v2/multimodal_dinov2_frozen/best_model.pth`,
`history.json`, `validation_results.json`. Point the API at the checkpoint:

```bash
export DMPROJ_MULTIMODAL_CHECKPOINT=/path/to/best_model.pth
```

The loader in `src/price_valuation/visual_scores.py` verifies that the payload
has a `config.architecture` and `visual.*` state keys. Tabular checkpoints are
rejected; e0 image-only scores are never labelled multimodal.

## Authoritative Member A v2 runbook (sibling repo)

`/home/hal/dmpro/DMPROJ/docs/MEMBER_A_V2_KAGGLE_RUNBOOK.md` uses
`src/train_advanced.py` with `configs/experiments_v2.json` (not present in this
handoff). On Kaggle with Internet ON:

```bash
git clone https://github.com/Halslash/real-estate-vision-agent.git /kaggle/working/real-estate-vision-agent
cd /kaggle/working/real-estate-vision-agent
git fetch --all && git checkout --detach <V2_REF>
pip install -q timm
python -m unittest discover -s tests
python src/run_experiment.py --config configs/experiments_v2.json --name b4_dinov2_vits14
# b5_dinov2_vitb14 only if the probe ranks it above ViT-S
```

Rough cost: a frozen ViT-B/14 pass over 10,829 train images on a T4 is
order 2–6 minutes/epoch; 20 epochs is roughly 1–2 GPU hours. CPU-only would be
an order of magnitude slower and is not recommended.
