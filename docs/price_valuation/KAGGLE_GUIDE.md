# Price valuation (Oussama Hamdaoui) — Kaggle run guide

Runs the full price-valuation pipeline (Random Forest → CNN integration → Linear
Regression → one-time evaluation) on the real `socal2` data. The ready-made
notebook `notebooks/price_valuation_kaggle.ipynb` contains exactly these cells.

**Kaggle setup:** *Add data* → `nikhilkushwaha2529/real-estate-with-image`;
*Settings* → Internet **on** (for `git clone`). A GPU (T4/P100) makes the CNN
step take about a minute; on CPU it is a few minutes. Total runtime is about
10 minutes, most of it the Random Forest grid search.

## Cell 1 — clone the repository and locate the data

```python
import glob, json, os, subprocess, sys

REPO = "/kaggle/working/real-estate-vision-agent"
URL = "https://github.com/Halslash/real-estate-vision-agent.git"
BRANCH = "main"          # change if the price-valuation code lives on another branch

if not os.path.isdir(os.path.join(REPO, ".git")):
    subprocess.run(["git", "clone", "--branch", BRANCH, URL, REPO], check=True)
os.chdir(REPO); sys.path.insert(0, REPO)
print(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())

# Same files Member A's final e0 run used (recorded in the checkpoint).
CSV = "/kaggle/input/datasets/nikhilkushwaha2529/real-estate-with-image/Real_estatewith_image/archive-2/socal2.csv"
IMG = "/kaggle/input/datasets/nikhilkushwaha2529/real-estate-with-image/Real_estatewith_image/archive-2/socal2/socal_pics"
if not os.path.isfile(CSV):   # mount path differs between Kaggle UIs
    CSV = sorted(glob.glob("/kaggle/input/**/socal2.csv", recursive=True))[0]
if not os.path.isdir(IMG):
    IMG = sorted(glob.glob("/kaggle/input/**/socal_pics", recursive=True))[0]
print(CSV, IMG, sep="\n")
```

## Cell 2 — Member A's property-disjoint split

The CNN scores are only honest for val/test rows of **the exact split e0 was
trained on**. If you have Member A's `split_indices.json` (and
`group_manifest.json`), copy both into `SPLIT_DIR`. Otherwise regenerate
them; `group_split.py` is deterministic (seed 42, address + exact image hash).

```python
SPLIT_DIR = "/kaggle/working/output/leakage_resistant_split"
SPLIT = os.path.join(SPLIT_DIR, "split_indices.json")
if not os.path.isfile(SPLIT):
    subprocess.run([sys.executable, "src/group_split.py", "--csv_path", CSV,
                    "--images_dir", IMG, "--output_dir", SPLIT_DIR, "--seed", "42"], check=True)
counts = {k: len(v) for k, v in json.load(open(SPLIT)).items()}
print(counts)
assert counts == {"train": 10829, "val": 2337, "test": 2308}, "Not Member A's split — stop."
```

Task 2 also checks the split against the **checkpoint's own fingerprint**
(10,829 train rows, per-city train counts for all 399 cities, train median and
p1/p99 of log price-per-sqft). It refuses to score anything if they differ.

## Cell 3 — run Tasks 1 → 4

```python
!python src/price_valuation/run_pipeline.py --csv_path "$CSV" --images_dir "$IMG" --split_file "$SPLIT"
```

Or step by step (same defaults, outputs under `/kaggle/working/output/price_valuation/`):

```python
!python src/price_valuation/structural_rf.py      --csv_path "$CSV" --images_dir "$IMG" --split_file "$SPLIT"   # Task 1
!python src/price_valuation/visual_integration.py --csv_path "$CSV" --images_dir "$IMG" --split_file "$SPLIT"   # Task 2
!python src/price_valuation/price_regression.py                                                                 # Task 3
!python src/price_valuation/price_evaluate.py                                                                   # Task 4 (ONE time)
```

`price_evaluate.py` writes `price_evaluation_gate.json` and **refuses a second
run** on the same test set. Do not delete the gate to "try again". If you
change a model, record it honestly with `--allow_reevaluation`; the gate then
counts the extra look.

## Cell 4 — view the results

```python
from IPython.display import Markdown, Image, display
OUT = "/kaggle/working/output/price_valuation"
display(Markdown(open(f"{OUT}/evaluation/evaluation_report.md", encoding="utf-8").read()))
for f in ["pred_vs_actual", "error_by_price_quintile", "rf_feature_importance", "lr_coefficients", "residuals"]:
    display(Image(f"{OUT}/evaluation/figures/{f}.png"))
```

## Cell 5 — download everything

```python
!cd /kaggle/working/output && zip -qr price_valuation_results.zip price_valuation leakage_resistant_split && ls -la price_valuation_results.zip
```

Download `price_valuation_results.zip` from the notebook's *Output* tab. Its
`evaluation/evaluation_report.md` holds the numbers to paste into
`docs/price_valuation/README.md` §5.

## Outputs

| Path (under `output/price_valuation/`) | Content |
|---|---|
| `structural/structural_metrics.json` | RF CV grid, chosen params, train-CV and validation metrics |
| `structural/feature_importance.csv` | impurity + validation permutation importance |
| `structural/structural_predictions.csv` | RF log-price for every row (train = group-CV OOF) |
| `visual/visual_scores.csv`, `visual_manifest.json` | e0 scores for val/test, fingerprint result, SHA-256s |
| `price_model/price_model_summary.json`, `coefficients.csv` | LR CV comparison, selected variant, coefficients + CIs |
| `evaluation/test_metrics.csv`, `bootstrap_comparison.json` | one-time test metrics and paired bootstrap |
| `evaluation/subgroup_metrics.csv`, `test_predictions.csv` | errors by price quintile / CNN label / city support |
| `evaluation/evaluation_report.md`, `figures/*.png` | report-ready tables and plots |
| `evaluation/price_evaluation_gate.json` | timestamp, input hashes, evaluation count |

## Optional — strict OOF mode

If someone later trains the group-aware fold CNNs from
`docs/MEMBER_A_TECHNICAL_HANDOFF.md` §6 (5 extra GPU trainings), pass their
CSV with `visual_integration.py --oof_csv <oof_visual_scores.csv>` and fit the
regression on train with `price_regression.py --fit_split train_oof`. The
default (fit on validation) needs no extra CNN training and is leakage-free.
