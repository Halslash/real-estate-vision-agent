# GitHub Integration Guide for Halim

This guide is intended to be read together with `FINAL_EXPERIMENT_REPORT.md` and the generated handoff ZIP.

## 1. Understand the archive before changing the repository

The handoff archive should contain:

- `src/`: relevant project source and experiment scripts, retaining their relative paths.
- `reports/`: JSON experiment configurations, training histories, validation reports, ensemble results, threshold-tuning results, and the final test report JSON.
- `artifacts/`: the selected tabular seed-43 checkpoint, if it is small enough for ordinary Git hosting.
- `docs/`: this report and this integration guide.
- `HANDOFF_MANIFEST.json`: list of packaged files, sizes, and SHA-256 checksums.

The archive deliberately excludes the original dataset CSV, property images, virtual environment, caches, and large pretrained vision-model weights.

## 2. Recommended repository placement

From the repository root, preserve the archive's `src/`, `reports/`, `artifacts/`, and `docs/` layout. If the repository already has files with the same paths, compare them before replacing anything. Do not overwrite newer work from another teammate without reviewing the diff.

Recommended destinations:

```text
src/                                  # source files from the archive
reports/experiments/dmproj/           # JSON experiment outputs and manifests
artifacts/models/                     # selected tabular checkpoint (if small)
docs/reports/                         # final experiment report
```

The archive may use `reports/` and `artifacts/` directly. If paths are moved into the destinations above, update any paths in the report/README and record the mapping in the PR description.

## 3. Git workflow

Do not commit directly to `main` unless the repository owner has explicitly asked for that. Use a feature branch and inspect every staged file.

Example:

```bash
git status --short
git switch -c docs/dmproj-final-experiment-handoff

# Copy/merge the reviewed archive contents into the repository first.

git diff --check
git status --short

# Stage only reviewed deliverables. Adjust these paths to the repo layout.
git add src reports artifacts docs

git diff --cached --stat
git diff --cached --check
git status --short

git commit -m "Add DMPROJ experiment results and final evaluation"
git push -u origin docs/dmproj-final-experiment-handoff
```

Then open a Pull Request. Include the final test metrics and explain that the 54.61% F1 / 54.44% recall are validation-only tuned scores, while 51.08% F1 / 51.14% recall are the held-out test results for the original argmax seed-43 checkpoint.

## 4. Large-file and data policy

Before staging the checkpoint, check its size:

```bash
ls -lh artifacts/
```

If a model artifact is close to or above GitHub's 100 MB per-file limit, do not force it into normal Git. Use Git LFS or an approved model-artifact store, according to the repository's existing policy. The selected tabular checkpoint is expected to be relatively small, but verify the actual size.

Never add:

- `socal2.csv` or the property image folder;
- `.venv/`, `venv/`, `__pycache__/`, `.pytest_cache/`;
- temporary logs, caches, or unrelated experiment checkpoints;
- large DINOv2 pretrained/fine-tuned checkpoints unless the team explicitly wants them and has an artifact-storage plan.

Check `.gitignore` before staging. Do not remove existing ignore rules just to make a file appear in `git status`.

## 5. Important interpretation notes for the PR

- Target: three market-relative proxy classes (`Low`, `Average`, `High`) derived by the `v2_log_shrunk` procedure with `k=10`.
- Inputs for selected tabular model: bedrooms, bathrooms, city ID.
- `price`, `price_per_sqft`, and `sqft` are excluded from model inputs.
- The grouped split is 10,829 train / 2,337 validation / 2,308 test records.
- Tabular three-seed validation mean: 53.56% macro F1 (sample SD 0.85 percentage points).
- Frozen multimodal three-seed validation mean: 52.37% macro F1 (sample SD 0.79 percentage points).
- Selected seed-43 checkpoint test metrics: 51.08% accuracy, 51.08% macro F1, 51.07% macro precision, 51.14% macro recall.
- Threshold-tuned validation metrics: 54.61% macro F1 and 54.44% macro recall. These are not test results.

## 6. Suggested pull-request summary

> Adds reproducible DMPROJ tabular/multimodal experiment scripts, ablation and multi-seed JSON results, the selected tabular seed-43 checkpoint (subject to artifact-size policy), and a final report. The final held-out test result for the selected seed-43 argmax model is 51.08% macro F1 and 51.14% macro recall on 2,308 records. Validation-only threshold tuning reached 54.61% macro F1 and 54.44% macro recall; these tuned figures are clearly labelled as validation-only and are not presented as test performance.
