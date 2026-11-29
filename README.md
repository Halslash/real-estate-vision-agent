# DMPROJ Final Experiment Handoff

Read these first:

1. `docs/FINAL_EXPERIMENT_REPORT.md` — full methodology, experiment comparisons, and final metrics.
2. `docs/GITHUB_INTEGRATION_GUIDE.md` — how to integrate the files safely in GitHub.
3. `docs/SETUP_AND_DEMO.md` — environment, paths, API, frontend, tests and the real-vs-reported boundary.

The archive builder on the user's machine will populate:

- `src/` with relevant Python source files;
- `reports/` with JSON configurations, histories, validation outputs, ensemble/tuning results, and held-out test output;
- `artifacts/` with the selected tabular seed-43 checkpoint if it is within the configured size limit;
- `docs/` with the report and integration guide.

Dataset files and large image-model weights are intentionally excluded.

## Metric distinction

- Final held-out test (seed-43 original argmax model): macro F1 **51.08%**, macro recall **51.14%**.
- Validation-only threshold tuned result: macro F1 **54.61%**, macro recall **54.44%**.

Do not call the tuned validation result a test result.

## Price Valuation — Member B (Oussama Hamdaoui)

The repository also includes Member B's price-valuation contribution:

| Component | Implementation |
|---|---|
| Structural model | `src/price_valuation/structural_rf.py` |
| Visual feature integration | `src/price_valuation/visual_integration.py` |
| Final price regression | `src/price_valuation/price_regression.py` |
| Evaluation | `src/price_valuation/price_evaluate.py` |

The pipeline entry point is `src/price_valuation/run_pipeline.py`.

Documentation, evaluation reports, figures, and the Kaggle notebook are available under:
- `docs/price_valuation/`
- `notebooks/price_valuation_kaggle.ipynb`

The contribution reports a one-time test evaluation with MAE of $119,689 and R² of 0.726. These results are reported by the contribution and still need to be checked against the dependencies and data available in this handoff.

## Runnable demo

- `backend/` — FastAPI API. Reuses the shipped tabular checkpoint for **real** structural classification. Endpoints: `/api/health`, `/api/status`, `/api/model-info`, `/api/analyze`.
- `frontend/` — React + Vite + Framer Motion UI with a live analyzer, documented results and responsive layout.
- `src/paths.py` — all dataset/checkpoint/output paths are environment-configurable; no hardcoded teammate directories.
- `src/price_valuation/visual_scores.py` — documented visual-score contract backed by the new multimodal model's real 3-logit output. No tabular checkpoint is substituted for a visual model.

Image scoring and live price estimation are **disabled** because their checkpoints are not in this handoff; the API and UI say so explicitly. See `docs/SETUP_AND_DEMO.md` to run everything.

