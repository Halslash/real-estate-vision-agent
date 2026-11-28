# DMPROJ Final Experiment Handoff

Read these first:

1. `docs/FINAL_EXPERIMENT_REPORT.md` — full methodology, experiment comparisons, and final metrics.
2. `docs/GITHUB_INTEGRATION_GUIDE.md` — how to integrate the files safely in GitHub.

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
