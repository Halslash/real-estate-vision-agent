# Price valuation — one-time test evaluation

Test rows: **2308** (1853 property groups). Selected final model: **`combined_probs_lr`** (chosen by grouped CV on the fitting rows, before this evaluation).

| Model | MAE | RMSE | R² | MAPE | Median APE | ±10 % | ±20 % | RMSE(log) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train_median` | $263,377 | $372,302 | -0.021 | 44.7% | 29.3% | 19.5% | 36.7% | 0.5026 |
| `rf_structural` | $120,763 | $193,825 | 0.723 | 17.2% | 12.0% | 43.6% | 69.2% | 0.2375 |
| `structural_lr` | $120,767 | $194,071 | 0.722 | 17.2% | 11.9% | 43.7% | 69.3% | 0.2375 |
| `visual_lr` | $263,415 | $375,309 | -0.038 | 43.6% | 30.1% | 17.2% | 35.2% | 0.5016 |
| `combined_lr` | $119,713 | $192,682 | 0.726 | 17.1% | 11.9% | 44.3% | 70.2% | 0.2356 |
| `combined_probs_lr` | $119,689 | $192,969 | 0.726 | 17.0% | 11.8% | 44.2% | 69.9% | 0.2356 |

## Does the CNN help? `combined_probs_lr` vs `structural_lr` (paired group bootstrap)

| Metric | Δ (combined − structural) | 95 % CI | P(combined better) |
|---|---:|---:|---:|
| MAE (USD) | -1,078 | [-2,013, -168.7] | 98.7% |
| MAPE | -0.1611pp | [-0.3017, -0.0225]pp | 99.0% |
| RMSE(log) | -0.001858 | [-0.003042, -0.000651] | 100.0% |

## Final regression coefficients (fitted on the validation partition)

| Term | Coef | 95 % CI | Price change per +0.1 |
|---|---:|---:|---:|
| `intercept` | +0.1557 | [-0.1834, +0.5142] | — |
| `rf_log_price` | +0.9934 | [+0.9669, +1.0169] | — |
| `p_low` | -0.1952 | [-0.3258, -0.0629] | -1.93% |
| `p_high` | -0.0045 | [-0.1266, +0.1231] | -0.04% |

Negative Δ = lower error with the visual feature. Prices are `exp` of log predictions (median-type estimates). The visual score is a market-derived proxy, not a verified physical-condition grade (see `docs/MODEL_CARD.md`).
