# Price valuation — structural model, CNN integration and final price estimate

**Author: Oussama Hamdaoui**

**Projet 10: Évaluation Immobilière Multi-Modale (PropTech).** Oussama Hamdaoui's part
of the pipeline. Member A delivered a CNN that turns an exterior photo into a
visual-condition score (`docs/MEMBER_A_TECHNICAL_HANDOFF.md`). This part turns
that score and the house's structural attributes into a market-price
estimate, and measures how accurate it is.

| Task | Script | What it does |
|---|---|---|
| 1. Random Forest | `src/price_valuation/structural_rf.py` | models price from structure: surface, bedrooms, bathrooms, location |
| 2. CNN integration | `src/price_valuation/visual_integration.py` | scores each house photo with Member A's e0 CNN and joins the score to the structural data |
| 3. Linear Regression | `src/price_valuation/price_regression.py` | final price = linear blend of the RF structural estimate and the visual features |
| 4. Evaluation | `src/price_valuation/price_evaluate.py` | one-time test evaluation, baselines, paired bootstrap, subgroup errors, figures |

Shared, torch-free modules: `src/price_valuation/data.py` (loading, split checks),
`src/price_valuation/features.py` (feature engineering) and `src/price_valuation/metrics.py`
(metrics and bootstrap). `src/price_valuation/run_pipeline.py` runs all four tasks.

```
                    ┌──────────────── structural columns (bed, bath, sqft, city) ───────────────┐
 socal2.csv ────────┤                                                                             │
                    └─► Task 1: RandomForest  ──► rf_log_price ─┐                                 │
 exterior photo ───► Member A e0 CNN (VisionAgent) ──► condition_score, p_low, p_average, p_high │
                         Task 2: integration on image_id ───────┤                                 │
                                                                ▼                                 │
                                          Task 3: LinearRegression ──► log(price) ──► price (USD) │
                                          Task 4: one-time test evaluation ◄──────────────────────┘
```

## 1. Data and split

* Data: `socal2.csv` (Southern California listings: `image_id, street, citi,
  n_citi, bed, bath, sqft, price`) with one exterior photo per listing.
* Rows are kept under **exactly Member A's validity rules**: positive price and
  sqft, first occurrence of an id, image file present. This gives 15,474 rows,
  so the ids line up with Member A's split.
* Split: **Member A's property-disjoint split** (`src/group_split.py`, seed 42,
  address + exact image hash): **10,829 train / 2,337 validation / 2,308
  test**. `assign_split` fails closed on overlap, missing coverage or an address
  that crosses partitions.
* Target: `log(price)`. Prices are skewed, and in log space an error of 0.10 is
  about 10 % of the price, whatever the price level.

**Why reuse Member A's split instead of a new one?** The e0 CNN was trained on
Member A's train partition only. Its scores are therefore **genuinely
out-of-sample on that split's validation and test rows**, and in-sample (and
over-confident) on its train rows. Reusing the split lets us use e0 honestly
without retraining 6 CNNs (handoff §6). Reusing Member A's test partition is
legitimate: Member A only ever evaluated *classification* F1 on it, once, and
no price model was ever tuned on it.

## 2. Task 1 — Random Forest on structural characteristics

Features (`src/price_valuation/features.py`):

| Feature | Meaning |
|---|---|
| `bed`, `bath`, `sqft` | raw attributes (missing bed/bath → train median) |
| `sqft_per_bed`, `bath_per_bed`, `rooms` | layout |
| `city_log_pps` | location premium: shrunken city mean of log(price/sqft) |
| `city_log_price` | shrunken city mean of log(price) |
| `city_log_count` | log(1 + train listings in the city): market depth / reliability |

**Location is the leakage hot spot**, because it is built from prices. Two
safeguards apply:

1. city statistics are fitted on **train only**. Validation and test rows look
   them up, and an unseen city gets the global train value;
2. train rows receive **cross-fitted** (out-of-fold, group-aware) city
   statistics, so a house's own price, or a duplicate listing of the same
   address, never enters its own location feature. Shrinkage (k = 10) pulls
   small cities toward the global mean, as Member A does for its city medians.

`n_citi` is deliberately **not** used: it is an arbitrary integer code, and a
tree would split on its meaningless ordering.

Model: `RandomForestRegressor` (300 trees). `max_features` ∈ {0.33, 0.6, 1.0}
× `min_samples_leaf` ∈ {1, 3, 5, 10, 20} are tuned by **group-aware 5-fold CV
on train** (folds = Member A's property groups). Features are rebuilt inside
every fold. The best setting is refitted on all train rows. The script reports
validation metrics and permutation importance. Test predictions are written
but **not scored**.

## 3. Task 2 — CNN integration

`visual_integration.py` loads the tracked e0 checkpoint
(SHA-256 `9ffd1952…d7cd4b`) through Member A's public `VisionAgent` API and
scores **validation and test images only**. Each row keeps the full contract:
`condition_score`, `p_low`, `p_average`, `p_high`, `label`, `confidence`, plus
the checkpoint path and SHA-256. Rows are validated by Member A's
`oof_contract.make_oof_row`.

Leakage guards:

* **Checkpoint fingerprint check.** Before scoring anything, the train
  partition is compared with the statistics frozen inside the checkpoint:
  10,829 train records, per-city train counts for all 399 cities, and the
  train median and p1/p99 of log(price/sqft). Any mismatch means the split is
  not the one e0 was trained on, and the script refuses to run.
* **Train rows are never scored with e0** (`score_heldout` raises on train
  rows).
* Optional `--oof_csv` accepts group-aware OOF scores for train rows if they
  are ever produced. It rejects files that contain val/test ids, that do not
  cover the full train partition, or that were scored with the final
  checkpoint.

## 4. Task 3 — Linear Regression (final market price)

The final estimator is a **stacked linear model**. Its inputs are the Random
Forest's structural estimate and Member A's visual features:

| Variant | Features | Role |
|---|---|---|
| `structural_lr` | `rf_log_price` | ablation: structure only, same fitting rows |
| `visual_lr` | `condition_score` | ablation: image only |
| `combined_lr` | `rf_log_price`, `condition_score` | candidate final model |
| `combined_probs_lr` | `rf_log_price`, `p_low`, `p_high` | candidate final model |

* **Fitted on the validation partition** (stacking/blending). There, both
  inputs are out-of-sample: the RF never saw these houses, and neither did the
  CNN. Fitting on train would mix out-of-fold RF predictions with in-sample
  CNN scores, so the regression would over-trust the image.
* `condition_score = 0.5 + 0.5·(p_high − p_low)` is an exact linear function
  of the probabilities, so it never appears in the same model as them
  (perfect collinearity). `p_average` is left out because p_low + p_average +
  p_high = 1.
* The final model is chosen between the two combined variants by **group-aware
  5-fold CV on the validation rows**, before the test set is opened.
* Coefficients come with **95 % group-bootstrap confidence intervals**. The
  visual coefficient converts to "price change for +0.1 condition score" via
  `exp(0.1·b) − 1`.

## 5. Task 4 — Evaluation (results)

`price_evaluate.py` scores every model on the **2,308 test houses, once**, and
writes `price_evaluation_gate.json` with a timestamp, input hashes and an
evaluation counter. A second run is refused unless explicitly recorded.

Metrics: MAE, RMSE and R² in dollars; MAPE; median absolute % error; share of
homes within ±10 % and ±20 % of the listed price; RMSE and R² of log(price).
Baselines: train-median price, the raw RF, and each ablation. **The CNN's
added value** is tested with a paired, property-group bootstrap (2,000
resamples) of the selected combined model against `structural_lr`: same test
rows, same fitting set, only the visual feature differs. Errors are also
broken down by price quintile, CNN label and city support.

### Run provenance

* Real data: the Kaggle dataset `nikhilkushwaha2529/real-estate-with-image`
  (`archive-2/socal2.csv` + `socal2/socal_pics`), downloaded with the Kaggle
  API. All 15,474 rows are valid and 0 are skipped.
* The run used the same code as the notebook (`src/price_valuation/run_pipeline.py`), on a
  local Windows CPU (Python 3.10, scikit-learn 1.7.2, CPU PyTorch) rather
  than in a Kaggle session.
* Split regenerated with `src/group_split.py --seed 42`: exactly **10,829 /
  2,337 / 2,308**, SHA-256 `c98d56a1…aba5e1`. The **checkpoint fingerprint
  check passed**: train = e0's training data (10,829 rows, 399 cities,
  identical medians and percentiles).
* The test set was evaluated **once** (`price_evaluation_gate.json`:
  evaluation_count = 1, status completed).
* All artifacts are in `docs/price_valuation/results/` (metrics JSON/CSV,
  coefficients, subgroup errors, figures, gate).

### Task 1 — Random Forest (structural only)

* Grouped CV picked `max_features = 0.6`, `min_samples_leaf = 10`. Train
  CV RMSE(log) was **0.2603 ± 0.0054** across 15 settings, which ranged from
  0.260 to 0.269.
* Validation: MAE **$124,010**, MAPE **17.5 %**, R² **0.731**, RMSE(log)
  **0.2448**.
* Permutation importance (increase in validation RMSE(log) when a feature is
  shuffled): `sqft` 0.173, `city_log_pps` 0.120, `city_log_price` 0.106,
  `city_log_count` 0.018. Every other feature is below 0.01. **Surface area
  and location drive price**; once sqft is known, bedroom and bathroom
  counts add almost nothing.

### Task 3 — Linear Regression (fitted on 2,337 validation rows)

| Variant | Grouped-CV RMSE(log) | CV MAPE |
|---|---:|---:|
| `structural_lr` | 0.2448 ± 0.0138 | 17.5 % |
| `visual_lr` | 0.5111 ± 0.0214 | 44.0 % |
| `combined_lr` | 0.2434 ± 0.0145 | 17.5 % |
| **`combined_probs_lr` (selected)** | **0.2432 ± 0.0146** | **17.4 %** |

Final model, with 95 % group-bootstrap CIs:

`log(price) = 0.156 + 0.993·rf_log_price − 0.195·p_low − 0.005·p_high`

* The RF coefficient is **0.993** [0.967, 1.017]: the Random Forest is already
  well calibrated, and the regression keeps it almost unchanged.
* `p_low` is **−0.195** [−0.326, −0.063]: each +0.1 of probability that the
  photo looks "low" lowers the estimate by **1.9 %** at equal structure and
  location. The CI excludes 0.
* `p_high` is −0.005 [−0.127, +0.123]: no detectable premium beyond what
  structure and location already explain.

### Task 4 — one-time test evaluation (2,308 houses, 1,853 property groups)

| Model | MAE | RMSE | R² | MAPE | Median APE | ±10 % | ±20 % | RMSE(log) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train_median` | $263,377 | $372,302 | −0.021 | 44.7 % | 29.3 % | 19.5 % | 36.7 % | 0.5026 |
| `rf_structural` | $120,763 | $193,825 | 0.723 | 17.2 % | 12.0 % | 43.6 % | 69.2 % | 0.2375 |
| `structural_lr` | $120,767 | $194,071 | 0.722 | 17.2 % | 11.9 % | 43.7 % | 69.3 % | 0.2375 |
| `visual_lr` | $263,415 | $375,309 | −0.038 | 43.6 % | 30.1 % | 17.2 % | 35.2 % | 0.5016 |
| `combined_lr` | $119,713 | $192,682 | 0.726 | 17.1 % | 11.9 % | 44.3 % | 70.2 % | 0.2356 |
| **`combined_probs_lr` (final)** | **$119,689** | **$192,969** | **0.726** | **17.0 %** | **11.8 %** | **44.2 %** | **69.9 %** | **0.2356** |

R²(log) of the final model is 0.779.

| CNN added value (final − `structural_lr`, paired group bootstrap, 2,000 draws) | Δ | 95 % CI | P(final better) |
|---|---:|---:|---:|
| MAE (USD) | −$1,078 | [−$2,013, −$169] | 98.7 % |
| MAPE | −0.16 pp | [−0.30, −0.02] pp | 99.0 % |
| RMSE(log) | −0.0019 | [−0.0030, −0.0007] | 100 % |

![Predicted vs actual price on the test set](results/figures/pred_vs_actual.png)

![Median % error by price quintile](results/figures/error_by_price_quintile.png)

![Random Forest permutation importance](results/figures/rf_feature_importance.png)

Errors by subgroup (median absolute % error, `structural_lr` → final):

| Subgroup | structural | final |
|---|---:|---:|
| Price Q1 (cheapest) | 13.1 % | 12.9 % |
| Price Q2 | 11.1 % | 10.9 % |
| Price Q3 | 9.7 % | 9.2 % |
| Price Q4 | 10.4 % | 9.8 % |
| Price Q5 (most expensive) | 17.5 % | 17.9 % |
| CNN label "low" | 11.9 % | 10.9 % |
| CNN label "average" | 10.9 % | 11.3 % |
| CNN label "high" | 12.5 % | 13.2 % |
| Cities with < 10 train listings | 16.2 % | 17.5 % |
| Cities with 50–199 train listings | 11.0 % | 11.0 % |

### Findings

1. **The final price estimator is accurate to about 12 % for a typical
   house.** It has a median error of 11.8 % and R² of 0.73 in dollars. 70 % of
   test homes are within ±20 % of their listed price and 44 % within ±10 %.
   That is far better than the median-price baseline (29 % median error).
2. **Structure and location carry almost all of the signal.** The structural
   Random Forest alone reaches 12.0 % median error.
3. **The CNN adds a small but statistically significant improvement.** Adding
   Member A's visual probabilities lowers test MAE by about $1,080 (≈0.9 %),
   and every bootstrap CI excludes zero. The gain comes from the **"low"**
   signal: houses that look low-end are priced about 2 % lower per +0.1
   P(low). The help is concentrated in mid-range homes (Q2–Q4) and in houses
   the CNN labels "low".
4. **The image alone cannot price a house** (`visual_lr` ≈ the median
   baseline). This is expected: Member A's label is price-per-sqft *relative
   to the city*, so it carries no information about size or location by
   design. Its value is as a **correction on top of** the structural model,
   which is exactly how the pipeline uses it.
5. **The hardest cases** are the most expensive homes (Q5, ≈18 % median
   error) and cities with few training listings (16–18 %). The visual feature
   does not help there; luxury prices depend on attributes (lot, view, finish)
   that neither the CSV nor a single exterior photo captures.

## 6. Limitations

* The visual score is a **market-derived proxy** (Member A's label is a
  price-per-sqft tertile), not a verified physical-condition grade. Its
  coefficient is a statistical association, not a causal "renovation premium".
* One photo per house; listing prices, not transaction prices; a single
  region (Southern California) and period. The model should not be expected
  to transfer elsewhere.
* The final regression is fitted on 2,337 validation rows. That is plenty for
  2–3 coefficients, but it is fewer rows than the RF saw.
* Prices are `exp(log prediction)`, a median-type estimate, with no smearing
  correction. Mean dollar errors may therefore be slightly biased low.
* Perceptual near-duplicate photos at *different* addresses are not grouped
  (inherited from Member A's split; see `docs/MEMBER_A_LEAKAGE_RESISTANT_SPLIT.md`).
* `confidence` is a max probability, not calibrated, and it is not used as a
  feature.
* Member A selected the e0 epoch by validation macro-F1, so the validation
  images were not completely untouched by the CNN's model selection. The
  regression is fitted on those validation scores, so the `condition_score`
  coefficient and its CI may be slightly optimistic. The **test** evaluation is
  unaffected: test was used neither for e0's selection nor for this pipeline's.

## 7. Reproduction and tests

* Kaggle: `docs/price_valuation/KAGGLE_GUIDE.md` or `notebooks/price_valuation_kaggle.ipynb`.
* Local tests: `python -m unittest tests.test_price_valuation -v` (18 tests). They
  use a synthetic socal2-like dataset with a planted visual signal and cover:
  split fail-closed checks, cross-fitted location features, the checkpoint
  fingerprint, refusal to score train rows with e0, OOF-file validation,
  metrics, the paired bootstrap, the full four-task pipeline including the
  test-set gate, and real e0 inference through `VisionAgent` (skipped without
  torch).
* The RF grid at full data size (≈10.8 k train rows) takes ≈4–5 min on a
  laptop CPU.
