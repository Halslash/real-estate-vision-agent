# Final Experiment Report — Real-Estate Proxy Classification

**Prepared for:** Halim  
**Project:** DMPROJ-v2 / DMPROJ  
**Evaluation status:** Final held-out test evaluation completed for the selected tabular seed-43 checkpoint  
**Label version:** `v2_log_shrunk` (shrinkage `k=10`)

## 1. Executive summary

The experiments compared image-only, multimodal, and tabular-only approaches for predicting three market-relative proxy classes (`Low`, `Average`, `High`). The best single tabular model on validation was the seed-43 checkpoint, with validation macro F1 **54.19%**. A validation-only class-bias adjustment raised its validation macro F1 to **54.61%** and macro recall to **54.44%**.

The selected seed-43 tabular checkpoint was evaluated on the held-out test set of 2,308 records **before threshold tuning**. Its official test metrics are:

- **Test accuracy:** 51.08%
- **Test macro F1:** 51.08%
- **Test macro precision:** 51.07%
- **Test macro recall:** 51.14%

The 54.61% F1 / 54.44% recall figures are validation-only tuned figures. They are **not test results** and must not be presented as the final held-out test performance. The tuned class biases have not been evaluated on the test set.

## 2. Dataset and target definition

- Total validated image records: **15,474**.
- Target classes: `Low`, `Average`, and `High`.
- Labels use `v2_log_shrunk`, based on log(price per square foot) relative to a city-level, shrinkage-adjusted reference (shrinkage `k=10`).
- These labels are **market-relative proxy categories**. They do not represent human-assessed property quality, condition, or visual attractiveness.
- The target construction uses price per square foot. `price`, `price_per_sqft`, and `sqft` were excluded from model inputs to avoid directly feeding the target or its defining quantity to the classifier.
- The final tabular inputs were `bed`, `bath`, and city ID (`city_id_raw`).
- Numeric preprocessing and city vocabulary were fitted on training records only and then applied to validation/test records.
- Target statistics were fitted on training records only.

**Interpretation caveat:** Since the label definition is city-relative, city information is naturally predictive. This is a meaningful relationship for this particular proxy target, but it also means the model may learn market/location structure rather than intrinsic property quality.

## 3. Split protocol

The project used its canonical grouped split and group manifest. The grouping strategy was `property_address_plus_exact_hash`.

| Split | Records |
|---|---:|
| Train | 10,829 |
| Validation | 2,337 |
| Test | 2,308 |
| **Total** | **15,474** |

The recorded group-integrity checks found no group overlap between train, validation, and test. The test set was not used for training, preprocessing fitting, model selection, or threshold selection. It was evaluated once for the selected seed-43 tabular checkpoint using the original argmax decision rule.

## 4. Experiments and validation results

### 4.1 Architecture comparison

| Experiment | Validation macro F1 |
|---|---:|
| Image-only DINOv2 (full fine-tuning run) | 47.27% |
| Frozen multimodal, original seed 42 run | 53.20% |
| Fine-tuned multimodal | Did not beat frozen baseline; frozen checkpoint retained |
| Regularized frozen multimodal | 52.38% |
| Tabular-only (bed + bath + city), initial run | 52.59% |

The fine-tuning runs showed a substantial train/validation gap. Fine-tuning the visual backbone did not improve validation performance. Stronger regularization also did not beat the original frozen multimodal baseline.

### 4.2 Feature ablations

| Inputs | Validation macro F1 | Validation accuracy |
|---|---:|---:|
| City only | 43.94% | 44.20% |
| Bedrooms + bathrooms only | 45.38% | 46.04% |
| Bedrooms + bathrooms + city | 52.59% | 52.93% |
| Frozen multimodal | 53.20% | 53.19% |

The joint tabular features performed much better than either city alone or bedrooms/bathrooms alone. The measured improvement from adding images to the full tabular feature set was small in the original single-seed comparison.

### 4.3 Three-seed comparison

Three tabular and three frozen-multimodal runs were performed with seeds 42, 43, and 44, using the same canonical split and validation-selection procedure.

| Seed | Tabular macro F1 | Frozen multimodal macro F1 |
|---:|---:|---:|
| 42 | 52.59% | 53.20% |
| 43 | 54.19% | 52.28% |
| 44 | 53.89% | 51.63% |
| **Mean** | **53.56%** | **52.37%** |
| **Sample standard deviation** | **0.85 pp** | **0.79 pp** |

The tabular mean was higher by about **1.19 percentage points**. With only three seeds, this should be treated as a useful experimental comparison, not as a formal statistical significance claim. It does not prove that images never help; it shows that this current image branch did not provide a consistent gain in these runs.

### 4.4 Three-seed probability ensemble

Averaging class probabilities from the three tabular checkpoints produced these validation results:

- Accuracy: **53.74%**
- Macro F1: **53.56%**
- Macro precision: **53.65%**
- Macro recall: **53.58%**

The ensemble did not outperform the best individual seed-43 model on validation macro F1 (54.19%).

### 4.5 Validation-only class-bias tuning

For the seed-43 tabular model, class-specific biases were applied to log class probabilities and selected using validation data only.

| Metric | Original argmax | Tuned validation |
|---|---:|---:|
| Macro F1 | 54.19% | **54.61%** |
| Macro recall | 54.09% | **54.44%** |
| Accuracy | — | **54.51%** |

Selected additive log-probability biases in class order `[Low, Average, High]` were approximately `[0.00, 0.08, 0.08]`.

This tuning improved the validation score modestly, but because it was selected on validation data after multiple experiments, the tuned validation result is subject to model-selection optimism. **It is not an independent estimate of generalization.** Do not substitute these numbers for the held-out test metrics.

## 5. Final held-out test results

The selected model was the tabular-only seed-43 checkpoint, using inputs `bed`, `bath`, and city ID. The test evaluation used the saved train-fitted target statistics and metadata preprocessing from that checkpoint, and the original argmax prediction rule (not the later validation-tuned class biases).

### Overall metrics

| Metric | Test result |
|---|---:|
| Accuracy | **51.08%** |
| Macro F1 | **51.08%** |
| Macro precision | **51.07%** |
| Macro recall | **51.14%** |
| Test records | **2,308** |

### Per-class performance

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Low | 0.54 | 0.57 | 0.55 | 774 |
| Average | 0.44 | 0.43 | 0.44 | 785 |
| High | 0.55 | 0.53 | 0.54 | 749 |

### Confusion matrix

Rows are true labels and columns are predicted labels, in order `Low`, `Average`, `High`:

```text
[[443 231 100]
 [222 338 225]
 [160 191 398]]
```

`Average` was the most difficult class, with test F1 of approximately 44%.

## 6. Recommended model artifact

The selected validation model checkpoint is:

`experiments_v2/multiseed/tabular/seed_43/best_model.pth`

The final held-out test result is:

`experiments_v2/multiseed/tabular/seed_43/final_test_results.json`

The threshold-tuning result is:

`experiments_v2/multiseed/tabular/threshold_tuning_validation.json`

The checkpoint includes the model state, model configuration, train-fitted metadata preprocessing, and train-fitted target statistics. Keep those together when using the checkpoint for inference.

## 7. Limitations and reporting guidance

1. The final held-out test macro F1 is **51.08%**, not 54.19% or 54.61%.
2. The 54.61% macro F1 and 54.44% macro recall are tuned **validation** metrics only. The tuned biases have not been evaluated on test.
3. The project target is a city-relative price-per-square-foot proxy, not a direct measure of property quality.
4. The `Average` class is substantially harder than `Low` and `High`.
5. Three seeds provide a limited estimate of run-to-run variation; do not claim statistical significance from this comparison.
6. The current results do not support claiming 55% test F1 or recall.
7. Do not include the original real-estate CSV, image dataset, virtual environment, or large pretrained DINOv2 weights in a normal Git commit.

## 8. Conclusion

For this target definition and the tested grouped split, the tabular model using bedrooms, bathrooms, and city ID was the most reliable candidate. It outperformed the current frozen multimodal approach on the three-seed mean validation comparison and is substantially cheaper to run. The selected seed-43 checkpoint achieved **51.08% macro F1 and 51.14% macro recall on the held-out test set**. A validation-only class-bias adjustment reached 54.61% macro F1 and 54.44% macro recall, but those tuned figures must remain labelled as validation results unless evaluated under a separately documented final protocol.
