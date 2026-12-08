# Model V2 Baseline Benchmark Summary (Stage 1D)

Untuned baselines fitted on TRAIN and evaluated on VALIDATION only (threshold 0.50 for recall/specificity). The test split is not used in this stage. These numbers are descriptive; final model families are selected in Stage 1F by 5-fold CV ROC-AUC of the tuned candidates.


## cvd_mode_a

| Model | Val ROC-AUC | Val PR-AUC | Val Brier | Val Recall@0.5 | Val Spec@0.5 |
|---|---|---|---|---|---|
| logistic_regression | 0.8175 | 0.3712 | 0.0924 | 0.1020 | 0.9873 |
| logistic_regression_balanced | 0.8170 | 0.3745 | 0.1846 | 0.8163 | 0.6836 |
| random_forest_balanced | 0.7973 | 0.3172 | 0.1097 | 0.2993 | 0.9248 |
| random_forest | 0.7967 | 0.3313 | 0.0958 | 0.0748 | 0.9873 |
| hist_gradient_boosting | 0.7853 | 0.3057 | 0.1010 | 0.1088 | 0.9736 |
| hist_gradient_boosting_balanced | 0.7660 | 0.3141 | 0.1415 | 0.5646 | 0.8086 |

## cvd_mode_b

| Model | Val ROC-AUC | Val PR-AUC | Val Brier | Val Recall@0.5 | Val Spec@0.5 |
|---|---|---|---|---|---|
| logistic_regression_balanced | 0.8325 | 0.4203 | 0.1735 | 0.8231 | 0.7148 |
| logistic_regression | 0.8319 | 0.4181 | 0.0889 | 0.1565 | 0.9873 |
| random_forest_balanced | 0.8269 | 0.3790 | 0.1006 | 0.3265 | 0.9326 |
| random_forest | 0.8190 | 0.3650 | 0.0921 | 0.0884 | 0.9863 |
| hist_gradient_boosting | 0.8125 | 0.3626 | 0.0954 | 0.1633 | 0.9727 |
| hist_gradient_boosting_balanced | 0.8087 | 0.3722 | 0.1198 | 0.5782 | 0.8545 |

## diabetes_mode_a

| Model | Val ROC-AUC | Val PR-AUC | Val Brier | Val Recall@0.5 | Val Spec@0.5 |
|---|---|---|---|---|---|
| hist_gradient_boosting_balanced | 0.8021 | 0.4662 | 0.1463 | 0.5783 | 0.8255 |
| hist_gradient_boosting | 0.7990 | 0.4885 | 0.1273 | 0.2831 | 0.9485 |
| logistic_regression | 0.7945 | 0.4708 | 0.1282 | 0.2108 | 0.9671 |
| logistic_regression_balanced | 0.7931 | 0.4680 | 0.1821 | 0.6928 | 0.7282 |
| random_forest | 0.7911 | 0.4752 | 0.1275 | 0.2169 | 0.9599 |
| random_forest_balanced | 0.7896 | 0.4637 | 0.1388 | 0.4819 | 0.8712 |

## diabetes_mode_b

| Model | Val ROC-AUC | Val PR-AUC | Val Brier | Val Recall@0.5 | Val Spec@0.5 |
|---|---|---|---|---|---|
| random_forest | 0.8498 | 0.5668 | 0.1137 | 0.2711 | 0.9614 |
| hist_gradient_boosting | 0.8493 | 0.5652 | 0.1140 | 0.4277 | 0.9442 |
| logistic_regression | 0.8449 | 0.5557 | 0.1149 | 0.3253 | 0.9557 |
| random_forest_balanced | 0.8447 | 0.5492 | 0.1239 | 0.5241 | 0.8970 |
| logistic_regression_balanced | 0.8425 | 0.5479 | 0.1611 | 0.7892 | 0.7582 |
| hist_gradient_boosting_balanced | 0.8425 | 0.5642 | 0.1238 | 0.6024 | 0.8698 |

## hypertension_mode_a

| Model | Val ROC-AUC | Val PR-AUC | Val Brier | Val Recall@0.5 | Val Spec@0.5 |
|---|---|---|---|---|---|
| logistic_regression_balanced | 0.7739 | 0.6917 | 0.1948 | 0.7755 | 0.6530 |
| logistic_regression | 0.7737 | 0.6921 | 0.1919 | 0.7015 | 0.6961 |
| random_forest_balanced | 0.7595 | 0.6587 | 0.1987 | 0.7806 | 0.6489 |
| random_forest | 0.7588 | 0.6584 | 0.1980 | 0.7372 | 0.6674 |
| hist_gradient_boosting_balanced | 0.7532 | 0.6875 | 0.2039 | 0.7628 | 0.6550 |
| hist_gradient_boosting | 0.7476 | 0.6735 | 0.2048 | 0.6964 | 0.6961 |

## hypertension_mode_b

| Model | Val ROC-AUC | Val PR-AUC | Val Brier | Val Recall@0.5 | Val Spec@0.5 |
|---|---|---|---|---|---|
| logistic_regression | 0.7913 | 0.7245 | 0.1849 | 0.7347 | 0.7290 |
| logistic_regression_balanced | 0.7911 | 0.7241 | 0.1878 | 0.7959 | 0.6550 |
| random_forest | 0.7871 | 0.7182 | 0.1879 | 0.7245 | 0.7043 |
| random_forest_balanced | 0.7860 | 0.7169 | 0.1892 | 0.7628 | 0.6776 |
| hist_gradient_boosting | 0.7807 | 0.7327 | 0.1924 | 0.7143 | 0.7105 |
| hist_gradient_boosting_balanced | 0.7762 | 0.7280 | 0.1963 | 0.7423 | 0.6940 |
