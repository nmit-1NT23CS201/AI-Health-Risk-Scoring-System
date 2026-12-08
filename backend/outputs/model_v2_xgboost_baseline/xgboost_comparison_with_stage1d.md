# Stage 1E-1 — XGBoost baseline vs Stage 1D (validation only)

Untuned XGBoost fitted on TRAIN, evaluated on VALIDATION. The test split is not used here. No model-family decision is made in this stage.

| Config | Stage 1D best (val ROC) | Val ROC-AUC | Best XGB variant | XGB Val ROC-AUC | XGB Val PR-AUC |
|---|---|---|---|---|---|
| cvd_mode_a | logistic_regression | 0.8175 | xgboost_balanced | 0.7622 | 0.2894 |
| cvd_mode_b | logistic_regression_balanced | 0.8325 | xgboost_default | 0.7982 | 0.3386 |
| diabetes_mode_a | hist_gradient_boosting_balanced | 0.8021 | xgboost_default | 0.7756 | 0.4490 |
| diabetes_mode_b | random_forest | 0.8498 | xgboost_default | 0.8432 | 0.5648 |
| hypertension_mode_a | logistic_regression_balanced | 0.7739 | xgboost_default | 0.7392 | 0.6615 |
| hypertension_mode_b | logistic_regression | 0.7913 | xgboost_balanced | 0.7630 | 0.7145 |
