# Stage 1E-2 — CV hyperparameter optimization (LR / HGB / XGBoost)

- scikit-learn `1.9.0`, XGBoost `3.4.1`, seed 42
- RandomizedSearchCV n_iter=40, StratifiedKFold(5, shuffle, seed 42), scoring ROC-AUC (PR-AUC recorded), refit on the dev pool.
- Tuning pool = TRAIN + VALIDATION splits. The TEST split was not loaded and no test metrics were computed in this stage.
- The final model family per configuration is selected in Stage 1F by the highest mean CV ROC-AUC across Stage 1E-2 and Stage 1E-3 candidates.

Total wall-clock: 871s

| Config | Candidate | CV ROC-AUC | CV PR-AUC | Best params |
|---|---|---|---|---|
| cvd_mode_a | logistic_regression | 0.8133 ± 0.0100 | 0.3617 ± 0.0318 | solver=lbfgs, max_iter=2000, class_weight=balanced, C=0.01 |
| cvd_mode_a | hist_gradient_boosting | 0.8061 ± 0.0094 | 0.3587 ± 0.0287 | min_samples_leaf=50, max_leaf_nodes=15, max_iter=100, learning_rate=0.05, l2_regularization=0.1, class_weight=balanced |
| cvd_mode_a | xgboost | 0.8134 ± 0.0084 | 0.3641 ± 0.0244 | subsample=0.6, scale_pos_weight=1.0, reg_lambda=0.1, n_estimators=500, min_child_weight=5, max_depth=5, learning_rate=0.01, colsample_bytree=0.6 |
| cvd_mode_b | logistic_regression | 0.8267 ± 0.0105 | 0.4017 ± 0.0335 | solver=lbfgs, max_iter=2000, class_weight=balanced, C=0.01 |
| cvd_mode_b | hist_gradient_boosting | 0.8268 ± 0.0076 | 0.3964 ± 0.0154 | min_samples_leaf=50, max_leaf_nodes=15, max_iter=100, learning_rate=0.05, l2_regularization=0.1, class_weight=balanced |
| cvd_mode_b | xgboost | 0.8336 ± 0.0077 | 0.4021 ± 0.0162 | subsample=0.6, scale_pos_weight=1.0, reg_lambda=0.1, n_estimators=500, min_child_weight=5, max_depth=5, learning_rate=0.01, colsample_bytree=0.6 |
| diabetes_mode_a | logistic_regression | 0.8095 ± 0.0183 | 0.4825 ± 0.0442 | solver=liblinear, max_iter=2000, class_weight=balanced, C=50.0 |
| diabetes_mode_a | hist_gradient_boosting | 0.8120 ± 0.0133 | 0.4730 ± 0.0255 | min_samples_leaf=50, max_leaf_nodes=15, max_iter=100, learning_rate=0.05, l2_regularization=0.1, class_weight=balanced |
| diabetes_mode_a | xgboost | 0.8187 ± 0.0130 | 0.4960 ± 0.0328 | subsample=0.6, scale_pos_weight=1.0, reg_lambda=0.1, n_estimators=500, min_child_weight=5, max_depth=5, learning_rate=0.01, colsample_bytree=0.6 |
| diabetes_mode_b | logistic_regression | 0.8431 ± 0.0185 | 0.5526 ± 0.0478 | solver=lbfgs, max_iter=2000, class_weight=balanced, C=0.1 |
| diabetes_mode_b | hist_gradient_boosting | 0.8459 ± 0.0143 | 0.5568 ± 0.0417 | min_samples_leaf=30, max_leaf_nodes=15, max_iter=200, learning_rate=0.05, l2_regularization=10.0, class_weight=None |
| diabetes_mode_b | xgboost | 0.8531 ± 0.0156 | 0.5731 ± 0.0384 | subsample=0.6, scale_pos_weight=1.0, reg_lambda=0.1, n_estimators=500, min_child_weight=5, max_depth=5, learning_rate=0.01, colsample_bytree=0.6 |
| hypertension_mode_a | logistic_regression | 0.7854 ± 0.0170 | 0.7075 ± 0.0236 | solver=liblinear, max_iter=2000, class_weight=balanced, C=0.5 |
| hypertension_mode_a | hist_gradient_boosting | 0.7785 ± 0.0147 | 0.7068 ± 0.0170 | min_samples_leaf=50, max_leaf_nodes=15, max_iter=100, learning_rate=0.05, l2_regularization=0.1, class_weight=balanced |
| hypertension_mode_a | xgboost | 0.7822 ± 0.0148 | 0.7076 ± 0.0166 | subsample=0.7, scale_pos_weight=1.2396, reg_lambda=1.0, n_estimators=100, min_child_weight=1, max_depth=3, learning_rate=0.05, colsample_bytree=0.6 |
| hypertension_mode_b | logistic_regression | 0.7926 ± 0.0151 | 0.7285 ± 0.0216 | solver=lbfgs, max_iter=2000, class_weight=None, C=0.1 |
| hypertension_mode_b | hist_gradient_boosting | 0.7920 ± 0.0120 | 0.7286 ± 0.0201 | min_samples_leaf=50, max_leaf_nodes=15, max_iter=100, learning_rate=0.05, l2_regularization=0.1, class_weight=balanced |
| hypertension_mode_b | xgboost | 0.7959 ± 0.0108 | 0.7337 ± 0.0205 | subsample=0.8, scale_pos_weight=1.0, reg_lambda=5.0, n_estimators=500, min_child_weight=3, max_depth=5, learning_rate=0.01, colsample_bytree=0.7 |
