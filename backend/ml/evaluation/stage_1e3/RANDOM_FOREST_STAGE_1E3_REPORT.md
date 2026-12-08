# Stage 1E-3 — CV Random Forest optimization

- scikit-learn `1.9.0`, XGBoost `3.4.1`, seed 42
- RandomizedSearchCV n_iter=40, StratifiedKFold(5, shuffle, seed 42), scoring ROC-AUC (PR-AUC recorded), refit on the dev pool.
- Tuning pool = TRAIN + VALIDATION splits. The TEST split was not loaded and no test metrics were computed in this stage.
- The final model family per configuration is selected in Stage 1F by the highest mean CV ROC-AUC across Stage 1E-2 and Stage 1E-3 candidates.

Total wall-clock: 1372s

| Config | Candidate | CV ROC-AUC | CV PR-AUC | Best params |
|---|---|---|---|---|
| cvd_mode_a | random_forest | 0.8105 ± 0.0087 | 0.3677 ± 0.0285 | n_estimators=500, min_samples_split=5, min_samples_leaf=1, max_features=log2, max_depth=8, class_weight=None |
| cvd_mode_b | random_forest | 0.8302 ± 0.0074 | 0.3952 ± 0.0246 | n_estimators=800, min_samples_split=10, min_samples_leaf=10, max_features=0.5, max_depth=8, class_weight=None |
| diabetes_mode_a | random_forest | 0.8113 ± 0.0131 | 0.4775 ± 0.0356 | n_estimators=800, min_samples_split=5, min_samples_leaf=10, max_features=log2, max_depth=16, class_weight=balanced_subsample |
| diabetes_mode_b | random_forest | 0.8449 ± 0.0117 | 0.5540 ± 0.0281 | n_estimators=500, min_samples_split=10, min_samples_leaf=2, max_features=log2, max_depth=16, class_weight=balanced |
| hypertension_mode_a | random_forest | 0.7794 ± 0.0141 | 0.7046 ± 0.0188 | n_estimators=800, min_samples_split=10, min_samples_leaf=5, max_features=log2, max_depth=8, class_weight=balanced |
| hypertension_mode_b | random_forest | 0.7943 ± 0.0120 | 0.7328 ± 0.0180 | n_estimators=800, min_samples_split=10, min_samples_leaf=10, max_features=0.5, max_depth=8, class_weight=None |
