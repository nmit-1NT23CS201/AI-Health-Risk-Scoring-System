# ML Pipeline and Evaluation (V2)

> The V2 ML research pipeline is **frozen** between deliberate, documented re-runs. The current artifacts come from the
> 2026-12 re-run that fixed the audit findings listed in §7. Do not modify scripts, models or results without explicit instruction.

## 1. Training and model selection

All stages read the frozen split files and use `random_state=42`. Shared helpers (paths anchored to the repo root,
leakage guard, split-aware loading with a test-set quarantine) live in `backend/ml/scripts/pipeline_common.py`.

| Stage | Script | What happens | Uses test split? |
|---|---|---|---|
| 1D | `benchmark_models.py` | Creates split files (refuses to overwrite unless `--regenerate-splits`). Untuned LR / RF / HGB (default + balanced) fit on train, reported on validation. Descriptive only. | No |
| 1E-1 | `benchmark_xgboost.py` | Untuned XGBoost (default + balanced) fit on train, reported on validation. Descriptive only. | No |
| 1E-2 | `optimize_models.py` | `RandomizedSearchCV(n_iter=40, scoring ROC-AUC, PR-AUC recorded)`, `StratifiedKFold(5, shuffle, 42)` on the **tuning pool = train + validation** for **LR, HGB and XGBoost in every configuration**. | No |
| 1E-3 | `optimize_random_forest.py` | Same design for Random Forest (incl. `balanced` / `balanced_subsample`) in every configuration. | No |
| 1F | `calibrate_and_optimize_thresholds.py` | Family selection by CV, refit on train, sigmoid calibration on validation, threshold on validation, then the single test evaluation. | Once, at the end |

**Family selection rule (Stage 1F):** per configuration, the candidate with the highest mean 5-fold CV ROC-AUC across
the four tuned families (ties: CV PR-AUC). Test metrics are never consulted. Search budgets were not reduced
(1E-2 took 871 s, 1E-3 1,372 s).

**Hyperparameters were tuned on train + validation, not on train alone.** The selected configuration is refitted on
train only; the calibrator and threshold use validation, which was therefore also part of the tuning CV pool. This is a
mild optimism risk for validation-based quantities only; the test split was used for nothing but the final evaluation.

### CV results and final selections

| Configuration | LR | HGB | XGBoost | RF | Selected |
|---|---:|---:|---:|---:|---|
| CVD A | 0.8133 | 0.8061 | **0.8134** | 0.8105 | XGBoost |
| CVD B | 0.8267 | 0.8268 | **0.8336** | 0.8302 | XGBoost |
| Diabetes A | 0.8095 | 0.8120 | **0.8187** | 0.8113 | XGBoost |
| Diabetes B | 0.8431 | 0.8459 | **0.8531** | 0.8449 | XGBoost |
| Hypertension A | **0.7854** | 0.7785 | 0.7822 | 0.7794 | Logistic Regression |
| Hypertension B | 0.7926 | 0.7920 | **0.7959** | 0.7943 | XGBoost |

(mean 5-fold CV ROC-AUC on train + validation). Note CVD A: XGBoost beat LR by 0.0001, far inside CV noise (sd ≈ 0.01);
the rule is applied mechanically. Selected hyperparameters: CVD A/B and Diabetes A/B XGBoost `n_estimators=500,
max_depth=5, learning_rate=0.01, subsample=0.6, colsample_bytree=0.6, min_child_weight=5, reg_lambda=0.1,
scale_pos_weight=1`; Hypertension B XGBoost `n_estimators=500, max_depth=5, learning_rate=0.01, subsample=0.8,
colsample_bytree=0.7, min_child_weight=3, reg_lambda=5`; Hypertension A `median imputer → StandardScaler →
LogisticRegression(C=0.5, liblinear, class_weight="balanced")`. Full details: `model_selection` in each
`stage_1f_results.json` record, `stage_1e2_results.json`, `random_forest_optimization_results.json`.

## 2. Calibration and thresholds (Stage 1F)

1. Selected configuration cloned and refitted on the training split only.
2. **Calibrator comparison uses the shipped calibrator.** For each of 5 stratified folds of the validation split:
   `CalibratedClassifierCV(FrozenEstimator(base), method=m).fit(X_val[tr], y_val[tr]).predict_proba(X_val[te])`, for
   `m ∈ {sigmoid, isotonic}`; raw base probabilities are reported for reference. (Previously the OOF "sigmoid" was a
   logistic regression on logit(p), which is not what `CalibratedClassifierCV` does for tree models — it Platt-scales
   the raw probability — so thresholds were chosen on probabilities the shipped model never produces.)
3. **Sigmoid ships for all six** (API contract). Isotonic would be preferred only if it beat sigmoid by > 0.001 Brier
   **and** > 0.005 ECE on OOF validation — this did not happen for any configuration.
4. Threshold sweep 0.05–0.95 (step 0.01) on the **sigmoid OOF** validation probabilities: among thresholds with
   sensitivity ≥ 0.65 and specificity ≥ 0.65, maximise Youden's J (ties: F2, F1); fallback max Youden's J.
5. Deployment calibrator: `CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid").fit(X_val, y_val)`; contract
   checks (1 calibrated classifier, `classes_ == [0, 1]`, `feature_names_in_ == features`, accepts an all-NaN row).
6. **Reproduction check:** the shipped model's (in-sample) validation sensitivity/specificity at the locked threshold must
   be within ±0.05 of the OOF values. Passed for all six (max deviation 0.007).
7. Saved with joblib only; SHA-256 written to `artifact_sha256`.
8. Only after all six artifacts are saved is the test split loaded; each model is evaluated once.

| Configuration | Model | t | OOF val sens / spec | Shipped-model val sens / spec | OOF val Brier: raw / sigmoid / isotonic |
|---|---|---:|---|---|---|
| CVD A | XGBoost | **0.09** | 0.823 / 0.674 | 0.830 / 0.681 | 0.0937 / 0.0968 / 0.0962 |
| CVD B | XGBoost | **0.10** | 0.796 / 0.760 | 0.796 / 0.761 | 0.0885 / 0.0914 / 0.0918 |
| Diabetes A | XGBoost | **0.18** | 0.699 / 0.755 | 0.699 / 0.754 | 0.1230 / 0.1253 / 0.1266 |
| Diabetes B | XGBoost | **0.21** | 0.741 / 0.846 | 0.735 / 0.848 | 0.1098 / 0.1117 / 0.1119 |
| Hypertension A | Logistic Regression | **0.44** | 0.763 / 0.663 | 0.768 / 0.663 | 0.1948 / 0.1921 / 0.1946 |
| Hypertension B | XGBoost | **0.46** | 0.747 / 0.700 | 0.747 / 0.700 | 0.1842 / 0.1843 / 0.1872 |

Observation: for the XGBoost models the raw probabilities are already as well calibrated as (or slightly better than)
the sigmoid-calibrated ones on OOF validation; sigmoid is shipped to satisfy the API contract and for a uniform artifact type.

## 3. Final test performance (single pass)

Source of truth: `backend/ml/evaluation/stage_1f/stage_1f_results.json` (also `stage_1f_comparison.csv` and the
generated `STAGE_1F_CALIBRATION_THRESHOLD_REPORT.md`). Binary metrics at the locked threshold.

| Configuration | n train/val/test | ROC-AUC | PR-AUC | Brier | ECE | Sens | Spec | PPV | NPV | F1 | Bal. Acc. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CVD A | 5,464 / 1,171 / 1,172 | 0.8153 | 0.3939 | 0.0932 | 0.0281 | 0.7838 | 0.6846 | 0.2642 | 0.9563 | 0.3952 | 0.7342 |
| CVD B | 5,464 / 1,171 / 1,172 | 0.8285 | 0.4447 | 0.0894 | 0.0277 | 0.7432 | 0.7500 | 0.3005 | 0.9529 | 0.4280 | 0.7466 |
| Diabetes A | 4,038 / 865 / 866 | 0.8004 | 0.4186 | 0.1344 | 0.0711 | 0.6747 | 0.7714 | 0.4118 | 0.9091 | 0.5114 | 0.7231 |
| Diabetes B | 4,038 / 865 / 866 | 0.8385 | 0.5242 | 0.1236 | 0.0549 | 0.6145 | 0.8586 | 0.5075 | 0.9038 | 0.5559 | 0.7365 |
| Hypertension A | 4,104 / 879 / 880 | 0.7741 | 0.6991 | 0.1925 | 0.0425 | 0.7379 | 0.6899 | 0.6576 | 0.7654 | 0.6954 | 0.7139 |
| Hypertension B | 4,104 / 879 / 880 | 0.7887 | 0.7216 | 0.1869 | 0.0321 | 0.7074 | 0.7207 | 0.6715 | 0.7532 | 0.6890 | 0.7141 |

Test prevalence: CVD 12.6%, diabetes 19.2%, hypertension 44.7%. Diabetes and hypertension numbers are **not directly
comparable** with the previous run: the cohorts changed (lab-/BP-measured participants only) and prevalence rose.

### Mode A vs Mode B

- Mode B improves ROC-AUC (+0.013 CVD, +0.038 Diabetes, +0.015 Hypertension) and PR-AUC for all three diseases.
- Operating points differ: Diabetes B trades sensitivity (0.675 → 0.615, below the 0.65 validation target on test) for
  specificity (0.771 → 0.859) and precision; CVD B lowers sensitivity slightly (0.784 → 0.743) but raises specificity.
- Diabetes A has the weakest test calibration (ECE 0.071; overall mean predicted 0.182 vs observed 0.192, so the
  error is bin-level rather than a global shift; validation OOF ECE was 0.038).
- Low precision for CVD (0.26–0.30) reflects low prevalence, with high NPV (0.95).

### Previous vs current (for traceability)

| Configuration | Previous model / t / test ROC-AUC | Current model / t / test ROC-AUC |
|---|---|---|
| CVD A | Optimized RF / 0.13 / 0.8137 | XGBoost / 0.09 / 0.8153 |
| CVD B | Optimized RF / 0.15 / 0.8218 | XGBoost / 0.10 / 0.8285 |
| Diabetes A | HGB / 0.15 / 0.7957 | XGBoost / 0.18 / 0.8004 |
| Diabetes B | XGBoost / 0.17 / 0.8162 | XGBoost / 0.21 / 0.8385 |
| Hypertension A | LR / 0.41 / 0.7662 | LR / 0.44 / 0.7741 |
| Hypertension B | Optimized RF / 0.52 / 0.7731 | XGBoost / 0.46 / 0.7887 |

## 4. Limitations

1. **Research prototype** on US cross-sectional data (NHANES 2021–2023); not clinically validated; no external validation.
2. **Prevalent, not incident, outcomes.** CVD is a self-reported history of CHF/CHD/angina/MI/stroke.
3. **CVD Mode B — inverted lipid associations (treatment confounding).** Participants with a CVD history are frequently
   on lipid-lowering therapy (statins), so in this cross-sectional sample they have *lower* cholesterol (mean total
   cholesterol 167 mg/dL with CVD vs 191 mg/dL without). The model learns this: in CVD B, SHAP values for
   `total_cholesterol` and `ldl_cholesterol` fall as the value rises (Spearman ρ(value, SHAP) = −0.89 / −0.88) and those
   for `hdl_cholesterol` rise with HDL (ρ = +0.86); total cholesterol is the 2nd most important CVD B feature. These
   associations are the reverse of the causal risk direction and must not be interpreted clinically (e.g. "high
   cholesterol lowered your risk"). Medication use (BPQ101D) is deliberately excluded as a treatment proxy, so the
   confounding cannot be adjusted for in the current feature set. No feature change was made.
4. **Cohort restriction:** diabetes models are trained on participants with HbA1c/fasting glucose measured, hypertension
   models on participants with a BP reading (see [data-and-features.md](data-and-features.md) §4).
5. **Survey weights are not used**; metrics are unweighted sample estimates.
6. **Validation reuse:** validation data were part of the hyperparameter CV pool before being used for calibration and
   threshold selection (§1).

## 5. Stage 1G audits

`shap_global_values.{csv,json}` and `figures/fig3_global_shap_feature_importance.*` were regenerated for the current
models by `shap_compute.py` / `shap_plot_figure3.py`. The hand-written audit reports in
`backend/ml/evaluation/stage_1g/` (`STAGE_1G_INTEGRITY_AUDIT.md`, `STAGE_1G_PERFORMANCE_ANALYSIS.md`,
`STAGE_1G_SHAP_ANALYSIS.md`, `STAGE_1G-4_FINAL_RESEARCH_READINESS_AUDIT.md`), their JSON companions and the other
figures describe the **previous run** and carry a SUPERSEDED banner; they were not re-performed. In particular, their
"test evaluated exactly once" statements were false for the previous run (test metrics informed cross-stage family
choices); this is fixed in the current pipeline.

## 6. Model artifacts and inference rules

| Artifact (`backend/ml/evaluation/stage_1f/`) | Purpose |
|---|---|
| `models/{cvd,diabetes,hypertension}_mode_{a,b}_calibrated.joblib` | **Final calibrated estimators** (no `.pkl` duplicates any more) |
| `stage_1f_results.json` | Ordered `features`, threshold, calibration, metrics, `model_selection`, `artifact_sha256` |
| `stage_1f_comparison.csv`, `STAGE_1F_CALIBRATION_THRESHOLD_REPORT.md` | Generated summaries |
| `calibration/*_calibration_data.csv`, `thresholds/*_threshold_sweep.csv` | Supporting evidence |

Stage 1E `*_optimized.joblib` files and `backend/outputs/model_v2_*` are intermediate, not for serving.
`artifact_paths` in the results JSON are backend-relative with forward slashes.

**Inference (implemented in `backend/api/v2/`):**

1. Startup loads the six artifacts plus `features`, thresholds and offline metrics from `stage_1f_results.json`;
   each file's SHA-256 must match `artifact_sha256` before it is unpickled.
2. Inputs are validated and encoded with the harmonizer-equivalent encodings (gender 1/2; smoking 0/1/2;
   alcohol 0/1/2; activity 1 high / 2 moderate / 3 low; age top-coded 80) into a one-row frame in stored column order.
3. `p = model.predict_proba(X)[0, 1]` is already calibrated; `predicted_positive = p >= locked_threshold`.
4. SHAP is computed per request on the unwrapped base estimator (see [explainability-shap.md](explainability-shap.md));
   LinearExplainer backgrounds (training split) are rebuilt with `python -m backend.api.v2.tools.build_shap_backgrounds`.

Inference-parity figures previously reported here referred to the previous artifacts and must be re-established by
the API test suite against the current ones.

## 7. Audit fixes in the 2026-12 re-run

| Issue | Fix |
|---|---|
| Calibrator mismatch | OOF comparison/threshold now uses the shipped `CalibratedClassifierCV(FrozenEstimator)` construction; reproduction check added |
| Physical activity units ignored | PAD790U/PAD810U loaded; frequencies converted to times/week |
| ALQ121 missing codes | 77/99 (not 777/999); docstrings corrected (frequency category, not days) |
| Test set in family selection | All families tuned everywhere; selection by CV ROC-AUC only; 1D/1E stages no longer load the test split |
| Missingness-based label ascertainment | Diabetes cohort requires HbA1c/fasting glucose; hypertension cohort requires a BP reading |
| Dead leakage guard | Guard built from `nhanes_quality_checks` prohibited lists + all `target_*` + survey columns; self-test |
| Hard-coded report text | Stage 1F report generated entirely from computed results |
| Reproducibility | Split files protected (`--regenerate-splits`), repo-root-anchored paths, `venv\Scripts\python.exe`, forward-slash artifact paths |
| Duplicates / dead code | `.pkl` duplicates removed and no longer written; `_inspect_data.py` and unused experiment code removed |
| Integrity | `artifact_sha256` per record |
| SHAP background from test | Training split |
