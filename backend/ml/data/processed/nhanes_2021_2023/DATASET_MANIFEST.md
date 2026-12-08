# NHANES 2021–2023 Processed Dataset Manifest

> **Stage:** 1C — Data Preparation Pipeline  
> **Source Dataset:** CDC NHANES August 2021–August 2023  
> **Analysis Population:** Adults aged 20+, N = 7,809  
> **Status:** Preparation Complete  

---

## 1. Source Files

| File | Domain | Rows | Key Variables Used |
|---|---|---|---|
| `DEMO_L.xpt` | Demographics, Survey Design | 11,933 | RIDAGEYR, RIAGENDR, DMDEDUC2, INDFMPIR, WTINT2YR, WTMEC2YR, SDMVSTRA, SDMVPSU |
| `BMX_L.xpt` | Anthropometrics | 8,860 | BMXBMI, BMXWAIST |
| `BPXO_L.xpt` | Blood Pressure (Oscillometric) | 7,801 | BPXOSY1-3, BPXODI1-3, BPXOPLS1-3 |
| `BPQ_L.xpt` | BP Questionnaire | 8,501 | BPQ020 (HTN target component) |
| `SMQ_L.xpt` | Smoking | 9,015 | SMQ020, SMQ040 |
| `ALQ_L.xpt` | Alcohol | 6,337 | ALQ111, ALQ121 |
| `PAQ_L.xpt` | Physical Activity | 8,153 | PAD790Q/PAD790U, PAD810Q/PAD810U, PAD680 |
| `DIQ_L.xpt` | Diabetes Questionnaire | 11,744 | DIQ010, DIQ050, DIQ070 (DM target) |
| `MCQ_L.xpt` | Medical Conditions | 11,744 | MCQ160B-F (CVD target) |
| `GHB_L.xpt` | HbA1c Laboratory | 7,199 | LBXGH |
| `GLU_L.xpt` | Fasting Glucose (Subsample) | 3,996 | LBXGLU, WTSAF2YR |
| `TCHOL_L.xpt` | Total Cholesterol | 8,068 | LBXTC |
| `HDL_L.xpt` | HDL Cholesterol | 8,068 | LBDHDD |
| `TRIGLY_L.xpt` | Triglycerides + LDL (Fasting) | 3,996 | LBXTLG, LBDLDL |
| `BIOPRO_L.xpt` | Biochemistry Profile | 7,199 | LBXSCR, LBXSBU, LBXSUA, LBXSATSI, LBXSASSI, LBXSAL |
| `CBC_L.xpt` | Complete Blood Count | 8,727 | LBXHGB, LBXWBCSI, LBXPLTSI, LBXRDW |

## 2. Merge Strategy

- **Base:** `DEMO_L.xpt` (all 11,933 participants)
- **Adult filter:** Applied first — `RIDAGEYR >= 20` → N = 7,809
- **Join type:** Left join on `SEQN` for all subsequent components
- **Rationale:** Preserves Mode A participants without Mode B lab data. Missing lab values appear as NaN, not as participant exclusion.
- **Analysis cohorts (label ascertainment):** the processed files keep only rows with a determinable target. Diabetes rows additionally require HbA1c or fasting glucose to be measured, and hypertension rows require >=1 valid BP reading, because without the measurement a participant can only be positive by self-report (missingness would leak label information). CVD (self-report only) is unrestricted.

## 3. Target Definitions

### Hard CVD (target_cvd)
- **Formula:** `MCQ160B=1 OR MCQ160C=1 OR MCQ160D=1 OR MCQ160E=1 OR MCQ160F=1`
- **Criterion:** Self-reported physician diagnosis of CHF, CHD, Angina, MI, or Stroke
- **Result:** Positive=982 (12.58%), Negative=6,825, Missing=2

### Diabetes (target_diabetes) — ADA Multi-Criteria
- **Formula:** `HbA1c>=6.5 OR Fasting Glucose>=126 OR DIQ010=1 OR DIQ050=1 OR DIQ070=1`
- **Prohibited predictors in DM model:** hba1c, fasting_glucose, DIQ010, DIQ050, DIQ070
- **Result:** Positive=1,105 (19.15%), Negative=4,664, Missing=2,040

### Hypertension — JNC7 (target_hypertension)
- **Formula:** `mean_sbp>=140 OR mean_dbp>=90 OR BPQ020=1`
- **Definition:** JNC7 hypertension threshold (NOT ACC/AHA 2017, NOT Stage-2 only)
- **Prohibited predictors in HTN model:** mean_sbp, mean_dbp, BPQ020
- **Result:** Positive=2,618 (44.65%), Negative=3,245, Missing=1,946

## 4. Cleaning Rules

| Rule | Variables | Action |
|---|---|---|
| Refused / Don't know (7/9) | RIAGENDR, DMDEDUC2, SMQ020/040, DIQ010/050/070, MCQ160B-F, BPQ020, ALQ111 | Recoded to NaN |
| Refused / Don't know (77/99) | ALQ121 | Recoded to NaN |
| Refused / Don't know (7777/9999) | PAD790Q, PAD810Q, PAD680 | Recoded to NaN |
| Code validation | All coded questionnaire variables | ValueError on undocumented codes |
| SAS epsilon (5.4e-79) | All continuous XPT columns | Clamped to 0.0 |
| Smoking recode | SMQ020 + SMQ040 | 0=Never, 1=Former, 2=Current → smoking_status |
| Alcohol recode | ALQ111 + ALQ121 (frequency category 0-10) | 0=Never, 1=Former/none in past year, 2=Current → alcohol_frequency |
| Physical activity recode | PAD790Q/U + PAD810Q/U converted to times/week (D×7, W×1, M×12/52, Y/52) | 1=High (vig≥3/wk or mod≥5/wk), 2=Moderate (some activity), 3=Low (both 0) → physical_activity_level |
| BP means | BPXOSY1-3, BPXODI1-3, BPXOPLS1-3 | nanmean of valid readings → mean_sbp, mean_dbp, mean_pulse |

## 5. Predictor Exclusions (Leakage Matrix)

| Variable | CVD Model | DM Model | HTN Model |
|---|---|---|---|
| MCQ160B-F | PROHIBITED (defines target) | Not used | Not used |
| hba1c, fasting_glucose | ALLOWED | PROHIBITED (defines target) | ALLOWED |
| DIQ010, DIQ050, DIQ070 | Not used | PROHIBITED (defines target) | Not used |
| mean_sbp, mean_dbp | ALLOWED | ALLOWED | PROHIBITED (defines target) |
| BPQ020 | Not used | Not used | PROHIBITED (defines target) |
| BPQ101D (chol meds) | PROHIBITED (treatment proxy) | PROHIBITED | PROHIBITED |

## 6. Mode A Feature Set (13 Features)

age, gender, education_level, poverty_income_ratio, bmi, waist_circumference, mean_sbp\*, mean_dbp\*, mean_pulse, smoking_status, alcohol_frequency, physical_activity_level, sedentary_minutes

\* mean_sbp and mean_dbp are excluded from the HTN model predictor set.

## 7. Mode B Feature Set (Mode A + 16 Lab Biomarkers = 29 Features)

Mode A features + hba1c\*, fasting_glucose\*, total_cholesterol, hdl_cholesterol, triglycerides, ldl_cholesterol, serum_creatinine, blood_urea_nitrogen, serum_uric_acid, alt_enzyme, ast_enzyme, hemoglobin, wbc_count, platelet_count, rdw, serum_albumin

\* hba1c and fasting_glucose excluded from the DM model predictor set.

## 8. Missing-Value Strategy (Current Stage)

No imputation has been applied. All missing values remain as NaN.
- Mode A has larger sample sizes because it does not require laboratory measurements.
- Mode B has smaller effective sample sizes due to lab coverage (70.4% for routine panel, 41.1% for fasting subsample).
- As implemented downstream: median imputation (SimpleImputer fitted on training data inside the model Pipeline) for Logistic Regression and Random Forest; native NaN handling for HistGradientBoosting and XGBoost. No MICE / IterativeImputer and no missing-indicator columns are used.

## 9. Survey-Weight Variables (Preserved, Not Applied)

| Variable | Location in raw data | Purpose |
|---|---|---|
| WTINT2YR | DEMO_L.xpt | 2-year interview weight (all participants) |
| WTMEC2YR | DEMO_L.xpt | 2-year MEC examination weight |
| WTSAF2YR | GLU_L.xpt | Fasting subsample weight (confirmed present) |
| SDMVSTRA | DEMO_L.xpt | Masked variance pseudo-stratum |
| SDMVPSU  | DEMO_L.xpt | Masked variance pseudo-PSU |

As implemented, survey weights are NOT used in model training, calibration or evaluation; all reported metrics are unweighted sample estimates.

## 10. Output Files

| File | Rows | Features | Target |
|---|---|---|---|
| `nhanes_cvd_mode_a.parquet` | 7,807 | 13 | target_cvd |
| `nhanes_cvd_mode_b.parquet` | 7,807 | 29 | target_cvd |
| `nhanes_diabetes_mode_a.parquet` | 5,769 | 13 | target_diabetes |
| `nhanes_diabetes_mode_b.parquet` | 5,769 | 27 | target_diabetes |
| `nhanes_hypertension_mode_a.parquet` | 5,863 | 11 | target_hypertension |
| `nhanes_hypertension_mode_b.parquet` | 5,863 | 27 | target_hypertension |

## 11. Reproducibility

Run the full pipeline from the workspace root:

```bash
python -m backend.ml.scripts.build_nhanes_dataset
```

All outputs are regenerated from raw XPT files with no manual edits required.

---

*Generated by `build_nhanes_dataset.py` — Stage 1C.*
