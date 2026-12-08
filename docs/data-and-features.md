# Data and Features (NHANES 2021–2023)

## 1. Raw sources

`backend/ml/data/raw/nhanes_2021_2023/` holds 16 NHANES August 2021–August 2023 (`_L`) `.xpt` files:

| Domain | Files |
|---|---|
| Demographics | DEMO |
| Examination | BMX, BPXO |
| Questionnaire | BPQ, SMQ, ALQ, PAQ, DIQ, MCQ |
| Laboratory | GHB, GLU, TCHOL, HDL, TRIGLY, BIOPRO, CBC |

`backend/ml/data/raw/icmr_indiab/` (`meta.pdf`, `sample.dta`) is present but **not used** by V2.

## 2. Pipeline scripts (`backend/ml/scripts/`)

| Script | Role |
|---|---|
| `nhanes_loader.py` | Reads `.xpt` files (required columns only), clamps SAS epsilon zeros, validates presence |
| `nhanes_harmonizer.py` | Age filter, SEQN merge, missing-code recoding, code validation, feature construction |
| `nhanes_targets.py` | Target construction and analysis-cohort restriction |
| `nhanes_quality_checks.py` | Feature lists, per-target prohibited lists (single source of truth for the leakage guard), QC |
| `build_nhanes_dataset.py` | Orchestration; writes interim and processed outputs |
| `pipeline_common.py` | Shared paths/configs, leakage guard + self-test, split-aware data loading for Stages 1D–1F |
| `audit_datasets.py`, `generate_feature_matrix.py` | Dataset audit / feature matrix |

All paths are anchored to the repository root via `Path(__file__)`, so scripts work from any working directory.
Rebuild with `venv\Scripts\python.exe -m backend.ml.scripts.build_nhanes_dataset`.

## 3. Extraction, merge, inclusion

- **Age:** `RIDAGEYR >= 20`, applied to DEMO before any join: 11,933 → **7,809** participants (age top-coded at 80).
- **Merge:** left-join each component on `SEQN`, asserting the row count is unchanged.
- **Missing codes → NaN** (verified against the raw XPT values):

| Variables | Refused / Don't know |
|---|---|
| RIAGENDR, DMDEDUC2, SMQ020, SMQ040, DIQ010/050/070, MCQ160B–F, BPQ020, ALQ111 | 7 / 9 |
| ALQ121 | **77 / 99** (2 + 3 occurrences) |
| PAD790Q, PAD810Q, PAD680 | 7777 / 9999 |

- **Code validation:** after recoding, every coded questionnaire variable must contain only its documented codes (e.g. ALQ121 ∈ 0–10, PAD790U/PAD810U ∈ {blank, D, W, M, Y}); otherwise the harmonizer raises `ValueError`.
- **Blood pressure:** `mean_sbp`, `mean_dbp`, `mean_pulse` are skip-NaN means of three oscillometric readings.

### Lifestyle encodings (unchanged codes)

| Feature | Source | Encoding |
|---|---|---|
| `smoking_status` | SMQ020, SMQ040 | 0 never (SMQ020=2), 1 former (SMQ020=1 & SMQ040=3), 2 current (SMQ020=1 & SMQ040∈{1,2}) |
| `alcohol_frequency` | ALQ111, ALQ121 | 0 never (ALQ111=2), 1 former / none in past 12 months (ALQ111=1 & ALQ121=0), 2 current (ALQ111=1 & ALQ121∈1–10). ALQ121 is an ordinal **frequency category** (0 = never in last year, 1 = every day … 10 = 1–2 times in last year), not a count of days. |
| `physical_activity_level` | PAD790Q/PAD790U (moderate), PAD810Q/PAD810U (vigorous) | Each frequency is converted to **times per week** using its unit: D ×7, W ×1, M ×12/52, Y ×1/52; Q = 0 (blank unit) → 0; 7777/9999 → NaN. Then **1 = high** (vigorous ≥ 3/week or moderate ≥ 5/week), **2 = moderate** (some activity below that), **3 = low** (both known to be 0); NaN if undeterminable (both missing, or one missing and the other 0). |

The previous pipeline ignored the unit columns (treating e.g. "1 per day" and "4 per month" as 1 and 4 per week). Effect on the 7,809 adults: high 2,259 → 2,768, moderate 3,923 → 3,414, low 1,605 → 1,565, missing 22 → 62 (740 participants moved moderate → high, 231 high → moderate, 40 low → missing because one of the two items was refused/unknown). Fixing ALQ121 moved 5 participants from "current" to missing.

## 4. Targets and analysis cohorts (`nhanes_targets.py`)

| Target | Positive if any holds | Analysis cohort | N | Positives |
|---|---|---|---:|---:|
| **CVD** | `MCQ160B` (CHF), `C` (CHD), `D` (angina), `E` (heart attack), `F` (stroke) == 1 | ≥ 1 MCQ160B–F answered | 7,807 | 982 (12.58%) |
| **Diabetes** | `hba1c ≥ 6.5`, `fasting_glucose ≥ 126`, `DIQ010 == 1`, `DIQ050 == 1` (insulin), `DIQ070 == 1` (pills) | **HbA1c or fasting glucose measured** | 5,769 | 1,105 (19.15%) |
| **Hypertension** (JNC7) | `mean_sbp ≥ 140`, `mean_dbp ≥ 90`, or `BPQ020 == 1` | **≥ 1 valid oscillometric BP reading** | 5,863 | 2,618 (44.65%) |

**Why the cohort restriction (label ascertainment).** Without a glycaemic lab a participant can only be diabetes-positive by self-report, and without a BP reading only hypertension-positive by self-report. In the unrestricted data this made missingness informative about the label:

| | Measurement present | Measurement missing |
|---|---|---|
| Diabetes prevalence (before) | 19.15% (n = 5,769) | 13.75% (n = 2,037) |
| Hypertension prevalence (before) | 44.65% (n = 5,863) | 36.81% (n = 1,937) |

After restriction, 0 cohort members lack the target-defining measurement. Residual prevalence by missingness of the routine lab panel (any of total cholesterol, HDL, creatinine, hemoglobin missing) is: diabetes 19.0% (labs present, n = 5,420) vs 21.5% (missing, n = 349); hypertension 44.2% (n = 5,254) vs 48.3% (n = 609); CVD 12.6% vs 12.5%. These residual differences are small and reflect who skipped the blood draw, not how the label was ascertained. Mode A users will not supply labs; that is fine because Mode A models do not use lab features. Full numbers: `backend/ml/data/interim/audit/nhanes_target_construction.json` (`cohort_restriction`).

CVD is a **self-reported prior diagnosis**: the model estimates probability of having a CVD history, not future incidence.

## 5. Missing values (actual behaviour)

- No dataset-level imputation; processed parquet files keep NaN in features.
- Logistic Regression and Random Forest: `SimpleImputer(strategy="median")` (plus `StandardScaler` for LR) inside the sklearn Pipeline, fitted on training data only.
- HistGradientBoosting and XGBoost handle NaN natively.
- No MICE / IterativeImputer and no missing-indicator columns (the design document's plan was not implemented; see its "As implemented" notes).

## 6. Outputs

| Location | Contents |
|---|---|
| `backend/ml/data/interim/nhanes_2021_2023_merged.parquet` | Merged harmonized adults (7,809 rows), including `moderate_times_per_week` / `vigorous_times_per_week` |
| `backend/ml/data/interim/audit/` | Cleaning log, target construction + cohort audit JSON, QC files |
| `backend/ml/data/processed/nhanes_2021_2023/` | `nhanes_{cvd,diabetes,hypertension}_mode_{a,b}.parquet`, `DATASET_MANIFEST.md` |
| `.../splits/` | `cvd_splits.csv`, `diabetes_splits.csv`, `hypertension_splits.csv` |

Processed parquet files contain only cohort rows with a non-missing target (re-read with pandas):

| File | Rows | Columns | Features |
|---|---:|---:|---:|
| `nhanes_cvd_mode_a.parquet` | 7,807 | 20 | 13 |
| `nhanes_cvd_mode_b.parquet` | 7,807 | 36 | 29 |
| `nhanes_diabetes_mode_a.parquet` | 5,769 | 20 | 13 |
| `nhanes_diabetes_mode_b.parquet` | 5,769 | 34 | 27 |
| `nhanes_hypertension_mode_a.parquet` | 5,863 | 18 | 11 |
| `nhanes_hypertension_mode_b.parquet` | 5,863 | 34 | 27 |

Columns = `SEQN` + 5 survey-design columns + features + `target_<disease>`.

## 7. Leakage prevention

Prohibited predictors (`nhanes_quality_checks.py`, imported by every training stage via `pipeline_common.py`):

| Target | Excluded from predictors |
|---|---|
| CVD | `MCQ160B–F`, `DIQ050`, `DIQ070`, `BPQ101D` |
| Diabetes | `hba1c`, `fasting_glucose`, `DIQ010`, `DIQ050`, `DIQ070`, `BPQ101D` |
| Hypertension | `mean_sbp`, `mean_dbp`, `BPQ020`, `BPQ101D` |

The guard (`pipeline_common.assert_no_leakage`) additionally rejects every `target_*` column and the survey-design columns `SEQN`, `WTINT2YR`, `WTMEC2YR`, `WTSAF2YR`, `SDMVSTRA`, `SDMVPSU`. `leakage_guard_self_test()` (run at the start of Stage 1F) proves the guard fires for every excluded name of every target. **Survey weights are not used**, so metrics are unweighted sample estimates.

## 8. Mode A and Mode B features

**Mode A base (13):** `age`, `gender`, `education_level`, `poverty_income_ratio`, `bmi`, `waist_circumference`, `mean_sbp`, `mean_dbp`, `mean_pulse`, `smoking_status`, `alcohol_frequency`, `physical_activity_level`, `sedentary_minutes`.

**Mode B lab additions (16):** `hba1c`, `fasting_glucose`, `total_cholesterol`, `hdl_cholesterol`, `triglycerides`, `ldl_cholesterol`, `serum_creatinine`, `blood_urea_nitrogen`, `serum_uric_acid`, `alt_enzyme`, `ast_enzyme`, `hemoglobin`, `wbc_count`, `platelet_count`, `rdw`, `serum_albumin`.

| Configuration | # Features | Composition |
|---|---:|---|
| CVD A | 13 | Mode A base |
| CVD B | 29 | Base + 16 labs |
| Diabetes A | 13 | Mode A base |
| Diabetes B | 27 | Base + 16 labs − `hba1c`, `fasting_glucose` |
| Hypertension A | 11 | Base − `mean_sbp`, `mean_dbp` |
| Hypertension B | 27 | 11 + 16 labs |

**Authoritative feature order:** the `features` key of each record in `backend/ml/evaluation/stage_1f/stage_1f_results.json`.

Observed feature ranges across the six processed files (unchanged by the re-run): age 20–80, gender 1–2, education 1–5, PIR 0–5, BMI 11.1–74.8, waist 60–187, SBP 70–232.33, DBP 34–139, pulse 34–129.33, smoking 0–2, alcohol 0–2, activity 1–3, sedentary 0–1380, HbA1c 3.2–17.1, fasting glucose 59–561, total cholesterol 62–438, HDL 22–159, triglycerides 19–1745, LDL 3–314, creatinine 0.35–15.17, BUN 4–74, uric acid 1.1–13.2, ALT 3–350, AST 6–363, hemoglobin 6.3–18.6, WBC 2.1–18.4, platelets 46–787, RDW 11.5–37.5, albumin 2.2–5.5.

## 9. Splits

- Generated by `benchmark_models.py` (Stage 1D): cohort rows of the Mode A file → `train_test_split(test_size=0.30, random_state=42, stratify=target)`, then the remaining 30% split 50/50 (same seed, stratified) = **70/15/15**.
- One split file per disease, **shared by Mode A and B**. Columns: `SEQN`, `target_<disease>`, `split` (`train` / `validation` / `test`).
- **Frozen:** the script never overwrites existing split files unless `--regenerate-splits` is passed, and it fails loudly if a split file no longer matches the processed parquet. The diabetes and hypertension splits were regenerated once, deliberately, for the new cohorts; the CVD split is byte-identical to the previous one.

| Disease | Train (pos) | Validation (pos) | Test (pos) | Total |
|---|---|---|---|---|
| CVD | 5,464 (687) | 1,171 (147) | 1,172 (148) | 7,807 |
| Diabetes | 4,038 (773) | 865 (166) | 866 (166) | 5,769 |
| Hypertension | 4,104 (1,833) | 879 (392) | 880 (393) | 5,863 |

## 10. Synthetic copy of the dataset

A synthetic dataset with the same files, columns and dtypes lives in `backend/ml/data/synthetic/nhanes_2021_2023_synthetic/`. It is generated by `synthesize_nhanes.py` and evaluated by `evaluate_synthetic.py`. Its rows are not real people. See [synthetic-data.md](synthetic-data.md).
