# Synthetic NHANES 2021–2023 dataset

> **SYNTHETIC DATA — no row is a real person.** Generated from the real NHANES 2021–2023 adult file. Use it for demonstrations, teaching, sharing and pipeline testing. Report model performance on the real data.

| | |
|---|---|
| Generator | `backend/ml/scripts/synthesize_nhanes.py` (seed 42) |
| Evaluation | `backend/ml/scripts/evaluate_synthetic.py` → [FIDELITY_REPORT.md](FIDELITY_REPORT.md) |
| Rows | 7,809 synthetic adults, the same size as the real file (`--n` changes it) |
| IDs | `SEQN` 900001–907809. Real SEQNs are 130378–142310, so the two can never collide. |
| Method | Sequential CART synthesis (synthpop-style) with per-leaf smoothing, followed by enforced NHANES skip rules |

## Files (same layout and schema as the real data)

| Synthetic file | Mirrors |
|---|---|
| `nhanes_2021_2023_synthetic_merged.parquet` (+ `.csv` copy) | `backend/ml/data/interim/nhanes_2021_2023_merged.parquet`: 65 columns, same order and dtypes |
| `processed/nhanes_{cvd,diabetes,hypertension}_mode_{a,b}.parquet` | `backend/ml/data/processed/nhanes_2021_2023/` (same columns, cohort restrictions and leakage exclusions) |
| `processed/splits/{target}_splits.csv` | the real split files (stratified 70 / 15 / 15, random_state 42) |
| `audit/nhanes_target_construction.json` | the real target report |
| `audit/synthesis_run.json` | the generator settings, visit order and skip-rule fixes |
| `audit/fidelity_report.json`, `FIDELITY_REPORT.md` | comparison with the real data |

## How it was built

1. **Generated columns (54).** These are the source columns:
   - demographics and survey design or weights
   - questionnaire codes (SMQ, ALQ, PAD, BPQ, DIQ, MCQ)
   - BMI and waist
   - the three raw BP and pulse readings
   - the 16 laboratory values

   Each column is drawn from a decision tree fitted on the real data, using the columns generated before it. Missingness is generated the same way, so the exam, fasting-subsample and lab blocks follow the real pattern.
2. **Skip rules enforced.** In the default run, only 2 of about 420,000 values needed a fix.
   - SMQ040 only when SMQ020 = 1.
   - No ALQ121 for people who never drank.
   - DIQ050 only when DIQ010 = 1.
   - No exam or lab values when WTMEC2YR = 0.
   - No fasting values outside the fasting subsample.
   - An activity unit only when the frequency is above 0.
3. **Derived with the pipeline's own code:**
   - `mean_sbp`, `mean_dbp`, `mean_pulse`
   - `smoking_status`, `alcohol_frequency`
   - activity times per week and `physical_activity_level`
   - the South-Asian flags
   - the three targets (`nhanes_targets.construct_targets`)
   - the six predictor files (`build_nhanes_dataset.write_all_predictor_datasets`)

## Headline results (see the full report)

| Check | Result |
|---|---|
| Schema of every file vs real | identical |
| Target prevalence real → synthetic | CVD 12.6% → 13.2% · Diabetes 19.2% → 20.3% · Hypertension 44.7% → 45.4% |
| Per-column distributions | median KS 0.021 (continuous), median TVD 0.007 (categorical) |
| Pairwise Spearman correlations | mean absolute difference 0.025; 97.5% of pairs within 0.1 |
| Train on synthetic, test on real (AUC ratio vs real-trained) | 0.97–0.99 across all six configurations |
| Real-vs-synthetic discriminator AUC | 0.62 (0.5 = indistinguishable) |
| Exact copies of real records | 0 |

## Regenerate

```bash
venv/Scripts/python.exe -m backend.ml.scripts.synthesize_nhanes            # writes this folder
venv/Scripts/python.exe -m backend.ml.scripts.evaluate_synthetic           # refreshes the report
venv/Scripts/python.exe -m backend.ml.scripts.synthesize_nhanes --n 20000 --seed 7 --out <dir>
```

## Limitations

- The data inherits NHANES's scope: US adults and self-reported diagnoses.
- Rare combinations are smoothed. For example, CVD in 20–39-year-olds is 2.8% synthetic vs 1.5% real.
- A strong classifier can still partly tell synthetic from real rows (AUC 0.62).
- Survey weights are generated as ordinary variables, so weighted population estimates from this file are not valid.
