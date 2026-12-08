# Synthetic NHANES dataset

The repository includes a synthetic copy of the NHANES 2021–2023 analysis data. It has the same files, columns, dtypes, missingness structure, survey skip rules, targets, cohorts and splits as the real data, but no row is a real person.

- **Data and manifest:** `backend/ml/data/synthetic/nhanes_2021_2023_synthetic/` (see `SYNTHETIC_MANIFEST.md` there).
- **Generator:** `backend/ml/scripts/synthesize_nhanes.py`
- **Evaluation:** `backend/ml/scripts/evaluate_synthetic.py`, which writes `FIDELITY_REPORT.md`.
- **Tests:** `backend/tests/test_synthetic_nhanes.py` (15 tests).

## 1. What the real data looks like (what had to be preserved)

- **Size and scope:** 7,809 adults (aged 20+) × 65 columns.
  - About 54 source columns: demographics, survey design and weights, questionnaire codes, raw BP and pulse readings, anthropometry, 16 labs.
  - 11 derived columns: BP means, recodes, activity per week, flags.
- **Block missingness:**
  - About 22% did the interview only (`WTMEC2YR = 0`), so they have no BMI, BP or labs.
  - The fasting subsample is about 40% (glucose, triglycerides, LDL).
  - About 30% have no routine lab panel.
  - Alcohol answers are missing for about 33%.
- **Skip rules:**
  - SMQ040 only for ever-smokers.
  - DIQ050 only for people with diagnosed diabetes.
  - ALQ121 not asked of never-drinkers.
  - PAD units are blank exactly when the frequency is 0.
- **Heaping and coding:**
  - age is top-coded at 80 (6.7% of rows)
  - poverty-income ratio is capped at 5.0 (21%)
  - sedentary minutes cluster on whole hours
  - lab values are recorded to fixed precision
- **Targets:** built by rules from raw columns (MCQ160B–F; HbA1c / fasting glucose / DIQ; mean BP / BPQ020), with cohort restrictions for diabetes and hypertension.

## 2. Method and why

**Sequential CART synthesis** is the method of the R package *synthpop* (Nowok, Raab & Dibben, 2016), which is widely used for synthetic census and survey microdata.

- Columns are generated in a fixed order: demographics, then questionnaires, then exam, then labs.
- For each column, a decision tree is fitted on the real data with the earlier columns as predictors. A synthetic row receives the value of a random real record from the same leaf, and every leaf holds at least 10 records.
- Missingness gets its own tree first, so the block structure and its dependence on age, weights and so on are learned.
- Continuous values are smoothed with a per-leaf Gaussian kernel, then clipped and rounded to NHANES precision. Heaped values are left as they are.

Alternatives considered:

- **Gaussian copula:** keeps marginals and linear correlations but loses the threshold-style relationships that define the targets (e.g. HbA1c ≥ 6.5), as well as interactions.
- **GAN / VAE models (CTGAN etc.):** need extra dependencies and more data than 7.8k rows, and handle skip patterns and heaping poorly.

CART handles mixed types, missingness and non-linear structure on data of this size in about 10 seconds.

After generation:

1. The skip rules are enforced as hard rules; the run reports how many values changed.
2. Every derived column, target, cohort and split is rebuilt with the **project's own pipeline functions**, so the synthetic files follow exactly the same definitions as the real ones.

## 3. Results (default run, seed 42)

| Check | Result |
|---|---|
| Schema parity (merged, 6 processed files, 3 split files) | identical |
| Target prevalence real → synthetic | CVD 12.6 → 13.2% · diabetes 19.2 → 20.3% · hypertension 44.7 → 45.4% |
| Cohort sizes real → synthetic | diabetes 5,769 → 5,796 · hypertension 5,863 → 5,887 |
| Univariate | median KS 0.021 (max 0.039); median TVD 0.007 (max 0.022) |
| Correlations | mean absolute Spearman difference 0.025; 97.5% of pairs within 0.1 |
| Utility (train on synthetic, test on real) | AUC 97–99% of a model trained on real data, for all six configurations |
| Discriminator | AUC 0.62 |
| Privacy | 0 exact copies; distance to closest real record is similar to real-to-real nearest-neighbour distance (median 1.60 vs 1.53) |

## 4. Use and limits

- **Suitable for:** demonstrations, teaching, sharing outside the project, CI and pipeline testing, and UI sample data.
- **Not suitable for:** reporting model performance or population estimates. Survey weights are generated as ordinary variables, so weighted estimates are not valid.
- **Inherited bias:** the data reflects what NHANES covers (US adults, self-reported diagnoses).
- **Rare cells are smoothed:** for example, CVD in 20–39-year-olds is 2.8% vs 1.5% real.
- **Not a formal privacy guarantee:** the generator learns from the full real data and has no differential-privacy guarantee. The privacy checks above are empirical.
