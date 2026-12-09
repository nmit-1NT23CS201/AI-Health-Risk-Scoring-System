# Hale: presentation guide and jury Q&A

A single briefing for presenting Hale. It covers how the system works end to end, where everything lives, the numbers to quote and where they come from, and answers to the questions a jury is likely to ask. Every number below comes from files in this repository (mainly `backend/ml/evaluation/stage_1f/stage_1f_results.json`). Detailed references: [ml-pipeline-and-evaluation.md](ml-pipeline-and-evaluation.md), [data-and-features.md](data-and-features.md), [explainability-shap.md](explainability-shap.md), [wearable-data.md](wearable-data.md), [deployment.md](deployment.md).

---

## 1. The one-minute pitch

Hale estimates a person's risk of **three chronic conditions** (cardiovascular disease, diabetes and hypertension) from information collected at a routine check-up. It works in two modes:

- **Mode A: no blood test.** Demographics, body measurements, blood pressure, pulse and lifestyle.
- **Mode B: with a blood panel.** Mode A plus about 16 common lab values.

For each condition it returns a **calibrated probability**, a **flag** if that probability crosses a screening threshold, and a **SHAP explanation** of which inputs pushed the risk up or down. Inputs can be typed in, filled from sample profiles, or partly derived from **smartwatch data**. It is a **screening aid, not a diagnosis**.

Live: website `https://hale-healthscore.vercel.app` · API `https://ai-health-risk-scoring-system.onrender.com`.

---

## 2. System architecture

```
Browser (Next.js on Vercel)
   │  form inputs / smartwatch CSV
   ▼
FastAPI backend (Render, Singapore)
   ├─ preprocessing.py   inputs → model features (validated, units checked)
   ├─ registry.py        6 trained models, loaded once at startup (SHA-256 verified)
   ├─ service.py         probability → threshold → flag, per condition
   ├─ explain.py         SHAP explanation per prediction
   ├─ wearable.py        smartwatch CSV → quality report + derived inputs
   └─ database.py ──────► Neon PostgreSQL (Singapore): saved assessment history
```

| Layer | Technology | Hosting |
| --- | --- | --- |
| Website | Next.js 16 (React 19, TypeScript) | Vercel |
| API and models | Python 3.12, FastAPI, scikit-learn, XGBoost, SHAP | Render (free plan) |
| Database | PostgreSQL | Neon (free plan) |
| Keep-alive / monitoring | GitHub Actions workflow plus an external pinger | GitHub |

---

## 3. How the ML model is deployed

There is **no separate model server**: the models run inside the API process.

1. **Artifacts.** The 6 final models are files in `backend/ml/evaluation/stage_1f/models/` (`cvd_mode_a_calibrated.joblib` and so on), about 4.9 MB in total. Each is a full scikit-learn pipeline: the classifier plus its calibration.
2. **Startup.** `backend/api/v2/registry.py` reads `stage_1f_results.json`, which lists every model with its features, threshold and **SHA-256 checksum**. Each file's checksum is verified *before* it is loaded, so a tampered or wrong file is never run. All 6 models and their SHAP explainers then stay in memory.
3. **Per request** (`POST /v2/predict`):
   1. `preprocessing.py` validates the inputs and turns them into the exact features the model was trained on.
   2. Each condition's model returns a probability.
   3. The probability is compared with that model's threshold to set the flag.
   4. `explain.py` computes the SHAP contributions.
   5. If the user ticks "save", the result is written to Neon.

   Inference takes milliseconds; memory use is about 316 MB, which fits in Render's free 512 MB.
4. **Shipping.** Render installs `backend/requirements.txt` and starts `uvicorn backend.api.main:app`. The model files ship with the code, so a new model reaches production by committing the files and redeploying.
5. **Version safety.** At startup the API compares the running scikit-learn version with the one used for training and reports any mismatch on `/v2/health`.

A dedicated model server (SageMaker, Hugging Face and similar) only pays off for large models or heavy traffic. Neither applies here, and it would add cost and another service that can sleep.

---

## 4. Dataset

**Source:** NHANES **August 2021–August 2023** (cycle "L"), the US CDC's National Health and Nutrition Examination Survey. It is public, nationally sampled, and combines interviews, physical examinations and laboratory tests.

| Item | Value |
| --- | --- |
| Raw files | 16 CDC `.xpt` files in `backend/ml/data/raw/nhanes_2021_2023/` |
| Raw content | demographics, body measurements, blood pressure, HbA1c, glucose, lipids, kidney, liver and blood-count labs, smoking, alcohol, physical activity, medical history |
| Participants in the release | 11,933 |
| Analysis population | adults aged 20 and over: **7,809** |

### Target (label) definitions

| Condition | People used | Positive rate | Definition |
| --- | --- | --- | --- |
| CVD | 7,807 | 12.6% | self-reported history of heart failure, coronary heart disease, angina, heart attack or stroke |
| Diabetes | 5,769 | 19.2% | ADA criteria: HbA1c ≥ 6.5% **or** fasting glucose ≥ 126 mg/dL **or** diagnosed **or** on insulin or diabetes pills |
| Hypertension | 5,863 | 44.7% | JNC7: mean SBP ≥ 140 **or** mean DBP ≥ 90 **or** diagnosed |

Diabetes and hypertension use only people who actually had the defining measurement (a glucose lab or a BP reading). Without it, a person could only be labelled positive by self-report, and that difference in measurement would leak into the model.

### Features

- **Mode A (13):** age, gender, education level, poverty-income ratio, BMI, waist circumference, mean SBP, mean DBP, mean pulse, smoking status, alcohol frequency, physical-activity level, sedentary minutes.
- **Mode B:** Mode A plus HbA1c, fasting glucose, total, HDL and LDL cholesterol, triglycerides, creatinine, urea nitrogen, uric acid, ALT, AST, haemoglobin, WBC, platelets, RDW and albumin.

**Leakage protection:** anything used to *define* a condition is removed from that condition's model.

| Model | Mode A features | Mode B features | Removed |
| --- | --- | --- | --- |
| CVD | 13 | 29 | the 5 history questions that define the label |
| Diabetes | 13 | 27 | HbA1c, fasting glucose (and the diagnosis and medication questions) |
| Hypertension | 11 | 27 | systolic and diastolic BP (and the diagnosis question) |

### Other datasets in the repository

- **ICMR-INDIAB** (`backend/ml/data/raw/icmr_indiab/`): only a sample file and metadata. It was audited for future work and **not used for training**.
- **Synthetic NHANES** (`backend/ml/data/synthetic/`): a statistically similar artificial copy, for sharing and testing without real records. **Not used by the deployed models.** See [synthetic-data.md](synthetic-data.md).

---

## 5. Training pipeline and where the code lives

| Step | What happens | Code and output |
| --- | --- | --- |
| 1. Load | read the 16 `.xpt` files | `backend/ml/scripts/nhanes_loader.py` |
| 2. Harmonise | merge on participant ID, clean codes (7/9 "refused / don't know" → missing), derive features (mean BP, activity level and so on) | `nhanes_harmonizer.py` |
| 3. Labels | build the 3 targets above | `nhanes_targets.py` |
| 4. Build datasets | 6 tables (3 conditions × 2 modes) plus quality checks | `build_nhanes_dataset.py`, `nhanes_quality_checks.py` → `backend/ml/data/processed/nhanes_2021_2023/*.parquet` |
| 5. Split | **70% train / 15% validation / 15% test**, stratified by label, saved once and reused everywhere | `processed/nhanes_2021_2023/splits/` |
| 6. Compare models | Logistic Regression, Random Forest, HistGradientBoosting and XGBoost, each scored by **5-fold cross-validation ROC-AUC** on train plus validation | `benchmark_models.py`, `benchmark_xgboost.py`, `optimize_models.py`, `optimize_random_forest.py` → `backend/ml/evaluation/stage_1e2`, `stage_1e3` |
| 7. Tune | randomised hyperparameter search for the candidates | same scripts |
| 8. Calibrate and set threshold | sigmoid (Platt) calibration and a screening threshold, both chosen on **validation** data | `calibrate_and_optimize_thresholds.py` → `backend/ml/evaluation/stage_1f/` |
| 9. Test | **one** evaluation on the untouched 15% test set | `stage_1f_results.json` |
| 10. Explain and audit | global SHAP, figures, integrity and performance audits | `backend/ml/evaluation/stage_1g/` |

Serving code is in `backend/api/v2/`. Design notes are in `backend/ml/data/MODEL_V2_DESIGN.md` and `DATA_AUDIT_REPORT.md`.

**The test set was never used to choose a model, tune it, calibrate it or set its threshold.** That is why the test numbers are an honest estimate.

---

## 6. Results (held-out test set)

| Model | Algorithm | Features | Test n | ROC-AUC | PR-AUC | Brier | Threshold | Sensitivity | Specificity | Precision | F1 | Accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CVD, Mode A | XGBoost | 13 | 1,172 | **0.815** | 0.394 | 0.093 | 0.09 | 78.4% | 68.5% | 26.4% | 0.395 | 69.7% |
| CVD, Mode B | XGBoost | 29 | 1,172 | **0.829** | 0.445 | 0.089 | 0.10 | 74.3% | 75.0% | 30.0% | 0.428 | 74.9% |
| Diabetes, Mode A | XGBoost | 13 | 866 | **0.800** | 0.419 | 0.134 | 0.18 | 67.5% | 77.1% | 41.2% | 0.511 | 75.3% |
| Diabetes, Mode B | XGBoost | 27 | 866 | **0.839** | 0.524 | 0.124 | 0.21 | 61.5% | 85.9% | 50.7% | 0.556 | 81.2% |
| Hypertension, Mode A | Logistic Regression | 11 | 880 | **0.774** | 0.699 | 0.193 | 0.44 | 73.8% | 69.0% | 65.8% | 0.695 | 71.1% |
| Hypertension, Mode B | XGBoost | 27 | 880 | **0.789** | 0.722 | 0.187 | 0.46 | 70.7% | 72.1% | 67.1% | 0.689 | 71.5% |

### What each metric means

- **ROC-AUC (headline metric):** the probability that the model gives a randomly chosen positive person a higher score than a randomly chosen negative one. 0.5 is a coin flip and 1.0 is perfect; around 0.8 is good for screening from routine data.
- **PR-AUC:** precision against recall, more informative when positives are rare. Compare it with the positive rate: for CVD, 0.39–0.45 against a baseline of 0.126, about 3× better than chance.
- **Brier score:** the average squared error of the probabilities (lower is better). It measures whether "30%" really means about 30%.
- **Sensitivity / specificity:** the share of truly positive people flagged, and the share of truly negative people correctly not flagged.
- **Precision:** of the people flagged, how many are truly positive. It is low for CVD because CVD is rare (12.6%). That is expected for a screening tool, where a flag means "get checked", not "you have it".

### Why accuracy is not the headline

With imbalanced classes, accuracy is misleading. Only 12.6% of people have CVD, so a model that says "nobody has CVD" is **87.4% accurate** and useless. At the default 0.5 threshold our CVD model also scores 87.4%, because it rarely flags anyone. We therefore move the threshold to catch cases:

- **Threshold rule** (chosen on validation data): sensitivity ≥ 65% **and** specificity ≥ 65%, then maximise Youden's J (sensitivity + specificity − 1).
- This deliberately gives up some accuracy to catch about 3 in 4 CVD cases instead of very few.

### How to reproduce or recalculate

- **View:** the website's **Model performance** page shows these numbers as charts (see section 6a), and `GET /v2/model-metrics` returns them straight from `stage_1f_results.json`.
- **Chart data:** `python -m backend.ml.scripts.build_performance_visuals` re-scores the six locked models on the test split, **refuses to write anything unless the recomputed ROC-AUC, PR-AUC, Brier, ECE and TP/FP/FN/TN match `stage_1f_results.json`**, and writes `backend/api/v2/assets/performance_visuals.json`. It never changes a model or result file, so it is safe to run and makes a good live demonstration that the reported numbers are reproducible.
- **Recompute:** run the pipeline scripts in section 5 in order. `calibrate_and_optimize_thresholds.py` produces the final metrics.
  - Running it **rewrites the model files and `stage_1f_results.json`**, and the API's checksums would then change.
  - Do it on a copy or a separate branch, never just before a demo.
- **Formulas:** with TP, FP, FN, TN counted at the threshold (all stored in the results file):
  - sensitivity = TP/(TP+FN)
  - specificity = TN/(TN+FP)
  - precision = TP/(TP+FP)
  - accuracy = (TP+TN)/N
  - F1 = 2·P·R/(P+R)

### 6a. The Model performance page (what each chart proves)

Pick a condition and mode at the top. Each card answers one question:

| Chart | Question it answers | What to say |
| --- | --- | --- |
| Headline cards | How good is it in one glance? | ROC-AUC with its standard reading (0.7–0.8 acceptable, 0.8–0.9 excellent); sensitivity as "catches about 8 in 10"; Brier score next to the score you get by guessing the average rate |
| Who gets flagged | What actually happens to patients? | 100 squares = the test group. For CVD Mode A: 116 caught, 32 missed, 323 false alarms, 701 correctly clear |
| ROC curve | Does it separate cases at every cut-off? | The curve is far above the random-guess diagonal; the red dot is our locked threshold; the dashed line is the other mode |
| Risk score separation | Why does it work, and why is there a trade-off? | People with the condition (red) score higher than people without (blue), but the groups overlap, so any threshold trades missed cases against false alarms |
| Calibration | Can the percentages be trusted? | Each dot is a tenth of the test group; near the diagonal means "20%" really means about 20% |
| What the model relies on | What did it learn? | Global SHAP top 10 (see the feature question in section 11) |
| Mode A vs Mode B | What do lab tests add? | Better ranking with labs, but each mode has its own threshold, so more ranking ≠ more cases caught |

The full tables and methodology are in the collapsed section at the bottom of the page.

---

## 7. Explainability (SHAP)

Each prediction comes with a per-feature breakdown: how much each input pushed this person's risk up or down relative to the average.

- **XGBoost models:** SHAP `TreeExplainer`, which gives exact values for tree models.
- **Logistic Regression** (Hypertension, Mode A): SHAP `LinearExplainer`, with background data from the training split.
- **Global importance** across the dataset is in `backend/ml/evaluation/stage_1g/` (`STAGE_1G_SHAP_ANALYSIS.md` plus figures).

---

## 8. Smartwatch integration

**Status: simulated.** No physical watch is connected. The system defines a **vendor-neutral export format** and the full pipeline behind it, so a real device only has to produce the same records.

- **Format:** CSV, one measurement per row, with columns `timestamp, device_id, metric, value, unit, context, source, detail`. The same records are also accepted as JSON, for a future live connection.
- **Sample files** (about 2 weeks of minute-level data each, 2,450–2,740 rows), in `frontend/public/samples/` with copies in `backend/wearable/samples/`:
  - `smartwatch_sedentary_hypertensive_58m.csv`
  - `smartwatch_average_adult_47m.csv`
  - `smartwatch_active_adult_34f.csv`
- **Generator:** `backend/wearable/generate_smartwatch_csv.py` creates new realistic exports.
- **Demo:** in the workspace, open **Smartwatch** and either click a sample card to analyse it directly, or use its download icon and then upload the file to show the upload path.
- **Flow:**
  1. The file goes to `POST /v2/wearable/summary`, handled by `backend/api/v2/wearable.py`.
  2. It runs quality checks: days covered, gaps, invalid rows.
  3. It derives model inputs.
  4. The user **reviews and clicks Apply**. Nothing changes silently.

| Model input | Derived from the watch data |
| --- | --- |
| `mean_pulse` | median of the daily resting heart rate |
| `physical_activity_level` | exercise sessions of 10+ minutes per week, classified with NHANES's own rule |
| `sedentary_minutes` | average waking sedentary minutes per valid day |
| `bmi` | profile weight ÷ height² |
| `mean_sbp`, `mean_dbp` | cuffless BP spot checks: shown, but **never applied by default** (not clinically accurate) |

Steps, SpO2, HRV and sleep are summarised for display only; the models were not trained on them.

**A real integration** would add a small mobile app reading **Apple HealthKit** or **Google Health Connect** and posting the same records as JSON. The backend would not change.

---

## 9. Other workspace features

- **Sample profiles** (the "Sample…" dropdown): hard-coded example people in `frontend/app/app/page.tsx`, a lower-risk and a higher-risk profile per mode. They are for quick demos, invented, and not taken from the dataset.
- **History:** saved assessments are stored in Neon and **scoped per browser**. Each browser gets a random anonymous ID, and nobody can read another browser's history. No login and no personal identifiers are required; the patient name is optional.
- **Model performance page:** the metrics above, live from the API.
- **Why there is no single combined "health score":** the three models answer different questions, have different base rates (12.6%, 19.2%, 44.7%) and different thresholds. A 30% CVD risk is high, while a 30% hypertension risk is below average. An averaged or summed score would have no clinical meaning and could not be validated, so each condition is reported on its own calibrated scale.

---

## 10. Limitations (say them before you are asked)

1. **US training data.** NHANES is US-representative, and the models are **not validated on an Indian population** or any external dataset. Indian thresholds and risk factors (for example, lower BMI cut-offs) differ.
2. **CVD label is self-reported history**, so it detects people who *have had* an event, not 10-year future risk like the Framingham or WHO charts.
3. **Cross-sectional data.** These are associations at one point in time, not proof that a factor causes disease.
4. **Survey weights not applied.** Metrics are unweighted sample estimates, as documented in the dataset manifest.
5. **Smartwatch data is simulated**, and cuffless BP is excluded by default.
6. **Free-tier hosting.** The first request after the server has been idle can take up to a minute.
7. **Not a medical device.** It is a screening and education aid only.

---

## 11. Likely jury questions and answers

### Data

**Q: Which dataset did you use and why?**
NHANES 2021–2023 from the US CDC. It is public, recent, and rare in having interviews, physical exams *and* lab tests for the same people, which our two-mode design needs. Comparable Indian data (ICMR-INDIAB) is not openly available at participant level; we only have a sample file.

**Q: How many records?**
7,809 adults aged 20 and over (out of 11,933 participants). 7,807 for CVD, 5,769 for diabetes and 5,863 for hypertension, after keeping only people whose label could be properly determined.

**Q: How did you define who has the disease?**
Standard clinical criteria: ADA for diabetes, JNC7 for hypertension, and self-reported physician-diagnosed CVD events (see section 4).

**Q: How did you handle missing values?**
Refused or don't-know answers become missing. XGBoost and HistGradientBoosting handle missing values natively by learning the best branch for them. Logistic Regression and Random Forest use a median imputer *inside* the saved pipeline, fitted on training data only. The API tells the user which inputs were missing and filled.

**Q: How did you handle class imbalance?**
- We report ROC-AUC and PR-AUC, which are not fooled by imbalance.
- We stratify the splits, so each split keeps the same positive rate.
- We tuned XGBoost's `scale_pos_weight`.
- We move the decision threshold to a screening point instead of using 0.5.

**Q: Isn't there data leakage? HbA1c basically *is* diabetes.**
That's exactly why the diabetes model never sees HbA1c, fasting glucose or the diagnosis and medication answers. Likewise the hypertension model never sees blood pressure, and the CVD model never sees the history questions. Diabetes and hypertension also exclude people without the defining measurement, so missingness can't reveal the label.

### Model

**Q: Why XGBoost?**
We didn't assume it. We compared four algorithms by 5-fold cross-validation ROC-AUC and picked the best for each model. XGBoost won 5 of 6. For Hypertension Mode A, Logistic Regression won, so we shipped that. Margins were small: for CVD Mode A, XGBoost scored 0.8134 against Logistic Regression's 0.8133.

**Q: Why not deep learning?**
On about 6,000 rows of tabular data, gradient-boosted trees consistently match or beat neural networks, train in seconds and are easier to explain. A neural network would add complexity with no expected gain.

**Q: What is your accuracy?**
Test ROC-AUC is 0.77–0.84 across the six models, for example 0.839 for diabetes with lab values. At our screening thresholds, accuracy is 70–81%, sensitivity 62–78% and specificity 69–86%. We deliberately don't lead with accuracy: a model that predicts "no CVD" for everyone would score 87% accuracy and catch nobody.

**Q: How do you know it's not overfitting?**
- Data was split 70/15/15 **before** any modelling.
- Models were chosen by cross-validation on training data only.
- Calibration and thresholds were set on validation data.
- The test set was used **exactly once**, at the end.
- Cross-validation and test scores agree: CVD Mode A scored 0.813 in cross-validation and 0.815 on test.

**Q: What is calibration and why does it matter?**
A raw model score isn't a true probability. Calibration (sigmoid / Platt scaling) maps scores to real frequencies, so "20% risk" means about 20 of 100 such people have the condition. We check this with the Brier score and the expected calibration error.

**Q: How did you choose the threshold?**
On the validation set: both sensitivity and specificity must be at least 65%, then maximise Youden's J. For screening, missing a sick person costs more than a false alarm that leads to a cheap follow-up test.

**Q: Why are the CVD thresholds so low (0.09–0.10)?**
Because only 12.6% of people have CVD, so the average predicted risk is about 12%. A threshold of 0.09 still means "noticeably above typical for this population". The threshold is relative to the base rate.

**Q: Why is precision low for CVD (26–30%)?**
When a condition is rare, even a good test produces many false alarms relative to true cases. This is the base-rate effect seen in all screening. A flag means "worth a clinical check", not a diagnosis. The negative predictive value is high: 95–96% of people the CVD model does not flag truly do not have CVD.

**Q: Why two modes?**
Many people, especially in primary care or rural settings, don't have recent blood tests. Mode A gives a useful estimate from things measurable in minutes. Mode B improves accuracy when labs exist, for example diabetes ROC-AUC rises from 0.800 to 0.839.

**Q: How do you explain predictions?**
SHAP values for every prediction (TreeExplainer for XGBoost, LinearExplainer for Logistic Regression), shown as a chart of the factors that raised or lowered that person's risk. Global importance is in `backend/ml/evaluation/stage_1g/`.

**Q: Which features matter most?**
Age is the strongest driver in all six models. The top five by mean |SHAP| on the test set (shown on the Model performance page):

| Model | Top 5 features |
| --- | --- |
| CVD, Mode A | age, waist circumference, smoking status, sex, income-to-poverty ratio |
| CVD, Mode B | age, total cholesterol, smoking status, waist circumference, income-to-poverty ratio |
| Diabetes, Mode A | age, waist circumference, diastolic BP, pulse, systolic BP |
| Diabetes, Mode B | age, waist circumference, total cholesterol, pulse, systolic BP |
| Hypertension, Mode A | age, BMI, education level, pulse, income-to-poverty ratio |
| Hypertension, Mode B | age, HbA1c, BMI, waist circumference, education level |

These match known clinical risk factors (age, central obesity, smoking, lipids, glycaemia), which is a useful sanity check. Socio-economic factors (income, education) also appear: they are real associations in the data, not causes. SHAP shows what the model relies on, not cause and effect. Note that the diabetes models never see HbA1c or glucose and the hypertension models never see blood pressure (leakage rules), yet HbA1c is allowed, and useful, for hypertension.

### System and engineering

**Q: How is the model deployed?**
Inside the FastAPI backend on Render: no separate model server. The 6 models (4.9 MB) load at startup after a SHA-256 integrity check, stay in memory, and predict in milliseconds (section 3).

**Q: How do you make sure the right model file is loaded?**
Every model's SHA-256 checksum is recorded in the results file. The API verifies it before loading, because loading a pickle file can execute code, and refuses a file that doesn't match. `/v2/health` reports each loaded model's checksum.

**Q: What about privacy and security?**
- No login and no personal identifiers are required; history is tied to an anonymous random browser ID, and the patient name is optional.
- The database connection uses SSL.
- The API has strict CORS (only our website may call it), rate limiting, input validation, security headers, and no public API docs in production.
- Secrets live only in environment variables, never in the code.

**Q: Does it scale?**
Predictions are stateless and fast, so you scale by running more API instances. Neon PostgreSQL scales separately. Current limits come from the free hosting tiers, not the design.

**Q: Why does the site sometimes take a minute to respond?**
Render's free tier sleeps after about 15 idle minutes. We keep it awake with scheduled health pings, a GitHub Actions workflow plus an external pinger. The database (Neon free tier) is deliberately allowed to sleep, because keeping it awake around the clock would use up its monthly compute allowance. It wakes in about half a second.

### Smartwatch

**Q: Is it connected to a real smartwatch?**
Not yet. We defined a vendor-neutral data format and built the full pipeline (parsing, quality checks, deriving inputs from NHANES definitions), tested on realistic simulated exports. A real connection only needs a small mobile app reading Apple HealthKit or Google Health Connect and sending the same records.

**Q: Why don't you use smartwatch blood pressure?**
Cuffless smartwatch BP isn't accurate enough for clinical decisions. We show it but never apply it automatically; the user would need to enter a cuff reading.

**Q: Why aren't steps, SpO2 or sleep used by the model?**
The models can only use what they were trained on, and NHANES didn't record those signals the same way. We display them, and they're candidates for future models.

### Synthetic data

**Q: What is the synthetic dataset for?**
To share and test the pipeline without distributing real survey records. It was generated with sequential CART synthesis and checked for fidelity (the distributions and correlations match) and privacy (no real record is copied). Models trained on it score within about 2–3% of the ROC-AUC of models trained on real data. The deployed models use only real NHANES data.

### Impact and future work

**Q: Is this a diagnostic tool?**
No. It's a screening and awareness aid. A flag means "consider a clinical check-up", and the app says so.

**Q: How is this useful in India?**
Mode A needs no lab tests, so it suits primary care, camps and community health workers. The same pipeline can be retrained on Indian data once available, and the leakage rules, calibration and threshold logic carry over unchanged.

**Q: What would you do next?**
1. Validate and retrain on Indian data (ICMR-INDIAB or hospital data).
2. Use survey weights for population-level estimates.
3. Move CVD to a 10-year future-risk target using longitudinal data.
4. Connect a real wearable through HealthKit or Health Connect.
5. Add multilingual UI and a clinician view.
6. Run a prospective pilot study.

**Q: Why not combine everything into one health score?**
Each condition has a different base rate and threshold, so the probabilities aren't on a common scale. A combined number would look simple but have no validated clinical meaning. We prefer three honest, calibrated numbers.

---

## 12. Demo script (about 5 minutes)

1. **Landing page:** the problem, the three conditions and the two modes.
2. **Workspace, Mode A:** choose **Sample… → Higher-risk profile**, run it, and walk through the three probabilities, flags and the SHAP chart for one condition.
3. **Switch to Mode B** with the higher-risk profile: show how lab values change the estimate (especially diabetes).
4. **Smartwatch:** analyse the *Sedentary, 58 M* sample. Show the quality report and the derived pulse, activity and sedentary time, point out that cuffless BP is not applied, then click **Apply** and re-run.
5. **History:** the saved assessment, stored in the cloud and private to this browser.
6. **Model performance page:** walk through the cards for one condition (section 6a): headline numbers, the 100-square outcome grid, the ROC dot at the locked threshold, the overlap in the separation chart (why accuracy isn't the headline), calibration, and what the model relies on.

Before the demo, open the site once (or run the GitHub **"Warm up for a demo"** workflow) so the server is already awake.
