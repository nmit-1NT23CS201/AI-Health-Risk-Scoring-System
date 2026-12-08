# Smartwatch data (simulated export and import)

The project plans to take some inputs from a smartwatch, and later from a sensor. No device export is available yet, so this feature uses a **simulated CSV export** that matches what a real watch would record. The backend summarises the file, and the UI offers the derived values for the assessment form. All sample data is synthetic.

## 1. Why a vendor-neutral format

Real exports differ by vendor. Fitbit exports daily summaries such as `SedentaryMinutes` and `VeryActiveMinutes`. Samsung Health exports one CSV per data type. Apple Health exports XML.

The simulator writes one **tidy, long** file instead: one measurement per row. An adapter for a specific vendor, or a live sensor feed, only has to produce the same rows. The backend also accepts the same records as JSON (`{"records": [...]}`), which is the expected path for a sensor.

| Column | Required | Meaning |
|---|---|---|
| `timestamp` | yes | ISO 8601 with offset, e.g. `2026-11-30T07:05:00+05:30` |
| `metric` | yes | see the table below |
| `value` | yes | number |
| `unit` | no | e.g. `bpm`, `count`, `mmHg`, `%`, `ms`, `min`, `kg`, `cm` |
| `context` | no | e.g. `rest`, `sleep`, `active`, `wrist_cuffless` |
| `source` | no | `sensor`, `derived`, `user_entered` |
| `device_id` | no | device identifier |
| `detail` | no | e.g. the exercise type for `exercise_session` |

| Metric | Sampling in the simulator | Used for |
|---|---|---|
| `heart_rate` | every 5 min while worn | wear time; fallback resting pulse |
| `resting_heart_rate` | daily | **`mean_pulse`** |
| `steps` | every 15 min | display only |
| `exercise_session` | per workout (minutes, with type and intensity) | **`physical_activity_level`** |
| `sedentary_minutes` | daily | **`sedentary_minutes`** |
| `body_weight`, `height` | profile entries | **`bmi`** |
| `blood_pressure_systolic` / `_diastolic` | 2 per day, cuffless | `mean_sbp` / `mean_dbp` (off by default) |
| `spo2`, `hrv_rmssd`, `sleep_duration` | nightly | display only |

## 2. Generating the samples

```bash
venv/Scripts/python.exe -m backend.wearable.generate_smartwatch_csv
```

`backend/wearable/generate_smartwatch_csv.py` writes 7 days for three personas. Output is deterministic (seed 42) and goes to `backend/wearable/samples/` and `frontend/public/samples/`. The UI serves the latter for download and the "Analyse" buttons.

| Persona | Profile | What the summary should show |
|---|---|---|
| `sedentary_hypertensive_58m` | office worker, raised BP | low activity, pulse ≈ 79, BMI ≈ 32.4, cuffless BP ≈ 149/93 |
| `average_adult_47m` | a few walks a week; one poorly worn day | moderate activity, pulse ≈ 69, BMI ≈ 25.8, 6 of 7 valid days |
| `active_adult_34f` | runs four times a week | high activity, pulse ≈ 57, BMI ≈ 21.3 |

The simulator includes realistic artefacts: sensor glitches (0 and 255 bpm), a charging gap each day, night-time SpO₂ dips, and one day where the watch was mostly off the wrist.

## 3. How the backend summarises a file

`POST /v2/wearable/summary` is implemented in `backend/api/v2/wearable.py`.

- **Input:** `text/csv` (also `text/plain`, `application/csv` or `application/vnd.ms-excel`) or `application/json`. The limit is 5 MB, set by `MAX_WEARABLE_BYTES`. Nothing is stored.
- **Validation:** values outside physiological ranges are rejected and counted per metric. Examples: heart rate outside 30–220 bpm, SpO₂ outside 70–100 %.
- **Valid day:** at least 10 h of heart-rate coverage. At least 4 valid days are recommended; fewer produces a warning.
- **Derived inputs:**

| Form field | Method | Confidence | Applied by default |
|---|---|---|---|
| `mean_pulse` | median of daily resting heart rate over valid days | good | yes |
| `physical_activity_level` | sessions ≥ 10 min per week: high if vigorous ≥ 3 or moderate ≥ 5, low if none, otherwise moderate. This mirrors the NHANES PAD790/PAD810 rule used in training. | good | yes |
| `sedentary_minutes` | mean daily waking sedentary minutes, capped at 1380 | approximate | yes |
| `bmi` | latest weight / height² | approximate | yes |
| `mean_sbp`, `mean_dbp` | mean of at least 3 cuffless readings | **low** | **no** |

- **Display-only values** (`info`): mean daily steps, sleep, SpO₂ mean and minimum, HRV (RMSSD), and mean heart rate. None of these are model inputs.
- **Response:** `derived_inputs`, `quality` (records used and rejected, period, valid days, devices), per-day rows for the chart, `info`, and `warnings`.

Invalid files return `422 {"error": "invalid_wearable_data"}` with a readable message. Other content types return 415.

## 4. In the UI

Open the import from **Smartwatch** in the intake panel, or from the empty results area. Then:

1. Drop or choose a CSV, or analyse one of the three simulated exports. Each export can also be downloaded.
2. Review the source, period, valid days and records used. A 7-day chart shows steps (bars) and resting heart rate (line); days worn for under 10 h are greyed.
3. Tick the values to apply. Blood pressure starts unticked, and ticking it shows a warning that cuffless readings are not accurate enough for clinical decisions.
4. Select **Apply**. The values fill the form and each field gets a watch badge, which clears when the user edits the field. A notice reminds the user to review the values.

## 5. Limitations

- Watch-derived values are proxies for the NHANES survey answers the models were trained on. For example, NHANES sedentary time is self-reported, while a watch measures it. Treat estimates that use them as indicative.
- Cuffless blood pressure is not clinically validated, which is why it is never applied by default.
- The simulator is a demonstration aid. It is not a model of any specific device.
