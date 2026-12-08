"""
nhanes_harmonizer.py
====================
Stage 1C — NHANES Data Pipeline: Module 2 — Merge & Harmonize

Responsibilities
----------------
- Merge all 16 NHANES components using SEQN (left join from DEMO_L).
- Filter to adults aged 20+ only.
- Recode special NHANES missing-value codes (7/9, 77/99, 7777/9999 depending on
  the response scale of each variable) to NaN.
- Validate that every coded questionnaire variable only contains documented codes.
- Recode all lifestyle categorical variables into clean 3-tier codes.
- Compute mean SBP, DBP, and pulse from the three oscillometric readings.
- Compute derived Indian-population anthropometric flags.
- Document every transformation in a machine-readable cleaning log.
- Preserve WTSAF2YR from GLU_L (confirmed present there, not DEMO_L).
- Write interim merged dataset to:
    backend/ml/data/interim/nhanes_2021_2023_merged.parquet

SAFETY CONTRACT
---------------
- Never writes to raw/ directory.
- The interim parquet and cleaning log ARE overwritten on every run (a warning is
  logged when an existing interim file is replaced); they are fully regenerable
  from the raw XPT files.
- Raises ValueError if any coded questionnaire variable contains a value outside
  its documented NHANES 2021-2023 code set (see _EXPECTED_CODES), after the
  refused/don't-know codes have been recoded to NaN.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.ml.scripts.nhanes_loader import load_raw_component, RAW_DIR, REPO_ROOT

log = logging.getLogger(__name__)

INTERIM_DIR = REPO_ROOT / "backend" / "ml" / "data" / "interim"
AUDIT_DIR   = INTERIM_DIR / "audit"

# ---------------------------------------------------------------------------
# NHANES SPECIAL MISSING CODE DEFINITIONS
# Documented: https://wwwn.cdc.gov/Nchs/Nhanes/
# ---------------------------------------------------------------------------
# These are the standard NHANES refusal / don't-know codes that must be
# recoded to NaN before any analysis.  The scale of the code depends on
# the response range of the question.
_MISSING_CODES_BY_VARIABLE: dict[str, list[int]] = {
    # Categorical (1-digit response scale → 7=Refused, 9=Don't Know)
    "RIAGENDR": [7, 9],
    "DMDEDUC2": [7, 9],
    "SMQ020":   [7, 9],
    "SMQ040":   [7, 9],
    "DIQ010":   [7, 9],
    "DIQ050":   [7, 9],
    "DIQ070":   [7, 9],
    "MCQ160B":  [7, 9],
    "MCQ160C":  [7, 9],
    "MCQ160D":  [7, 9],
    "MCQ160E":  [7, 9],
    "MCQ160F":  [7, 9],
    "BPQ020":   [7, 9],
    "ALQ111":   [7, 9],
    # Two-digit response scale. ALQ121 (2021-2023 codebook): 0-10 frequency
    # categories, 77 = Refused, 99 = Don't know (verified in ALQ_L.xpt).
    "ALQ121":   [77, 99],
    # Four-digit response scale (verified in PAQ_L.xpt: 7777/9999 present)
    "PAD790Q":  [7777, 9999],
    "PAD810Q":  [7777, 9999],
    "PAD680":   [7777, 9999],
}

# Documented valid codes AFTER refused/don't-know recoding (NHANES 2021-2023).
# Any other non-missing value raises ValueError in _validate_codes().
_EXPECTED_CODES: dict[str, set] = {
    "RIAGENDR": {1, 2},
    "DMDEDUC2": {1, 2, 3, 4, 5},
    "SMQ020":   {1, 2},
    "SMQ040":   {1, 2, 3},
    "DIQ010":   {1, 2, 3},          # 3 = borderline
    "DIQ050":   {1, 2},
    "DIQ070":   {1, 2},
    "MCQ160B":  {1, 2},
    "MCQ160C":  {1, 2},
    "MCQ160D":  {1, 2},
    "MCQ160E":  {1, 2},
    "MCQ160F":  {1, 2},
    "BPQ020":   {1, 2},
    "ALQ111":   {1, 2},
    "ALQ121":   set(range(0, 11)),  # 0 = never in last year ... 10 = 1-2 times in last year
    "PAD790U":  {"", "D", "W", "M", "Y"},
    "PAD810U":  {"", "D", "W", "M", "Y"},
}

# Unit multipliers converting a PAD790Q/PAD810Q frequency to times per week.
_PA_UNIT_TO_PER_WEEK: dict[str, float] = {
    "D": 7.0,         # times per day
    "W": 1.0,         # times per week
    "M": 12.0 / 52.0, # times per month
    "Y": 1.0 / 52.0,  # times per year
}


def _validate_codes(df: pd.DataFrame) -> dict[str, list]:
    """Raise ValueError if any coded variable holds a value outside its documented code set."""
    observed: dict[str, list] = {}
    for var, allowed in _EXPECTED_CODES.items():
        if var not in df.columns:
            continue
        vals = set(df[var].dropna().unique().tolist())
        unexpected = sorted(map(str, vals - allowed))
        if unexpected:
            raise ValueError(
                f"[nhanes_harmonizer] Unexpected code(s) in {var}: {unexpected}. "
                f"Allowed (after refused/don't-know recode): {sorted(map(str, allowed))}"
            )
        observed[var] = sorted(map(str, vals))
    return observed


# ---------------------------------------------------------------------------
# RECODE SPECIFICATIONS
# Maps raw variable(s) → cleaned feature name and encoding rules.
# ---------------------------------------------------------------------------

def _recode_smoking(df: pd.DataFrame) -> pd.Series:
    """
    Source: SMQ020 (smoked at least 100 cigarettes in life?), SMQ040 (now smokes?)
    Output: smoking_status
        0 = Never smoker  (SMQ020 = 2)
        1 = Former smoker (SMQ020 = 1 AND SMQ040 = 3)
        2 = Current smoker (SMQ020 = 1 AND SMQ040 in [1,2])
        NaN = Missing/Refused/Unknown
    """
    smoked100 = df["SMQ020"]   # 1=Yes, 2=No, NaN=missing
    now       = df["SMQ040"]   # 1=Every day, 2=Some days, 3=Not at all, NaN=missing

    result = pd.Series(np.nan, index=df.index, name="smoking_status")

    # Never
    result[smoked100 == 2] = 0
    # Former: smoked 100 but not now
    result[(smoked100 == 1) & (now == 3)] = 1
    # Current: smokes some or every day
    result[(smoked100 == 1) & now.isin([1, 2])] = 2

    return result


def _recode_alcohol(df: pd.DataFrame) -> pd.Series:
    """
    Source: ALQ111 (ever had a drink of any kind of alcohol?),
            ALQ121 (past-12-month drinking frequency CATEGORY, NHANES 2021-2023:
                    0 = never in the last year, 1 = every day, 2 = nearly every day,
                    3 = 3-4 times/week, 4 = 2 times/week, 5 = once a week,
                    6 = 2-3 times/month, 7 = once a month, 8 = 7-11 times in last year,
                    9 = 3-6 times in last year, 10 = 1-2 times in last year;
                    77 = Refused, 99 = Don't know -> NaN)
    Output: alcohol_frequency
        0 = Never drinker (ALQ111 = 2)
        1 = Former / no drinking in past 12 months (ALQ111 = 1, ALQ121 = 0)
        2 = Current drinker (ALQ111 = 1, ALQ121 in 1..10)
        NaN = Missing
    Note: ALQ121 is an ordinal category code, NOT a count of days.
    """
    ever = df["ALQ111"]    # 1=Yes, 2=No, NaN=missing
    freq = df["ALQ121"]    # frequency category 0..10 (77/99 already recoded to NaN)

    result = pd.Series(np.nan, index=df.index, name="alcohol_frequency")
    result[ever == 2] = 0                            # Never
    result[(ever == 1) & (freq == 0)] = 1            # Former
    result[(ever == 1) & (freq > 0) & freq.notna()] = 2   # Current

    return result


def _activity_times_per_week(q: pd.Series, u: pd.Series) -> pd.Series:
    """Convert an NHANES PAD790Q/PAD810Q frequency + PAD790U/PAD810U unit to times/week.

    - Q == 0 (unit blank, as recorded by NHANES) -> 0 (no activity of that type).
    - Q > 0 with unit D/W/M/Y -> Q * {7, 1, 12/52, 1/52}.
    - Q missing (incl. 7777 refused / 9999 don't know, recoded to NaN upstream) -> NaN.
    - Q > 0 with a blank/unknown unit -> NaN (cannot be converted; none observed in 2021-2023).
    """
    unit = u.fillna("").astype(str).str.strip().str.upper()
    factor = unit.map(_PA_UNIT_TO_PER_WEEK)
    out = pd.Series(np.nan, index=q.index, dtype="float64")
    out[q == 0] = 0.0
    pos = (q > 0) & factor.notna()
    out[pos] = q[pos] * factor[pos]
    return out


def _recode_physical_activity(df: pd.DataFrame) -> pd.Series:
    """
    Source: PAD790Q/PAD790U (moderate leisure-time activity frequency + unit),
            PAD810Q/PAD810U (vigorous leisure-time activity frequency + unit).
            Units: D = per day, W = per week, M = per month, Y = per year.
            Each frequency is converted to times per week (D*7, W*1, M*12/52, Y/52)
            in ``moderate_times_per_week`` / ``vigorous_times_per_week``.
    Output: physical_activity_level (3-tier)
        1 = High     (vigorous >= 3 times/week OR moderate >= 5 times/week)
        2 = Moderate (some moderate or vigorous activity, below the High threshold)
        3 = Low      (no moderate and no vigorous activity; both frequencies known to be 0)
        NaN = cannot be determined (both missing, or one missing and the other 0)
    """
    mod = df["moderate_times_per_week"]
    vig = df["vigorous_times_per_week"]

    high = (vig >= 3) | (mod >= 5)                 # NaN comparisons are False
    some = (vig > 0) | (mod > 0)
    low = (vig == 0) & (mod == 0)                  # both known to be zero

    result = pd.Series(np.nan, index=df.index, name="physical_activity_level")
    result[some & ~high] = 2
    result[high] = 1
    result[low] = 3
    return result


def _compute_bp_means(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mean SBP, mean DBP, and mean pulse from three oscillometric readings.
    NaN readings are excluded from the mean (nanmean semantics).
    If all three readings are NaN, the mean is NaN.
    """
    sbp_cols = ["BPXOSY1", "BPXOSY2", "BPXOSY3"]
    dbp_cols = ["BPXODI1", "BPXODI2", "BPXODI3"]
    pls_cols = ["BPXOPLS1", "BPXOPLS2", "BPXOPLS3"]

    df["mean_sbp"]   = df[sbp_cols].mean(axis=1, skipna=True)
    df["mean_dbp"]   = df[dbp_cols].mean(axis=1, skipna=True)
    df["mean_pulse"] = df[pls_cols].mean(axis=1, skipna=True)

    # Where ALL three readings were NaN, pandas mean() returns NaN automatically.
    # Extra safety: set to NaN where all source cols are NaN.
    all_sbp_nan = df[sbp_cols].isna().all(axis=1)
    all_dbp_nan = df[dbp_cols].isna().all(axis=1)
    all_pls_nan = df[pls_cols].isna().all(axis=1)

    df.loc[all_sbp_nan, "mean_sbp"]   = np.nan
    df.loc[all_dbp_nan, "mean_dbp"]   = np.nan
    df.loc[all_pls_nan, "mean_pulse"] = np.nan

    return df


def _recode_missing_codes(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """
    Apply NHANES questionnaire special-missing code recoding (in-place).
    Returns a log of {variable: {code: count_replaced}}.
    """
    recode_log: dict[str, dict[str, int]] = {}
    for var, codes in _MISSING_CODES_BY_VARIABLE.items():
        if var not in df.columns:
            continue
        col_log: dict[str, int] = {}
        for code in codes:
            mask = df[var] == code
            n = int(mask.sum())
            if n > 0:
                df[var] = df[var].where(~mask, np.nan)
                col_log[str(code)] = n
        if col_log:
            recode_log[var] = col_log
    return recode_log


def merge_nhanes(
    raw_dir: Path = RAW_DIR,
    interim_dir: Path = INTERIM_DIR,
    audit_dir: Path = AUDIT_DIR,
) -> pd.DataFrame:
    """
    Load, merge, and harmonise all NHANES components.

    Merge strategy:
    - Start from DEMO_L (all 11,933 participants).
    - Filter to adults aged 20+ FIRST.
    - Left-join all subsequent components on SEQN.
    - This preserves Mode A participants even if they lack Mode B labs.

    Returns the merged adult DataFrame and writes to parquet.
    """
    interim_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    cleaning_log: dict[str, Any] = {
        "step": "nhanes_harmonizer.merge_nhanes",
        "transformations": {},
        "epsilon_fixes": {},
        "missing_recode": {},
        "derived_features": {},
        "merge_stats": {},
    }

    # -----------------------------------------------------------------------
    # 1. Load all components
    # -----------------------------------------------------------------------
    log.info("Loading all NHANES components...")
    demo    = load_raw_component("DEMO_L",   raw_dir)
    bmx     = load_raw_component("BMX_L",    raw_dir)
    bpxo    = load_raw_component("BPXO_L",   raw_dir)
    bpq     = load_raw_component("BPQ_L",    raw_dir)
    smq     = load_raw_component("SMQ_L",    raw_dir)
    alq     = load_raw_component("ALQ_L",    raw_dir)
    paq     = load_raw_component("PAQ_L",    raw_dir)
    diq     = load_raw_component("DIQ_L",    raw_dir)
    mcq     = load_raw_component("MCQ_L",    raw_dir)
    ghb     = load_raw_component("GHB_L",    raw_dir)
    glu     = load_raw_component("GLU_L",    raw_dir)
    tchol   = load_raw_component("TCHOL_L",  raw_dir)
    hdl     = load_raw_component("HDL_L",    raw_dir)
    trigly  = load_raw_component("TRIGLY_L", raw_dir)
    biopro  = load_raw_component("BIOPRO_L", raw_dir)
    cbc     = load_raw_component("CBC_L",    raw_dir)

    cleaning_log["merge_stats"]["raw_demo_rows"] = len(demo)

    # -----------------------------------------------------------------------
    # 2. Filter to adults 20+ immediately (on DEMO_L, before any join)
    # -----------------------------------------------------------------------
    demo = demo[demo["RIDAGEYR"] >= 20].copy()
    n_adults = len(demo)
    cleaning_log["merge_stats"]["adults_20plus"] = n_adults
    log.info("Adults aged 20+: %d", n_adults)

    # -----------------------------------------------------------------------
    # 3. Left-join all components onto the adult DEMO_L frame
    # -----------------------------------------------------------------------
    merge_order = [
        ("BMX_L",   bmx,    "MEC anthropometrics"),
        ("BPXO_L",  bpxo,   "Blood pressure readings"),
        ("BPQ_L",   bpq,    "Hypertension diagnosis (BPQ020)"),
        ("SMQ_L",   smq,    "Smoking questionnaire"),
        ("ALQ_L",   alq,    "Alcohol questionnaire"),
        ("PAQ_L",   paq,    "Physical activity (GPAQ)"),
        ("DIQ_L",   diq,    "Diabetes questionnaire"),
        ("MCQ_L",   mcq,    "Medical conditions / CVD history"),
        ("GHB_L",   ghb,    "HbA1c laboratory"),
        ("GLU_L",   glu,    "Fasting glucose (subsample) + WTSAF2YR"),
        ("TCHOL_L", tchol,  "Total cholesterol"),
        ("HDL_L",   hdl,    "HDL cholesterol"),
        ("TRIGLY_L",trigly, "Triglycerides + LDL (fasting subsample)"),
        ("BIOPRO_L",biopro, "Biochemistry profile"),
        ("CBC_L",   cbc,    "Complete blood count"),
    ]

    merged = demo.copy()
    for key, comp, desc in merge_order:
        before = len(merged)
        merged = merged.merge(comp, on="SEQN", how="left")
        assert len(merged) == before, f"Row count changed during merge of {key}!"
        n_joined = comp["SEQN"].isin(demo["SEQN"]).sum()
        cleaning_log["merge_stats"][key] = {
            "description": desc,
            "rows_in_component": len(comp),
            "adults_matched": int(n_joined),
        }
        log.info("  Merged %s: %d / %d rows matched to adults.", key, n_joined, len(comp))

    cleaning_log["merge_stats"]["merged_adult_rows"] = len(merged)

    # -----------------------------------------------------------------------
    # 4. Recode NHANES special missing codes → NaN
    # -----------------------------------------------------------------------
    recode_log = _recode_missing_codes(merged)
    cleaning_log["missing_recode"] = recode_log
    cleaning_log["observed_codes_after_recode"] = _validate_codes(merged)
    total_recoded = sum(sum(v.values()) for v in recode_log.values())
    log.info("Special-missing recode: %d values recoded to NaN across %d variables.",
             total_recoded, len(recode_log))

    # -----------------------------------------------------------------------
    # 5. Compute mean SBP / DBP / Pulse
    # -----------------------------------------------------------------------
    merged = _compute_bp_means(merged)
    cleaning_log["derived_features"]["mean_sbp"] = "Mean of BPXOSY1/2/3 (skipna)"
    cleaning_log["derived_features"]["mean_dbp"] = "Mean of BPXODI1/2/3 (skipna)"
    cleaning_log["derived_features"]["mean_pulse"] = "Mean of BPXOPLS1/2/3 (skipna)"

    # -----------------------------------------------------------------------
    # 6. Recode lifestyle categorical variables
    # -----------------------------------------------------------------------
    merged["smoking_status"]        = _recode_smoking(merged)
    merged["alcohol_frequency"]     = _recode_alcohol(merged)
    merged["moderate_times_per_week"] = _activity_times_per_week(merged["PAD790Q"], merged["PAD790U"])
    merged["vigorous_times_per_week"] = _activity_times_per_week(merged["PAD810Q"], merged["PAD810U"])
    merged["physical_activity_level"] = _recode_physical_activity(merged)

    cleaning_log["derived_features"]["smoking_status"] = (
        "0=Never (SMQ020=2), 1=Former (SMQ020=1 & SMQ040=3), 2=Current (SMQ020=1 & SMQ040 in 1,2)"
    )
    cleaning_log["derived_features"]["alcohol_frequency"] = (
        "0=Never (ALQ111=2), 1=Former/none in past 12 months (ALQ111=1 & ALQ121=0), "
        "2=Current (ALQ111=1 & ALQ121 in 1..10). ALQ121 is a frequency CATEGORY (0-10); 77/99 -> NaN"
    )
    cleaning_log["derived_features"]["physical_activity_level"] = (
        "PAD790Q/PAD810Q converted to times/week using units PAD790U/PAD810U "
        "(D*7, W*1, M*12/52, Y/52; Q=0 -> 0; 7777/9999 -> NaN). "
        "1=High (vigorous>=3/wk OR moderate>=5/wk), 2=Moderate (some activity, below High), "
        "3=Low (both known 0), NaN otherwise"
    )

    # -----------------------------------------------------------------------
    # 7. Derive Indian-population anthropometric flags (do NOT apply in training)
    # -----------------------------------------------------------------------
    # These are computed for later ICMR evaluation alignment only.
    # asian_obesity_flag: BMI >= 25 (Asian Indian threshold, WHO-Asia-Pacific)
    merged["asian_obesity_flag"] = (merged["BMXBMI"] >= 25).astype("float")
    merged.loc[merged["BMXBMI"].isna(), "asian_obesity_flag"] = np.nan

    # south_asian_waist_flag: Men >= 90 cm, Women >= 80 cm
    waist_flag = pd.Series(np.nan, index=merged.index)
    men   = merged["RIAGENDR"] == 1
    women = merged["RIAGENDR"] == 2
    waist_flag.loc[men   & merged["BMXWAIST"].notna()] = (merged.loc[men,   "BMXWAIST"] >= 90).astype(float)
    waist_flag.loc[women & merged["BMXWAIST"].notna()] = (merged.loc[women, "BMXWAIST"] >= 80).astype(float)
    merged["south_asian_waist_flag"] = waist_flag

    cleaning_log["derived_features"]["asian_obesity_flag"] = (
        "1 if BMXBMI >= 25 kg/m² (Asian Indian cutoff, IDF/WHO Asia-Pacific). NaN if BMI missing."
    )
    cleaning_log["derived_features"]["south_asian_waist_flag"] = (
        "1 if waist >= 90 cm (Men) or >= 80 cm (Women) per ICMR/IDF South Asian criteria. NaN if waist missing."
    )

    # -----------------------------------------------------------------------
    # 8. Rename columns to human-friendly names for downstream use
    # -----------------------------------------------------------------------
    merged = merged.rename(columns={
        "RIDAGEYR": "age",
        "RIAGENDR": "gender",
        "DMDEDUC2": "education_level",
        "INDFMPIR": "poverty_income_ratio",
        "BMXBMI":   "bmi",
        "BMXWAIST": "waist_circumference",
        "BPXOPLS1": "bpxopls1", "BPXOPLS2": "bpxopls2", "BPXOPLS3": "bpxopls3",   # raw readings kept
        "PAD680":   "sedentary_minutes",
        "LBXGH":    "hba1c",
        "LBXGLU":   "fasting_glucose",
        "LBXTC":    "total_cholesterol",
        "LBDHDD":   "hdl_cholesterol",
        "LBXTLG":   "triglycerides",
        "LBDLDL":   "ldl_cholesterol",
        "LBXSCR":   "serum_creatinine",
        "LBXSBU":   "blood_urea_nitrogen",
        "LBXSUA":   "serum_uric_acid",
        "LBXSATSI": "alt_enzyme",
        "LBXSASSI": "ast_enzyme",
        "LBXHGB":   "hemoglobin",
        "LBXWBCSI": "wbc_count",
        "LBXPLTSI": "platelet_count",
        "LBXRDW":   "rdw",
        "LBXSAL":   "serum_albumin",
    })

    cleaning_log["transformations"]["column_renames"] = (
        "NHANES variable names renamed to human-readable snake_case equivalents. "
        "NHANES variable names still documented in model_v2_feature_matrix.csv."
    )

    # -----------------------------------------------------------------------
    # 9. Write interim merged dataset
    # -----------------------------------------------------------------------
    out_path = interim_dir / "nhanes_2021_2023_merged.parquet"
    if out_path.exists():
        log.warning("Interim file already exists; overwriting: %s", out_path)
    merged.to_parquet(out_path, index=False, engine="pyarrow")
    log.info("Interim merged dataset written: %s (%d rows, %d cols)", out_path, len(merged), len(merged.columns))

    # -----------------------------------------------------------------------
    # 10. Write cleaning log
    # -----------------------------------------------------------------------
    log_path = audit_dir / "nhanes_cleaning_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(cleaning_log, f, indent=2)
    log.info("Cleaning log written: %s", log_path)

    return merged
