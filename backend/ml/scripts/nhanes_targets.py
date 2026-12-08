"""
nhanes_targets.py
=================
Stage 1C — NHANES Data Pipeline: Module 3 — Target Construction

Responsibilities
----------------
Build the three approved zero-leakage target variables from the merged
adult NHANES dataset as defined in MODEL_V2_DESIGN.md.

TARGET 1: target_cvd
    Hard CVD history (MCQ160B OR MCQ160C OR MCQ160D OR MCQ160E OR MCQ160F)
    1 = Positive (history of at least one hard CVD event)
    0 = Negative
    NaN = Not determinable (all five source variables are missing/unknown)

    Source variables: MCQ160B, MCQ160C, MCQ160D, MCQ160E, MCQ160F
    These variables are EXCLUDED as predictors in ALL models after being
    used to construct the target.

TARGET 2: target_diabetes
    ADA multi-criteria diabetes (HbA1c >= 6.5 OR FPG >= 126 OR diagnosis
    OR insulin OR diabetes pills)
    1 = Positive (meets at least one ADA criterion)
    0 = Negative
    NaN = Outside the analysis cohort: NO HbA1c AND NO fasting glucose measured.

    COHORT RESTRICTION (label-ascertainment fix): participants without a glycaemic
    lab can only be labelled positive via self-report, so their label is ascertained
    differently (prevalence 13.7% vs 19.2% in the unrestricted data) and their
    missingness pattern would leak label information. They are excluded.

    Target-defining variables: LBXGH / hba1c, LBXGLU / fasting_glucose,
    DIQ010, DIQ050, DIQ070
    PROHIBITED as predictors in the Diabetes model only.

TARGET 3: target_hypertension
    JNC7-defined hypertension (mean SBP >= 140 OR mean DBP >= 90 OR diagnosed)
    This is NOT Stage-2 HTN specifically; it is the JNC7 general hypertension
    threshold (SBP >= 140 or DBP >= 90 or prior physician diagnosis).
    1 = Positive (meets JNC7 criteria)
    0 = Negative
    NaN = Outside the analysis cohort: no valid oscillometric BP reading
          (mean_sbp and mean_dbp both missing). Without measured BP a participant
          can only be positive by self-report (prevalence 36.8% vs 44.7%), so they
          are excluded for the same label-ascertainment reason as diabetes.

    Target-defining variables: mean_sbp, mean_dbp, BPQ020
    PROHIBITED as predictors in the Hypertension model only.

SAFETY CONTRACT
---------------
- Reads only the merged interim DataFrame.
- Does not write any raw file.
- Returns a DataFrame with three added columns: target_cvd, target_diabetes,
  target_hypertension.
- Writes a JSON target construction report to:
    backend/ml/data/interim/audit/nhanes_target_construction.json
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

from backend.ml.scripts.nhanes_loader import REPO_ROOT

AUDIT_DIR = REPO_ROOT / "backend" / "ml" / "data" / "interim" / "audit"


def _build_target_cvd(df: pd.DataFrame) -> pd.Series:
    """
    TARGET 1: Hard Cardiovascular Disease (CVD) History
    =====================================================
    Definition (from MODEL_V2_DESIGN.md Section 2.1):
        Target_CVD = 1 iff MCQ160B=1 OR MCQ160C=1 OR MCQ160D=1
                          OR MCQ160E=1 OR MCQ160F=1

    MCQ160B = Congestive Heart Failure diagnosis
    MCQ160C = Coronary Heart Disease diagnosis
    MCQ160D = Angina Pectoris diagnosis
    MCQ160E = Heart Attack / MI diagnosis
    MCQ160F = Stroke diagnosis

    NHANES coding: 1=Yes, 2=No, NaN=missing/refused/unknown
    After special-missing recode in nhanes_harmonizer, codes 7/9 → NaN.

    Logic:
    - If ANY source variable = 1: Target = 1 (positive CVD history)
    - If ALL source variables = 2 (No) or NaN, AND at least one = 2: Target = 0
    - If ALL source variables are NaN: Target = NaN (not determinable)
    """
    cvd_cols = ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]
    missing  = [c for c in cvd_cols if c not in df.columns]
    if missing:
        raise KeyError(f"[target_cvd] Missing source variables: {missing}")

    sub = df[cvd_cols].copy()
    # 1 = Yes, 2 = No. Convert to: 1 = positive, 0 = negative (2→0), NaN = missing
    sub_bin = sub.replace({2: 0})   # 2 (No) → 0

    # Any positive = 1: use max across columns (ignores NaN)
    any_positive = (sub_bin == 1).any(axis=1)

    # All NaN = undeterminable
    all_nan = sub_bin.isna().all(axis=1)

    target = pd.Series(np.nan, index=df.index, name="target_cvd", dtype="float64")
    target[any_positive] = 1.0
    target[~any_positive & ~all_nan] = 0.0   # at least one "No" answer, none positive
    # all_nan rows remain NaN

    return target


def _build_target_diabetes(df: pd.DataFrame) -> pd.Series:
    """
    TARGET 2: Diabetes Mellitus (ADA Multi-Criteria Definition)
    ============================================================
    Definition (from MODEL_V2_DESIGN.md Section 2.2):
        Target_DM = 1 iff (hba1c >= 6.5) OR (fasting_glucose >= 126)
                          OR (DIQ010 = 1) OR (DIQ050 = 1) OR (DIQ070 = 1)

    hba1c          = LBXGH (HbA1c %) — NHANES routine lab
    fasting_glucose= LBXGLU (fasting plasma glucose mg/dL) — fasting subsample
    DIQ010         = Self-reported diabetes diagnosis (1=Yes, 2=No)
    DIQ050         = Currently taking insulin (1=Yes, 2=No)
    DIQ070         = Currently taking diabetes pills (1=Yes, 2=No)

    ALL FIVE VARIABLES ARE PROHIBITED AS PREDICTORS IN THE DIABETES MODEL.

    Logic:
    - Cohort: at least one of hba1c / fasting_glucose measured; otherwise NaN.
    - Within the cohort, ANY criterion met: Target = 1, else Target = 0.
    """
    # HbA1c criterion
    hba1c_pos = df["hba1c"] >= 6.5      # NaN → False (safe for |= logic below)

    # Fasting glucose criterion (subsample; many are NaN)
    fg_pos = df["fasting_glucose"] >= 126  # NaN → False

    # Questionnaire criteria
    diq010_pos = df["DIQ010"] == 1       # NaN → False
    diq050_pos = df["DIQ050"] == 1
    diq070_pos = df["DIQ070"] == 1

    any_positive = hba1c_pos | fg_pos | diq010_pos | diq050_pos | diq070_pos

    # Evaluability: at least one criterion has a non-NaN value
    evaluable_cols = [
        df["hba1c"].notna(),
        df["fasting_glucose"].notna(),
        df["DIQ010"].notna(),
        df["DIQ050"].notna(),
        df["DIQ070"].notna(),
    ]
    any_evaluable = evaluable_cols[0]
    for e in evaluable_cols[1:]:
        any_evaluable = any_evaluable | e

    in_cohort = df["hba1c"].notna() | df["fasting_glucose"].notna()

    target = pd.Series(np.nan, index=df.index, name="target_diabetes", dtype="float64")
    target[any_positive] = 1.0
    target[~any_positive & any_evaluable] = 0.0
    target[~in_cohort] = np.nan   # label-ascertainment cohort restriction

    return target


def _build_target_hypertension(df: pd.DataFrame) -> pd.Series:
    """
    TARGET 3: Hypertension — JNC7 Definition
    =========================================
    Definition (from MODEL_V2_DESIGN.md Section 2.3):
        Target_HTN = 1 iff (mean_sbp >= 140) OR (mean_dbp >= 90) OR (BPQ020 = 1)

    This is the JNC 7 hypertension definition:
        - SBP >= 140 mmHg or DBP >= 90 mmHg (measured mean)
        - OR prior physician diagnosis (BPQ020=1)

    This is NOT limited to Stage-2 hypertension; it includes all JNC7
    hypertension (Stage 1 and Stage 2 by that classification).
    It is also NOT the 2017 ACC/AHA definition (which uses SBP >= 130).

    mean_sbp, mean_dbp, BPQ020 ARE PROHIBITED AS PREDICTORS IN THE HTN MODEL.

    Logic:
    - Cohort: at least one valid BP reading (mean_sbp or mean_dbp present); otherwise NaN.
    - Within the cohort, any criterion met: Target = 1, else Target = 0.
    """
    sbp_pos   = df["mean_sbp"] >= 140       # NaN → False
    dbp_pos   = df["mean_dbp"] >= 90        # NaN → False
    diag_pos  = df["BPQ020"] == 1           # NaN → False

    any_positive = sbp_pos | dbp_pos | diag_pos

    sbp_eval  = df["mean_sbp"].notna()
    dbp_eval  = df["mean_dbp"].notna()
    diag_eval = df["BPQ020"].notna()
    any_evaluable = sbp_eval | dbp_eval | diag_eval

    in_cohort = sbp_eval | dbp_eval

    target = pd.Series(np.nan, index=df.index, name="target_hypertension", dtype="float64")
    target[any_positive] = 1.0
    target[~any_positive & any_evaluable] = 0.0
    target[~in_cohort] = np.nan   # label-ascertainment cohort restriction

    return target


def _prev(target: pd.Series, mask: pd.Series) -> dict:
    t = target[mask].dropna()
    return {"n": int(len(t)), "prevalence_pct": round(100.0 * float(t.mean()), 2) if len(t) else None}


def _cohort_audit(df: pd.DataFrame) -> dict:
    """Document the label-ascertainment cohort restriction (C5).

    'unrestricted' re-derives each label without the cohort restriction (any criterion
    evaluable) to show how prevalence depended on missingness of the target-defining
    measurement before the fix.
    """
    dm_lab = df["hba1c"].notna() | df["fasting_glucose"].notna()
    dm_any = (df["hba1c"] >= 6.5) | (df["fasting_glucose"] >= 126) | (df["DIQ010"] == 1) | \
             (df["DIQ050"] == 1) | (df["DIQ070"] == 1)
    dm_eval = dm_lab | df["DIQ010"].notna() | df["DIQ050"].notna() | df["DIQ070"].notna()
    dm_unres = pd.Series(np.where(dm_any, 1.0, np.where(dm_eval, 0.0, np.nan)), index=df.index)

    bp = df["mean_sbp"].notna() | df["mean_dbp"].notna()
    htn_any = (df["mean_sbp"] >= 140) | (df["mean_dbp"] >= 90) | (df["BPQ020"] == 1)
    htn_eval = bp | df["BPQ020"].notna()
    htn_unres = pd.Series(np.where(htn_any, 1.0, np.where(htn_eval, 0.0, np.nan)), index=df.index)

    mode_b_labs = ["total_cholesterol", "hdl_cholesterol", "serum_creatinine", "hemoglobin"]
    any_lab_missing = df[mode_b_labs].isna().any(axis=1)

    return {
        "rule": {
            "target_diabetes": "restricted to participants with hba1c or fasting_glucose measured",
            "target_hypertension": "restricted to participants with >=1 valid BP reading (mean_sbp or mean_dbp)",
            "target_cvd": "unchanged (self-report only)",
        },
        "before_restriction": {
            "target_diabetes": {"glycaemic_lab_present": _prev(dm_unres, dm_lab),
                                "glycaemic_lab_missing": _prev(dm_unres, ~dm_lab)},
            "target_hypertension": {"bp_present": _prev(htn_unres, bp),
                                    "bp_missing": _prev(htn_unres, ~bp)},
        },
        "after_restriction": {
            "target_diabetes": {"cohort_n": _prev(df["target_diabetes"], dm_lab)["n"],
                                "glycaemic_lab_missing_in_cohort": int((~dm_lab & df["target_diabetes"].notna()).sum()),
                                "routine_labs_present": _prev(df["target_diabetes"], ~any_lab_missing),
                                "routine_labs_missing": _prev(df["target_diabetes"], any_lab_missing)},
            "target_hypertension": {"cohort_n": _prev(df["target_hypertension"], bp)["n"],
                                    "bp_missing_in_cohort": int((~bp & df["target_hypertension"].notna()).sum()),
                                    "routine_labs_present": _prev(df["target_hypertension"], ~any_lab_missing),
                                    "routine_labs_missing": _prev(df["target_hypertension"], any_lab_missing)},
            "target_cvd": {"routine_labs_present": _prev(df["target_cvd"], ~any_lab_missing),
                           "routine_labs_missing": _prev(df["target_cvd"], any_lab_missing)},
        },
    }


def construct_targets(
    merged: pd.DataFrame,
    audit_dir: Path = AUDIT_DIR,
) -> pd.DataFrame:
    """
    Construct all three approved targets and append them to the merged DataFrame.

    Parameters
    ----------
    merged    : The harmonised NHANES adult DataFrame (from nhanes_harmonizer)
    audit_dir : Directory for writing the target construction report

    Returns
    -------
    DataFrame with three new columns: target_cvd, target_diabetes, target_hypertension
    """
    audit_dir.mkdir(parents=True, exist_ok=True)

    df = merged.copy()
    n_total = len(df)

    # Build targets
    df["target_cvd"]          = _build_target_cvd(df)
    df["target_diabetes"]     = _build_target_diabetes(df)
    df["target_hypertension"] = _build_target_hypertension(df)

    # -----------------------------------------------------------------------
    # Compute target statistics for the report
    # -----------------------------------------------------------------------
    report: dict = {
        "n_adults_total": n_total,
        "targets": {},
    }

    for tname, source_vars, definition in [
        (
            "target_cvd",
            ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"],
            "MCQ160B=1 OR MCQ160C=1 OR MCQ160D=1 OR MCQ160E=1 OR MCQ160F=1",
        ),
        (
            "target_diabetes",
            ["hba1c", "fasting_glucose", "DIQ010", "DIQ050", "DIQ070"],
            "hba1c>=6.5 OR fasting_glucose>=126 OR DIQ010=1 OR DIQ050=1 OR DIQ070=1 (ADA criteria); "
            "cohort = participants with hba1c OR fasting_glucose measured",
        ),
        (
            "target_hypertension",
            ["mean_sbp", "mean_dbp", "BPQ020"],
            "mean_sbp>=140 OR mean_dbp>=90 OR BPQ020=1 (JNC7 definition); "
            "cohort = participants with >=1 valid oscillometric BP reading",
        ),
    ]:
        col = df[tname]
        n_pos  = int((col == 1).sum())
        n_neg  = int((col == 0).sum())
        n_nan  = int(col.isna().sum())
        n_eval = n_pos + n_neg
        prev   = round(100.0 * n_pos / n_eval, 2) if n_eval > 0 else None

        report["targets"][tname] = {
            "definition": definition,
            "source_variables": source_vars,
            "n_positive": n_pos,
            "n_negative": n_neg,
            "n_undeterminable": n_nan,
            "n_evaluable": n_eval,
            "prevalence_pct": prev,
        }

        log.info(
            "Target %s: Positive=%d (%.1f%%), Negative=%d, Missing=%d",
            tname, n_pos, prev or 0.0, n_neg, n_nan,
        )

    report["cohort_restriction"] = _cohort_audit(df)

    # Write report
    out_path = audit_dir / "nhanes_target_construction.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    log.info("Target construction report written: %s", out_path)

    return df
