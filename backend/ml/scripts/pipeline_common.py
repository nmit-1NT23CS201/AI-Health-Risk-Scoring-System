"""
pipeline_common.py
==================
Shared constants and helpers for the offline training stages (1D, 1E-1, 1E-2, 1E-3, 1F).

- All paths are anchored to the repository root via ``__file__`` (no cwd dependence).
- The leakage guard is built from the prohibited-variable lists in
  ``nhanes_quality_checks`` (the single source of truth) plus every target and
  survey-design column, and ships with a self-test proving that it fires.
- ``load_config_data`` enforces the test-set quarantine: the test split is only
  returned when the caller passes ``include_test=True`` (Stage 1F, once, at the end).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.ml.scripts.nhanes_quality_checks import (
    CVD_PROHIBITED,
    DM_PROHIBITED,
    HTN_PROHIBITED,
    SURVEY_VARS,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = REPO_ROOT / "backend"
ML_DIR = BACKEND_DIR / "ml"
PROCESSED_DIR = ML_DIR / "data" / "processed" / "nhanes_2021_2023"
SPLITS_DIR = PROCESSED_DIR / "splits"
EVAL_DIR = ML_DIR / "evaluation"
OUTPUTS_DIR = BACKEND_DIR / "outputs"

RANDOM_STATE = 42
TARGETS = ("cvd", "diabetes", "hypertension")
MODES = ("mode_a", "mode_b")

# Identifier + survey-design columns: never predictors.
NON_PREDICTOR_COLS: tuple[str, ...] = ("SEQN", *SURVEY_VARS)
ALL_TARGET_COLS: tuple[str, ...] = tuple(f"target_{t}" for t in TARGETS)

PROHIBITED_BY_TARGET: dict[str, list[str]] = {
    "cvd": CVD_PROHIBITED,
    "diabetes": DM_PROHIBITED,
    "hypertension": HTN_PROHIBITED,
}

CONFIGS: list[dict[str, str]] = [
    {
        "target_name": t,
        "target_col": f"target_{t}",
        "mode": m,
        "config_key": f"{t}_{m}",
        "file": f"nhanes_{t}_{m}.parquet",
        "split_file": f"{t}_splits.csv",
    }
    for t in TARGETS
    for m in MODES
]


# ─── Leakage guard ───────────────────────────────────────────────────────────
def leakage_exclusions(target_name: str) -> set[str]:
    """Every column name that must never appear among the predictors for ``target_name``."""
    return (
        set(PROHIBITED_BY_TARGET[target_name])
        | set(NON_PREDICTOR_COLS)
        | set(ALL_TARGET_COLS)
    )


def assert_no_leakage(features: list[str], target_name: str, target_col: str | None = None) -> None:
    """Raise ValueError if any feature is a prohibited, target or survey-design column."""
    excl = {x.lower() for x in leakage_exclusions(target_name)}
    if target_col:
        excl.add(target_col.lower())
    leaked = [f for f in features if f.lower() in excl or f.lower().startswith("target_")]
    if leaked:
        raise ValueError(f"LEAKAGE DETECTED in {target_name}: {leaked}")


def leakage_guard_self_test() -> None:
    """Prove that the guard fires for every prohibited/target/survey column of every target."""
    for t in TARGETS:
        for bad in sorted(leakage_exclusions(t)):
            try:
                assert_no_leakage(["age", bad], t)
            except ValueError:
                continue
            raise AssertionError(f"leakage guard did not fire for {t}: {bad}")
    # Target-defining measurements in the deployed feature vocabulary, explicitly.
    for t, bad in [("diabetes", "hba1c"), ("diabetes", "fasting_glucose"),
                   ("hypertension", "mean_sbp"), ("hypertension", "mean_dbp")]:
        try:
            assert_no_leakage(["age", bad], t)
        except ValueError:
            continue
        raise AssertionError(f"leakage guard did not fire for {t}: {bad}")
    assert_no_leakage(["age", "bmi", "mean_sbp"], "cvd")  # allowed: must not raise


# ─── Data loading ────────────────────────────────────────────────────────────
def feature_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    return [c for c in df.columns if c not in NON_PREDICTOR_COLS and c != target_col]


def load_config_data(cfg: dict[str, str], include_test: bool = False) -> dict[str, Any]:
    """Load one config's processed parquet joined to its frozen split file.

    Returns dict with feature_cols, X_train/y_train, X_val/y_val, X_dev/y_dev (train+val),
    and only if ``include_test`` X_test/y_test.
    """
    target_col = cfg["target_col"]
    df = pd.read_parquet(PROCESSED_DIR / cfg["file"])
    df = df.dropna(subset=[target_col]).copy()
    splits = pd.read_csv(SPLITS_DIR / cfg["split_file"])
    split_of = dict(zip(splits["SEQN"], splits["split"]))
    df["_split"] = df["SEQN"].map(split_of)
    if df["_split"].isna().any():
        raise RuntimeError(
            f"{cfg['config_key']}: {int(df['_split'].isna().sum())} rows have no split assignment; "
            "regenerate splits with benchmark_models.py --regenerate-splits"
        )

    feats = feature_columns(df.drop(columns=["_split"]), target_col)
    assert_no_leakage(feats, cfg["target_name"], target_col)

    out: dict[str, Any] = {"feature_cols": feats}
    parts = {"train": "train", "val": "validation"}
    if include_test:
        parts["test"] = "test"
    for short, name in parts.items():
        d = df[df["_split"] == name]
        out[f"X_{short}"] = d[feats]
        out[f"y_{short}"] = d[target_col].to_numpy().astype(int)
        out[f"seqn_{short}"] = d["SEQN"].to_numpy()
    dev = df[df["_split"].isin(["train", "validation"])]
    out["X_dev"] = dev[feats]
    out["y_dev"] = dev[target_col].to_numpy().astype(int)
    return out


# ─── Misc ────────────────────────────────────────────────────────────────────
def backend_rel(path: Path) -> str:
    """Backend-relative path with forward slashes (as stored in results JSON files)."""
    return Path(path).resolve().relative_to(BACKEND_DIR).as_posix()


def repo_rel(path: Path) -> str:
    return Path(path).resolve().relative_to(REPO_ROOT).as_posix()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validation_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Ranking / calibration / thresholded metrics (used for VALIDATION-only reporting in 1D/1E-1)."""
    from sklearn.metrics import (
        average_precision_score, brier_score_loss, confusion_matrix, log_loss, roc_auc_score,
    )
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-7, 1 - 1e-7))),
        "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
