"""
optimize_models.py
==================
Stage 1E-2 — Cross-validated hyperparameter optimization (LR, HGB, XGBoost)

For EVERY one of the 6 configurations, three model families are tuned:
  logistic_regression     Pipeline(SimpleImputer(median) -> StandardScaler -> LogisticRegression)
  hist_gradient_boosting  HistGradientBoostingClassifier (native NaN handling)
  xgboost                 XGBClassifier (native NaN handling)
(Random Forest is tuned the same way in Stage 1E-3, optimize_random_forest.py.)

CV DESIGN
  - Tuning pool ("dev") = frozen TRAIN + VALIDATION splits (85% of the cohort). The
    validation split is therefore seen during tuning; Stage 1F later refits the chosen
    configuration on TRAIN only and fits the calibrator on VALIDATION (documented
    limitation: validation is not fully independent of hyperparameter choice).
  - RandomizedSearchCV, StratifiedKFold(5, shuffle, seed 42), scoring = ROC-AUC
    (PR-AUC recorded as secondary), refit on the full dev pool.
  - All preprocessing lives inside the estimator, so it is fitted within CV folds.
  - The TEST split is never loaded here. No test metrics are computed in this stage.
  - Model-family selection happens in Stage 1F using ONLY the mean CV ROC-AUC recorded
    here and in Stage 1E-3.

USAGE (repo root):
    venv\\Scripts\\python.exe backend/ml/scripts/optimize_models.py [--n-iter 40]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import joblib
import numpy as np
import sklearn
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.ml.scripts.pipeline_common import (
    CONFIGS,
    EVAL_DIR,
    RANDOM_STATE,
    backend_rel,
    load_config_data,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    datefmt="%H:%M:%S", handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger("optimize_models")

CV_FOLDS = 5
DEFAULT_N_ITER = 40

FAMILY_LABELS = {
    "logistic_regression": "Logistic Regression",
    "hist_gradient_boosting": "HistGradientBoosting",
    "xgboost": "XGBoost",
    "random_forest": "Optimized Random Forest",
}


# ─── Estimators & search spaces ──────────────────────────────────────────────
def make_estimator(family: str):
    if family == "logistic_regression":
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                         ("clf", LogisticRegression(random_state=RANDOM_STATE))])
    if family == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=RANDOM_STATE, early_stopping=False)
    if family == "xgboost":
        return xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                                 random_state=RANDOM_STATE, n_jobs=1)
    if family == "random_forest":
        return Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1))])
    raise ValueError(family)


def param_space(family: str, y_dev: np.ndarray) -> list[dict]:
    if family == "logistic_regression":
        base = {"clf__C": [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0],
                "clf__solver": ["lbfgs", "liblinear"], "clf__max_iter": [2000]}
        return [{**base, "clf__class_weight": [None]}, {**base, "clf__class_weight": ["balanced"]}]
    if family == "hist_gradient_boosting":
        base = {"learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2, 0.3], "max_iter": [100, 200, 300, 500],
                "max_leaf_nodes": [15, 31, 63, 127], "min_samples_leaf": [10, 20, 30, 50],
                "l2_regularization": [0.0, 0.01, 0.1, 1.0, 10.0]}
        return [{**base, "class_weight": [None]}, {**base, "class_weight": ["balanced"]}]
    if family == "xgboost":
        spw = float((y_dev == 0).sum() / max((y_dev == 1).sum(), 1))
        base = {"n_estimators": [100, 200, 300, 500], "max_depth": [3, 4, 5, 6, 7],
                "learning_rate": [0.01, 0.05, 0.1, 0.2, 0.3], "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
                "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0], "min_child_weight": [1, 3, 5, 10],
                "reg_lambda": [0.1, 1.0, 5.0, 10.0]}
        return [{**base, "scale_pos_weight": [1.0]}, {**base, "scale_pos_weight": [round(spw, 4)]}]
    if family == "random_forest":
        base = {"clf__n_estimators": [300, 500, 800], "clf__max_depth": [None, 8, 12, 16, 20],
                "clf__min_samples_split": [2, 5, 10], "clf__min_samples_leaf": [1, 2, 5, 10],
                "clf__max_features": ["sqrt", "log2", 0.5, 0.8]}
        return [{**base, "clf__class_weight": [cw]} for cw in (None, "balanced", "balanced_subsample")]
    raise ValueError(family)


def tune_family(family: str, cfg: dict, data: dict, n_iter: int, stage: str, models_dir: Path) -> dict:
    """Randomized CV search on the dev pool (train+validation). Never touches the test split."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    X_dev, y_dev = data["X_dev"], data["y_dev"]
    t0 = time.time()
    search = RandomizedSearchCV(
        estimator=make_estimator(family), param_distributions=param_space(family, y_dev), n_iter=n_iter,
        cv=cv, scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"}, refit="roc_auc",
        n_jobs=-1, random_state=RANDOM_STATE, error_score="raise",
    )
    search.fit(X_dev, y_dev)
    i = search.best_index_
    res = search.cv_results_
    path = models_dir / f"{cfg['config_key']}_{family}_v2_optimized.joblib"
    joblib.dump(search.best_estimator_, path)
    rec = {
        "stage": stage,
        "target": cfg["target_name"],
        "mode": cfg["mode"],
        "config_key": cfg["config_key"],
        "candidate": family,
        "model_name": FAMILY_LABELS[family],
        "dev_n": int(len(y_dev)),
        "dev_n_pos": int(y_dev.sum()),
        "n_features": len(data["feature_cols"]),
        "feature_cols": data["feature_cols"],
        "cv_folds": CV_FOLDS,
        "n_iter_search": n_iter,
        "mean_cv_roc_auc": float(res["mean_test_roc_auc"][i]),
        "std_cv_roc_auc": float(res["std_test_roc_auc"][i]),
        "mean_cv_pr_auc": float(res["mean_test_pr_auc"][i]),
        "std_cv_pr_auc": float(res["std_test_pr_auc"][i]),
        "best_params": {str(k): (v if isinstance(v, (int, float, str, type(None))) else str(v))
                        for k, v in search.best_params_.items()},
        "model_file": backend_rel(path),
        "elapsed_s": round(time.time() - t0, 1),
        "random_state": RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgb.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    log.info("  %-24s CV ROC-AUC=%.4f±%.4f  CV PR-AUC=%.4f  (%.0fs)  %s", family, rec["mean_cv_roc_auc"],
             rec["std_cv_roc_auc"], rec["mean_cv_pr_auc"], rec["elapsed_s"], rec["best_params"])
    return rec


def write_report(path: Path, title: str, records: list[dict], n_iter: int, extra: list[str] | None = None) -> None:
    lines = [f"# {title}", "",
             f"- scikit-learn `{sklearn.__version__}`, XGBoost `{xgb.__version__}`, seed {RANDOM_STATE}",
             f"- RandomizedSearchCV n_iter={n_iter}, StratifiedKFold({CV_FOLDS}, shuffle, seed {RANDOM_STATE}), "
             "scoring ROC-AUC (PR-AUC recorded), refit on the dev pool.",
             "- Tuning pool = TRAIN + VALIDATION splits. The TEST split was not loaded and no test metrics "
             "were computed in this stage.",
             "- The final model family per configuration is selected in Stage 1F by the highest mean CV "
             "ROC-AUC across Stage 1E-2 and Stage 1E-3 candidates.", ""]
    lines += extra or []
    lines += ["| Config | Candidate | CV ROC-AUC | CV PR-AUC | Best params |", "|---|---|---|---|---|"]
    for r in records:
        params = ", ".join(f"{k.replace('clf__', '')}={v}" for k, v in r["best_params"].items())
        lines.append(f"| {r['config_key']} | {r['candidate']} | {r['mean_cv_roc_auc']:.4f} ± "
                     f"{r['std_cv_roc_auc']:.4f} | {r['mean_cv_pr_auc']:.4f} ± {r['std_cv_pr_auc']:.4f} | {params} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_stage_1e2(n_iter: int) -> None:
    out_dir = EVAL_DIR / "stage_1e2"
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    records = []
    t0 = time.time()
    for cfg in CONFIGS:
        data = load_config_data(cfg)  # include_test=False: test split never loaded
        log.info("== %s | dev N=%d (pos=%d) | features=%d", cfg["config_key"], len(data["y_dev"]),
                 int(data["y_dev"].sum()), len(data["feature_cols"]))
        for fam in ("logistic_regression", "hist_gradient_boosting", "xgboost"):
            records.append(tune_family(fam, cfg, data, n_iter, "1E-2", models_dir))
    (out_dir / "stage_1e2_results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    import pandas as pd
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("feature_cols", "best_params")} for r in records]) \
        .to_csv(out_dir / "stage_1e2_comparison.csv", index=False)
    write_report(out_dir / "stage_1e2_report.md", "Stage 1E-2 — CV hyperparameter optimization (LR / HGB / XGBoost)",
                 records, n_iter, [f"Total wall-clock: {time.time() - t0:.0f}s", ""])
    log.info("Stage 1E-2 complete in %.0fs", time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-iter", type=int, default=DEFAULT_N_ITER)
    run_stage_1e2(ap.parse_args().n_iter)
