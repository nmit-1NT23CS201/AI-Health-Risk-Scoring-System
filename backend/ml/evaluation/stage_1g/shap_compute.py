"""
shap_compute.py
================
Computes mean(|SHAP value|) global feature importance for the six final V2
disease-mode models and writes shap_global_values.csv / shap_global_values.json.

METHOD
1. Configs (model name, feature list/order, artifact path) are read from
   backend/ml/evaluation/stage_1f/stage_1f_results.json — nothing is hard-coded.
2. SHAP explains the base classifier inside the calibrated artifact
   (CalibratedClassifierCV -> calibrated_classifiers_[0] -> FrozenEstimator -> base),
   i.e. before the monotonic sigmoid calibration. Values are in the base model's
   output space (log-odds for LR/XGBoost/HGB, probability for Random Forest), so
   magnitudes are comparable within a panel, not across panels.
3. Pipelines (imputer[/scaler] -> classifier) are split: the fitted preprocessing is
   applied to the raw predictors and the final step is explained; feature names are
   preserved 1:1 (no one-hot or indicator columns).
4. Explained rows: the held-out test split (the population on which the paper reports
   performance). Tree models use TreeExplainer (no background needed).
   LinearExplainer's background/reference sample is drawn from the TRAINING split
   (200 rows, seed 42) — never from the test split.

OUTPUTS
  shap_global_values.csv   (target, mode, model_name, feature, mean_abs_shap, rank, n_test)
  shap_global_values.json  (same records; 6 pipelines x top 10 features)
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

try:
    import shap
except ImportError:
    sys.exit("Missing dependency: shap")

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[3]
BACKEND_DIR = REPO_ROOT / "backend"
PROCESSED_DIR = BACKEND_DIR / "ml" / "data" / "processed" / "nhanes_2021_2023"
SPLITS_DIR = PROCESSED_DIR / "splits"
RESULTS_JSON = BACKEND_DIR / "ml" / "evaluation" / "stage_1f" / "stage_1f_results.json"

TOP_N = 10
BACKGROUND_SAMPLE = 200
RANDOM_STATE = 42
TARGET_LABEL = {"cvd": "CVD", "diabetes": "Diabetes", "hypertension": "Hypertension"}


def extract_base_estimator(model):
    """Unwrap CalibratedClassifierCV -> calibrated_classifiers_[0] -> FrozenEstimator -> base (or return bare estimator)."""
    if not hasattr(model, "calibrated_classifiers_"):
        return model
    cc = model.calibrated_classifiers_[0]
    est = cc.estimator
    while type(est).__name__ == "FrozenEstimator":
        est = est.estimator
    return est


def load_split(rec: dict, split: str) -> pd.DataFrame:
    disease = rec["target"]
    tcol = f"target_{disease}"
    df = pd.read_parquet(PROCESSED_DIR / f"nhanes_{rec['config_key']}.parquet").dropna(subset=[tcol])
    splits = pd.read_csv(SPLITS_DIR / f"{disease}_splits.csv")
    seqns = set(splits.loc[splits["split"] == split, "SEQN"])
    return df[df["SEQN"].isin(seqns)][rec["features"]].copy()


def compute_one(rec: dict) -> list[dict]:
    model = joblib.load(BACKEND_DIR.joinpath(*Path(rec["artifact_paths"]["joblib"]).parts))
    est = extract_base_estimator(model)
    X_test = load_split(rec, "test")
    if isinstance(est, Pipeline):
        pre, clf = est[:-1], est[-1]
        transform = pre.transform
    else:
        clf, transform = est, (lambda X: X)
    X_in = transform(X_test)
    print(f"[RUN ] {rec['config_key']}: {type(clf).__name__} | test rows {len(X_test)} | features {len(rec['features'])}")

    if isinstance(clf, LogisticRegression):
        X_train = load_split(rec, "train")
        bg = shap.sample(transform(X_train), min(BACKGROUND_SAMPLE, len(X_train)), random_state=RANDOM_STATE)
        masker = shap.maskers.Independent(bg, max_samples=len(bg))  # default would subsample to 100
        sv = shap.LinearExplainer(clf, masker).shap_values(X_in)
    else:
        sv = shap.TreeExplainer(clf).shap_values(X_in)
    if isinstance(sv, list):
        sv = sv[1] if len(sv) > 1 else sv[0]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]

    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(-mean_abs)[:TOP_N]
    return [dict(target=TARGET_LABEL[rec["target"]], mode=rec["mode"].split("_")[-1].upper(),
                 model_name=rec["model_name"], feature=rec["features"][i], mean_abs_shap=float(mean_abs[i]),
                 rank=r, n_test=len(X_test)) for r, i in enumerate(order, start=1)]


def main():
    results = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"]
    rows = [row for rec in results for row in compute_one(rec)]
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "shap_global_values.csv", index=False)
    (OUT_DIR / "shap_global_values.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {len(df)} rows across {df.groupby(['target', 'mode']).ngroups} pipelines.")
    if len(df) != 6 * TOP_N:
        print("WARNING: expected exactly 60 rows.")


if __name__ == "__main__":
    main()
