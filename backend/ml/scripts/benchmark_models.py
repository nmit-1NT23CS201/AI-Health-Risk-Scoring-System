"""
benchmark_models.py
===================
Stage 1D — Participant-level splits + untuned baseline benchmark (VALIDATION ONLY)

1. Frozen splits. For each target a 70/15/15 participant-level split stratified on the
   target (seed 42) is written to
       backend/ml/data/processed/nhanes_2021_2023/splits/{target}_splits.csv
   (columns: SEQN, target_{target}, split in {train, validation, test}).
   Existing split files are NEVER overwritten unless ``--regenerate-splits`` is passed.
   If a split file is missing it is created. Every run verifies that the split files
   cover exactly the rows of the processed parquet files.

2. Baselines. Untuned Logistic Regression / Random Forest / HistGradientBoosting
   (default and class-balanced) are fitted on TRAIN and reported on VALIDATION only.
   The test split is not loaded by this script. These baselines are descriptive;
   the final model family is selected in Stage 1F by cross-validated ROC-AUC of the
   tuned candidates from Stages 1E-2/1E-3 (never by test metrics).

USAGE (repo root):
    venv\\Scripts\\python.exe backend/ml/scripts/benchmark_models.py
    venv\\Scripts\\python.exe backend/ml/scripts/benchmark_models.py --regenerate-splits
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.ml.scripts.pipeline_common import (
    CONFIGS,
    OUTPUTS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    SPLITS_DIR,
    TARGETS,
    load_config_data,
    repo_rel,
    validation_metrics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("benchmark_models")

OUTPUT_DIR = OUTPUTS_DIR / "model_v2_baseline"
MODELS_DIR = OUTPUT_DIR / "models"
FI_DIR = OUTPUT_DIR / "feature_importance"


# ─── Splits ──────────────────────────────────────────────────────────────────
def _split_frame(target: str) -> pd.DataFrame:
    tcol = f"target_{target}"
    df = pd.read_parquet(PROCESSED_DIR / f"nhanes_{target}_mode_a.parquet").dropna(subset=[tcol])
    seqns = df[["SEQN", tcol]]
    train, temp = train_test_split(seqns, test_size=0.30, random_state=RANDOM_STATE, stratify=seqns[tcol])
    val, test = train_test_split(temp, test_size=0.50, random_state=RANDOM_STATE, stratify=temp[tcol])
    out = pd.DataFrame({"SEQN": df["SEQN"].to_numpy(), tcol: df[tcol].to_numpy(), "split": "train"})
    out.loc[out["SEQN"].isin(val["SEQN"]), "split"] = "validation"
    out.loc[out["SEQN"].isin(test["SEQN"]), "split"] = "test"
    return out


def ensure_splits(regenerate: bool) -> dict[str, dict[str, int]]:
    """Create missing split files; overwrite existing ones only when ``regenerate`` is True."""
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, int]] = {}
    for target in TARGETS:
        path = SPLITS_DIR / f"{target}_splits.csv"
        if path.exists() and not regenerate:
            log.info("Split file exists, NOT overwriting (pass --regenerate-splits to rebuild): %s", repo_rel(path))
        else:
            if path.exists():
                log.warning("--regenerate-splits: overwriting %s", repo_rel(path))
            _split_frame(target).to_csv(path, index=False)
            log.info("Wrote %s", repo_rel(path))
        splits = pd.read_csv(path)
        # Coverage check: every processed row of BOTH modes must have exactly one split.
        for mode in ("mode_a", "mode_b"):
            tcol = f"target_{target}"
            df = pd.read_parquet(PROCESSED_DIR / f"nhanes_{target}_{mode}.parquet").dropna(subset=[tcol])
            if set(df["SEQN"]) != set(splits["SEQN"]) or splits["SEQN"].duplicated().any():
                raise RuntimeError(
                    f"{path.name} does not match nhanes_{target}_{mode}.parquet "
                    "(processed data changed?). Re-run with --regenerate-splits deliberately."
                )
        summary[target] = {k: int(v) for k, v in splits["split"].value_counts().items()}
        log.info("  %s: %s", target, summary[target])
    return summary


# ─── Baselines ───────────────────────────────────────────────────────────────
def get_models() -> dict:
    def lr(cw=None):
        return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=2000, class_weight=cw, random_state=RANDOM_STATE))])

    def rf(cw=None):
        return Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("clf", RandomForestClassifier(n_estimators=300, class_weight=cw, n_jobs=-1,
                                                        random_state=RANDOM_STATE))])

    return {
        "logistic_regression": lr(),
        "logistic_regression_balanced": lr("balanced"),
        "random_forest": rf(),
        "random_forest_balanced": rf("balanced"),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        "hist_gradient_boosting_balanced": HistGradientBoostingClassifier(class_weight="balanced",
                                                                          random_state=RANDOM_STATE),
    }


def feature_importance(model, name: str, feats: list[str], X_val, y_val) -> pd.DataFrame:
    if name.startswith("logistic_regression"):
        imp = np.abs(model.named_steps["clf"].coef_[0])
    elif name.startswith("random_forest"):
        imp = model.named_steps["clf"].feature_importances_
    else:
        imp = permutation_importance(model, X_val, y_val, n_repeats=5, random_state=RANDOM_STATE,
                                     n_jobs=-1, scoring="roc_auc").importances_mean
    return pd.DataFrame({"feature": feats, "importance": imp}).sort_values("importance", ascending=False)


def plot_validation_curves(key: str, res: dict, y_val: np.ndarray) -> None:
    for kind in ("roc", "pr", "calibration"):
        plt.figure(figsize=(8, 6))
        for name, r in res.items():
            p = r["val_probs"]
            if kind == "roc":
                fpr, tpr, _ = roc_curve(y_val, p)
                plt.plot(fpr, tpr, label=f"{name} (AUC={r['m']['roc_auc']:.3f})")
            elif kind == "pr":
                pr, rc, _ = precision_recall_curve(y_val, p)
                plt.plot(rc, pr, label=f"{name} (AP={r['m']['pr_auc']:.3f})")
            else:
                t, pp = calibration_curve(y_val, p, n_bins=10)
                plt.plot(pp, t, marker="o", label=f"{name} (Brier={r['m']['brier']:.4f})")
        if kind != "pr":
            plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
        plt.title(f"{kind.upper()} (validation) — {key}")
        plt.legend(fontsize=7)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{key}_{kind}.png", dpi=150)
        plt.close()


def run_stage_1d(regenerate_splits: bool) -> None:
    for d in (OUTPUT_DIR, MODELS_DIR, FI_DIR):
        d.mkdir(parents=True, exist_ok=True)
    split_summary = ensure_splits(regenerate_splits)

    rows = []
    for cfg in CONFIGS:
        key = cfg["config_key"]
        data = load_config_data(cfg)  # train + validation only
        feats = data["feature_cols"]
        log.info("== %s | features=%d train=%d val=%d", key, len(feats), len(data["y_train"]), len(data["y_val"]))
        res = {}
        for name, model in get_models().items():
            model.fit(data["X_train"], data["y_train"])
            joblib.dump(model, MODELS_DIR / f"{key}_{name}.joblib")
            p = model.predict_proba(data["X_val"])[:, 1]
            m = validation_metrics(data["y_val"], p)
            res[name] = {"val_probs": p, "m": m}
            feature_importance(model, name, feats, data["X_val"], data["y_val"]).head(15).to_csv(
                FI_DIR / f"{key}_{name}_top15_fi.csv", index=False)
            rows.append({"target": cfg["target_name"], "mode": cfg["mode"], "model": name,
                         "train_n": len(data["y_train"]), "validation_n": len(data["y_val"]),
                         **{f"{k}_validation": v for k, v in m.items()}})
            log.info("  %-32s val ROC=%.4f PR=%.4f Brier=%.4f", name, m["roc_auc"], m["pr_auc"], m["brier"])
        plot_validation_curves(key, res, data["y_val"])

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "benchmark_results.csv", index=False)

    md = ["# Model V2 Baseline Benchmark Summary (Stage 1D)\n",
          "Untuned baselines fitted on TRAIN and evaluated on VALIDATION only (threshold 0.50 for "
          "recall/specificity). The test split is not used in this stage. These numbers are descriptive; "
          "final model families are selected in Stage 1F by 5-fold CV ROC-AUC of the tuned candidates.\n"]
    for cfg in CONFIGS:
        sub = df[(df["target"] == cfg["target_name"]) & (df["mode"] == cfg["mode"])]
        sub = sub.sort_values("roc_auc_validation", ascending=False)
        md.append(f"\n## {cfg['config_key']}\n\n| Model | Val ROC-AUC | Val PR-AUC | Val Brier | Val Recall@0.5 | Val Spec@0.5 |\n|---|---|---|---|---|---|")
        for _, r in sub.iterrows():
            md.append(f"| {r['model']} | {r['roc_auc_validation']:.4f} | {r['pr_auc_validation']:.4f} | "
                      f"{r['brier_validation']:.4f} | {r['recall_validation']:.4f} | {r['specificity_validation']:.4f} |")
    (OUTPUT_DIR / "benchmark_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    manifest = {
        "stage": "1D",
        "random_state": RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
        "evaluation": "validation split only; test split not loaded",
        "splits": {t: {"file": repo_rel(SPLITS_DIR / f"{t}_splits.csv"), "counts": c}
                   for t, c in split_summary.items()},
        "configs": [c["config_key"] for c in CONFIGS],
    }
    (OUTPUT_DIR / "EXPERIMENT_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("Stage 1D complete.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regenerate-splits", action="store_true",
                    help="Deliberately overwrite the frozen split CSVs (seed 42, stratified 70/15/15).")
    run_stage_1d(ap.parse_args().regenerate_splits)
