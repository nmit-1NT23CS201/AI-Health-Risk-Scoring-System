"""
benchmark_xgboost.py
====================
Stage 1E-1 — Untuned XGBoost baselines (VALIDATION ONLY)

Fits XGBoost (default and scale_pos_weight-balanced, weight computed from TRAIN only) on
the frozen TRAIN split of each of the 6 configurations and reports VALIDATION metrics next
to the Stage 1D baselines. The test split is not loaded. These numbers are descriptive;
the final family per configuration is chosen in Stage 1F by the 5-fold CV ROC-AUC of the
tuned candidates (Stages 1E-2 / 1E-3).

USAGE (repo root):
    venv\\Scripts\\python.exe backend/ml/scripts/benchmark_xgboost.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import joblib
import pandas as pd
import sklearn
import xgboost as xgb

from backend.ml.scripts.pipeline_common import (
    CONFIGS,
    OUTPUTS_DIR,
    RANDOM_STATE,
    load_config_data,
    validation_metrics,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    datefmt="%H:%M:%S", handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger("benchmark_xgboost")

STAGE_1D_CSV = OUTPUTS_DIR / "model_v2_baseline" / "benchmark_results.csv"
OUTPUT_DIR = OUTPUTS_DIR / "model_v2_xgboost_baseline"
MODELS_DIR = OUTPUT_DIR / "models"

BASE_PARAMS = dict(objective="binary:logistic", eval_metric="logloss", n_estimators=100, max_depth=6,
                   learning_rate=0.3, random_state=RANDOM_STATE, n_jobs=-1)


def run_stage_1e1() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df_1d = pd.read_csv(STAGE_1D_CSV) if STAGE_1D_CSV.exists() else None
    rows, comp = [], []
    for cfg in CONFIGS:
        key = cfg["config_key"]
        data = load_config_data(cfg)  # train + validation only
        y_tr = data["y_train"]
        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
        variants = {"xgboost_default": xgb.XGBClassifier(**BASE_PARAMS),
                    "xgboost_balanced": xgb.XGBClassifier(**BASE_PARAMS, scale_pos_weight=spw)}
        best = None
        for name, model in variants.items():
            model.fit(data["X_train"], y_tr)
            joblib.dump(model, MODELS_DIR / f"{key}_{name}.joblib")
            m = validation_metrics(data["y_val"], model.predict_proba(data["X_val"])[:, 1])
            rows.append({"target": cfg["target_name"], "mode": cfg["mode"], "model": name,
                         "train_n": len(y_tr), "validation_n": len(data["y_val"]),
                         "scale_pos_weight": spw if "balanced" in name else 1.0,
                         **{f"{k}_validation": v for k, v in m.items()}})
            log.info("%s %-18s val ROC=%.4f PR=%.4f", key, name, m["roc_auc"], m["pr_auc"])
            if best is None or m["roc_auc"] > best[1]["roc_auc"]:
                best = (name, m)
        row = {"target": cfg["target_name"], "mode": cfg["mode"], "xgb_variant": best[0],
               "xgb_val_roc_auc": best[1]["roc_auc"], "xgb_val_pr_auc": best[1]["pr_auc"]}
        if df_1d is not None:
            sub = df_1d[(df_1d["target"] == cfg["target_name"]) & (df_1d["mode"] == cfg["mode"])]
            b = sub.sort_values("roc_auc_validation", ascending=False).iloc[0]
            row.update({"stage1d_best_model": b["model"], "stage1d_val_roc_auc": b["roc_auc_validation"],
                        "stage1d_val_pr_auc": b["pr_auc_validation"]})
        comp.append(row)

    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "xgboost_benchmark_results.csv", index=False)
    md = ["# Stage 1E-1 — XGBoost baseline vs Stage 1D (validation only)\n",
          "Untuned XGBoost fitted on TRAIN, evaluated on VALIDATION. The test split is not used here. "
          "No model-family decision is made in this stage.\n",
          "| Config | Stage 1D best (val ROC) | Val ROC-AUC | Best XGB variant | XGB Val ROC-AUC | XGB Val PR-AUC |",
          "|---|---|---|---|---|---|"]
    for r in comp:
        md.append(f"| {r['target']}_{r['mode']} | {r.get('stage1d_best_model', 'n/a')} | "
                  f"{r.get('stage1d_val_roc_auc', float('nan')):.4f} | {r['xgb_variant']} | "
                  f"{r['xgb_val_roc_auc']:.4f} | {r['xgb_val_pr_auc']:.4f} |")
    text = "\n".join(md) + "\n"
    (OUTPUT_DIR / "xgboost_comparison_with_stage1d.md").write_text(text, encoding="utf-8")
    (OUTPUT_DIR / "STAGE_1E1_REPORT.md").write_text(text, encoding="utf-8")
    (OUTPUT_DIR / "xgboost_experiment_manifest.json").write_text(json.dumps({
        "stage": "1E-1", "random_state": RANDOM_STATE, "sklearn_version": sklearn.__version__,
        "xgboost_version": xgb.__version__, "evaluation": "validation split only; test split not loaded",
        "xgboost_baseline_params": {k: v for k, v in BASE_PARAMS.items() if k != "n_jobs"},
        "comparison_summary": comp,
    }, indent=2, default=float), encoding="utf-8")
    log.info("Stage 1E-1 complete.")


if __name__ == "__main__":
    run_stage_1e1()
