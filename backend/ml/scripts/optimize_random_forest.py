"""
optimize_random_forest.py
=========================
Stage 1E-3 — Cross-validated Random Forest optimization

Tunes Pipeline(SimpleImputer(median) -> RandomForestClassifier) for all 6 configurations
with exactly the CV design of Stage 1E-2 (see optimize_models.py):
  - tuning pool = TRAIN + VALIDATION splits, StratifiedKFold(5, shuffle, seed 42),
  - RandomizedSearchCV(n_iter=40, scoring ROC-AUC; PR-AUC recorded), refit on the pool,
  - the TEST split is never loaded and no test metrics are computed.
The final family per configuration is chosen in Stage 1F by mean CV ROC-AUC only.

USAGE (repo root):
    venv\\Scripts\\python.exe backend/ml/scripts/optimize_random_forest.py [--n-iter 40]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import pandas as pd

from backend.ml.scripts.optimize_models import DEFAULT_N_ITER, tune_family, write_report
from backend.ml.scripts.pipeline_common import CONFIGS, EVAL_DIR, load_config_data

log = logging.getLogger("optimize_rf")


def run_stage_1e3(n_iter: int) -> None:
    out_dir = EVAL_DIR / "stage_1e3"
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    records = []
    t0 = time.time()
    for cfg in CONFIGS:
        data = load_config_data(cfg)  # include_test=False: test split never loaded
        log.info("== %s | dev N=%d | features=%d", cfg["config_key"], len(data["y_dev"]), len(data["feature_cols"]))
        rec = tune_family("random_forest", cfg, data, n_iter, "1E-3", models_dir)
        # keep historical file naming (<config>_rf_v2_optimized.joblib)
        src = models_dir / f"{cfg['config_key']}_random_forest_v2_optimized.joblib"
        dst = models_dir / f"{cfg['config_key']}_rf_v2_optimized.joblib"
        src.replace(dst)
        rec["model_file"] = rec["model_file"].replace("_random_forest_v2_optimized", "_rf_v2_optimized")
        records.append(rec)
    (out_dir / "random_forest_optimization_results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("feature_cols", "best_params")} for r in records]) \
        .to_csv(out_dir / "random_forest_comparison.csv", index=False)
    write_report(out_dir / "RANDOM_FOREST_STAGE_1E3_REPORT.md", "Stage 1E-3 — CV Random Forest optimization",
                 records, n_iter, [f"Total wall-clock: {time.time() - t0:.0f}s", ""])
    log.info("Stage 1E-3 complete in %.0fs", time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-iter", type=int, default=DEFAULT_N_ITER)
    run_stage_1e3(ap.parse_args().n_iter)
