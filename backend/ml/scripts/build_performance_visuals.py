"""Precompute the chart data behind the Model performance page (``GET /v2/model-visuals``).

USAGE (from the repository root):
    python -m backend.ml.scripts.build_performance_visuals

READ-ONLY with respect to every model artifact and result file. It:
  1. loads the six locked models through ``load_registry`` (same SHA-256 checks as the API);
  2. scores each model's held-out TEST split (the split the paper metrics were computed on);
  3. derives ROC points, risk-score histograms per class, a decile reliability diagram and the
     confusion counts at the locked threshold, plus the global SHAP ranking from Stage 1G;
  4. verifies that ROC-AUC, PR-AUC, Brier score, ECE and TP/FP/FN/TN recomputed here match
     ``stage_1f_results.json`` and refuses to write anything if they do not;
  5. writes ``backend/api/v2/assets/performance_visuals.json`` (aggregates only, no individual rows).
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

from backend.api.v2 import config
from backend.api.v2.registry import ModelBundle, load_registry, sha256_file, text_fingerprint

OUT_PATH = config.ASSETS_DIR / "performance_visuals.json"
PROCESSED_DIR = config.BACKEND_DIR / "ml" / "data" / "processed" / "nhanes_2021_2023"
SHAP_GLOBAL_JSON = config.BACKEND_DIR / "ml" / "evaluation" / "stage_1g" / "shap_global_values.json"
SCHEMA_VERSION = 1

ROC_MAX_POINTS = 120
HIST_BIN_WIDTH = 0.025
CALIBRATION_BINS = 10
METRIC_TOLERANCE = 6e-4  # stored metrics are rounded to 4 decimals


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Same definition as calibrate_and_optimize_thresholds.compute_ece_mce (uniform bins)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & ((p <= hi) if i == n_bins - 1 else (p < hi))
        if mask.any():
            ece += mask.sum() / len(y) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def _downsample_roc(fpr: np.ndarray, tpr: np.ndarray, thr: np.ndarray) -> list[list[float]]:
    """Keep the curve's shape with at most ROC_MAX_POINTS points (always keeps both ends)."""
    idx = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), ROC_MAX_POINTS)).round().astype(int))
    out = []
    for i in idx:
        t = float(thr[i])
        out.append([round(float(fpr[i]), 4), round(float(tpr[i]), 4), round(min(t, 1.0), 4)])
    return out


def _histogram(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.asarray(p, dtype=np.float64)
    upper = min(1.0, math.ceil(float(np.quantile(p, 0.995)) * 10) / 10 or 0.1)
    edges = np.round(np.arange(0.0, upper + 1e-9, HIST_BIN_WIDTH), 4)
    if edges[-1] < upper:
        edges = np.append(edges, upper)
    clipped = np.minimum(p, upper - 1e-9)  # the top 0.5% fall into the last bin
    pos, _ = np.histogram(clipped[y == 1], bins=edges)
    neg, _ = np.histogram(clipped[y == 0], bins=edges)
    return {
        "edges": [float(e) for e in edges],
        "positive": [int(c) for c in pos],
        "negative": [int(c) for c in neg],
        "n_clipped_into_last_bin": int((p >= upper).sum()),
    }


def _calibration(y: np.ndarray, p: np.ndarray) -> list[dict]:
    """Reliability diagram on risk deciles (equal-count bins read better than uniform bins when most
    estimates are small, as for CVD)."""
    order = np.argsort(p, kind="mergesort")
    out = []
    for chunk in np.array_split(order, CALIBRATION_BINS):
        if len(chunk) == 0:
            continue
        out.append({
            "mean_predicted": round(float(p[chunk].mean()), 4),
            "observed_rate": round(float(y[chunk].mean()), 4),
            "count": int(len(chunk)),
            "lo": round(float(p[chunk].min()), 4),
            "hi": round(float(p[chunk].max()), 4),
        })
    return out


def _test_split(bundle: ModelBundle) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(PROCESSED_DIR / f"nhanes_{bundle.disease}_mode_{bundle.mode.lower()}.parquet")
    splits = pd.read_csv(config.split_file(bundle.disease))
    test_ids = splits.loc[splits["split"] == "test", "SEQN"].tolist()
    target = f"target_{bundle.disease}"
    test = pd.DataFrame(df.loc[df["SEQN"].isin(test_ids) & df[target].notna()])
    X = pd.DataFrame(test[list(bundle.features)]).astype("float64")
    y = np.asarray(test[target], dtype=int)
    p = np.asarray(bundle.model.predict_proba(X)[:, 1], dtype=np.float64)
    return y, p


def _shap_ranking() -> dict[str, list[dict]]:
    rows = json.loads(SHAP_GLOBAL_JSON.read_text(encoding="utf-8"))
    out: dict[str, list[dict]] = {}
    for r in rows:
        key = f"{str(r['target']).lower()}_mode_{str(r['mode']).lower()}"
        out.setdefault(key, []).append(
            {"feature": r["feature"], "mean_abs_shap": round(float(r["mean_abs_shap"]), 4), "rank": int(r["rank"])}
        )
    for v in out.values():
        v.sort(key=lambda x: x["rank"])
    return out


def build() -> tuple[dict, list[str]]:
    registry = load_registry()
    shap_rank = _shap_ranking()
    problems: list[str] = []
    configs: dict[str, dict] = {}

    for b in registry.all():
        rec = b.record
        y, p = _test_split(b)
        stored = rec["test_metrics"]
        stored_bin = rec["test_binary_at_optimized_threshold"]

        if len(y) != rec["n_test"]:
            problems.append(f"{b.config_key}: test n {len(y)} != stored {rec['n_test']}")
        recomputed = {
            "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p),
            "brier_score": brier_score_loss(y, p),
            "ece": _ece(y, p),
        }
        for k, v in recomputed.items():
            if abs(v - stored[k]) > METRIC_TOLERANCE:
                problems.append(f"{b.config_key}: {k} recomputed {v:.4f} != stored {stored[k]:.4f}")

        pred = p >= b.threshold
        counts = {
            "tp": int((pred & (y == 1)).sum()), "fp": int((pred & (y == 0)).sum()),
            "fn": int((~pred & (y == 1)).sum()), "tn": int((~pred & (y == 0)).sum()),
        }
        for k, v in counts.items():
            if v != stored_bin[k]:
                problems.append(f"{b.config_key}: {k} recomputed {v} != stored {stored_bin[k]}")

        fpr, tpr, thr = roc_curve(y, p)
        if b.config_key not in shap_rank:
            problems.append(f"{b.config_key}: no Stage 1G SHAP ranking")

        configs[b.config_key] = {
            "disease": b.disease,
            "mode": b.mode,
            "model_name": b.model_name,
            "threshold": b.threshold,
            "n_test": int(len(y)),
            "n_positive": int(y.sum()),
            "prevalence": round(float(y.mean()), 4),
            "roc_auc": round(float(recomputed["roc_auc"]), 4),
            "confusion": counts,
            "operating_point": {
                "fpr": round(counts["fp"] / max(1, counts["fp"] + counts["tn"]), 4),
                "tpr": round(counts["tp"] / max(1, counts["tp"] + counts["fn"]), 4),
            },
            "roc": _downsample_roc(fpr, tpr, thr),
            "histogram": _histogram(y, p),
            "calibration": _calibration(y, p),
            "shap_global": shap_rank.get(b.config_key, []),
        }

    payload = {
        "schema_version": SCHEMA_VERSION,
        "evaluation": "offline_held_out_nhanes_test_split",
        # line-ending independent, so an asset built on Windows matches a Linux checkout
        "source_results_fingerprint": text_fingerprint(registry.results_path),
        "notes": [
            "Computed once, offline, from the locked models on the held-out NHANES test split; aggregates only.",
            "ROC points are [false positive rate, true positive rate, threshold], downsampled for display.",
            "Calibration uses risk deciles (equal-count bins); the ECE in the metrics uses 10 uniform bins.",
            "Global SHAP ranking: mean |SHAP| on the test split, from Stage 1G (log-odds scale for XGBoost).",
        ],
        "configs": configs,
    }
    return payload, problems


def main() -> int:
    payload, problems = build()
    if problems:
        print("NOT WRITTEN: recomputed values disagree with stage_1f_results.json:")
        for p in problems:
            print("  -", p)
        return 1
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {OUT_PATH.relative_to(config.REPO_ROOT)} ({OUT_PATH.stat().st_size / 1024:.1f} KB), "
          f"sha256 {sha256_file(OUT_PATH)[:12]}")
    for k, c in payload["configs"].items():
        cf = c["confusion"]
        print(f"  {k:20s} AUC {c['roc_auc']:.4f}  n={c['n_test']}  TP {cf['tp']} FP {cf['fp']} FN {cf['fn']} TN {cf['tn']}"
              f"  roc_pts {len(c['roc'])}  shap {len(c['shap_global'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
