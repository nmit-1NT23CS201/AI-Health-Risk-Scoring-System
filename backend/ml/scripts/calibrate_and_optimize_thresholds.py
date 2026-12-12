"""
calibrate_and_optimize_thresholds.py
====================================
Stage 1F — Model-family selection (by CV), probability calibration (raw vs sigmoid),
validation-set threshold selection, and the single final test evaluation.

PROTOCOL
1. Family selection (per configuration): among the tuned candidates of Stage 1E-2
   (Logistic Regression, HistGradientBoosting, XGBoost) and Stage 1E-3 (Random Forest),
   pick the one with the highest mean 5-fold CV ROC-AUC on the tuning pool
   (TRAIN + VALIDATION). Test metrics play no role.
2. The chosen configuration (hyperparameters) is cloned and refitted on TRAIN only.
3. Calibration is compared on VALIDATION with raw base probabilities vs 5-fold
   out-of-fold (OOF) predictions produced by the sigmoid calibrator:
       CalibratedClassifierCV(FrozenEstimator(base), method=m).fit(X_val[tr], y_val[tr])
   for m in {sigmoid, isotonic}. Sigmoid (Platt) scaling is used unless 5-fold OOF
   sigmoid degrades BOTH validation Brier score and ECE relative to raw base
   probabilities, in which case the raw base estimator is kept.
4. The operating threshold is chosen on the selected validation probabilities
   (raw or sigmoid OOF; grid 0.05..0.95 step 0.01; constraint sensitivity >= 0.65 and
   specificity >= 0.65; maximise Youden's J, ties by F2 then F1; fallback max Youden's J).
5. When sigmoid is selected, the deployed calibrator is fitted on the FULL validation
   split; its in-sample validation sensitivity/specificity at the locked threshold are
   recorded next to the OOF values as a reproduction check. When raw is selected, the
   TRAIN-fitted base model ships directly.
6. Only after all six artifacts are saved and their thresholds locked is the TEST split
   loaded, and each final calibrated model is evaluated on it exactly once.

Every saved artifact's SHA-256 is written to stage_1f_results.json (``artifact_sha256``);
the API refuses to load an artifact whose hash does not match.

USAGE (repo root):
    venv\\Scripts\\python.exe backend/ml/scripts/calibrate_and_optimize_thresholds.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from backend.ml.scripts.pipeline_common import (
    BACKEND_DIR,
    CONFIGS,
    EVAL_DIR,
    RANDOM_STATE,
    assert_no_leakage,
    backend_rel,
    leakage_guard_self_test,
    load_config_data,
    sha256_file,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)])
log = logging.getLogger("stage_1f")

STAGE_1F_DIR = EVAL_DIR / "stage_1f"
CALIBRATION_DIR = STAGE_1F_DIR / "calibration"
THRESHOLDS_DIR = STAGE_1F_DIR / "thresholds"
MODELS_DIR = STAGE_1F_DIR / "models"
CANDIDATE_FILES = [
    EVAL_DIR / "stage_1e2" / "stage_1e2_results.json",
    EVAL_DIR / "stage_1e3" / "random_forest_optimization_results.json",
]
SHIPPED_METHOD = "sigmoid"
OOF_FOLDS = 5
THRESHOLD_GRID = np.round(np.linspace(0.05, 0.95, 91), 2)
MIN_SENS, MIN_SPEC = 0.65, 0.65
REPRODUCTION_TOLERANCE = 0.05  # |shipped in-sample val sens/spec - OOF val sens/spec|


# ─── Metrics ─────────────────────────────────────────────────────────────────
def compute_ece_mce(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, float, list[dict]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, mce, n, bins = 0.0, 0.0, len(y_true), []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & ((y_prob <= hi) if i == n_bins - 1 else (y_prob < hi))
        cnt = int(mask.sum())
        if cnt:
            acc, conf = float(y_true[mask].mean()), float(y_prob[mask].mean())
            diff = abs(acc - conf)
            ece += cnt / n * diff
            mce = max(mce, diff)
        else:
            acc = conf = diff = 0.0
        bins.append({"bin": i + 1, "range": f"[{lo:.2f}, {hi:.2f}]", "count": cnt,
                     "observed_rate": round(acc, 4), "mean_pred_prob": round(conf, 4), "abs_error": round(diff, 4)})
    return float(ece), float(mce), bins


def probability_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    ece, mce, bins = compute_ece_mce(y_true, y_prob)
    pt, pp = calibration_curve(y_true, np.clip(y_prob, 1e-7, 1 - 1e-7), n_bins=10, strategy="uniform")
    return {
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "ece": round(ece, 4),
        "mce": round(mce, 4),
        "mean_pred_prob": round(float(np.mean(y_prob)), 4),
        "observed_rate": round(float(np.mean(y_true)), 4),
        "calibration_curve_prob_true": [round(float(x), 4) for x in pt],
        "calibration_curve_prob_pred": [round(float(x), 4) for x in pp],
        "bin_details": bins,
    }


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "threshold": round(float(threshold), 2),
        "sensitivity": round(float(sens), 4),
        "specificity": round(float(spec), 4),
        "precision": round(float(tp / (tp + fp)) if (tp + fp) else 0.0, 4),
        "npv": round(float(tn / (tn + fn)) if (tn + fn) else 0.0, 4),
        "accuracy": round(float((tp + tn) / len(y_true)), 4),
        "balanced_accuracy": round(float((sens + spec) / 2), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)), 4),
        "youden_j": round(float(sens + spec - 1), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


# ─── Calibration ─────────────────────────────────────────────────────────────
def make_calibrated(base, method: str) -> CalibratedClassifierCV:
    """The exact calibrator construction that ships (also used for the OOF comparison)."""
    return CalibratedClassifierCV(FrozenEstimator(base), method=method)


def oof_calibrated_probs(base, X_val: pd.DataFrame, y_val: np.ndarray, method: str) -> np.ndarray:
    skf = StratifiedKFold(n_splits=OOF_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y_val))
    for tr, te in skf.split(X_val, y_val):
        cal = make_calibrated(base, method).fit(X_val.iloc[tr], y_val[tr])
        oof[te] = cal.predict_proba(X_val.iloc[te])[:, 1]
    return oof


def select_threshold(y: np.ndarray, p: np.ndarray) -> tuple[pd.DataFrame, pd.Series, str]:
    sweep = pd.DataFrame([binary_metrics(y, p, float(t)) for t in THRESHOLD_GRID])
    ok = sweep[(sweep["sensitivity"] >= MIN_SENS) & (sweep["specificity"] >= MIN_SPEC)]
    rule = f"sensitivity>={MIN_SENS} and specificity>={MIN_SPEC}, max Youden J (ties: F2, F1)"
    pool = ok if not ok.empty else sweep
    if ok.empty:
        rule = "no threshold met the sensitivity/specificity floor; fallback max Youden J (ties: F2, F1)"
    best = pool.sort_values(["youden_j", "f2", "f1"], ascending=False).iloc[0]
    return sweep, best, rule


def risk_bands(y: np.ndarray, p: np.ndarray, thr: float) -> list[dict]:
    lo, hi = round(thr * 0.6, 3), round(min(thr * 1.4, 0.90), 3)
    out = []
    for tier, rng, m in [("Low Risk (Prototype)", f"< {lo:.3f}", p < lo),
                         ("Moderate Risk (Prototype)", f"[{lo:.3f}, {hi:.3f})", (p >= lo) & (p < hi)),
                         ("High Risk (Prototype)", f">= {hi:.3f}", p >= hi)]:
        cnt, pos = int(m.sum()), int(y[m].sum())
        out.append({"tier": tier, "probability_range": rng, "count": cnt,
                    "percentage_of_population": round(100 * cnt / len(y), 1),
                    "observed_positive_count": pos,
                    "observed_positive_rate": round(100 * pos / cnt, 1) if cnt else 0.0})
    return out


# ─── Family selection (CV only) ──────────────────────────────────────────────
def load_candidates() -> dict[str, list[dict]]:
    by_cfg: dict[str, list[dict]] = {}
    for f in CANDIDATE_FILES:
        for rec in json.loads(f.read_text(encoding="utf-8")):
            by_cfg.setdefault(rec["config_key"], []).append(rec)
    return by_cfg


def select_family(cands: list[dict]) -> dict:
    """Highest mean CV ROC-AUC; ties broken by mean CV PR-AUC. Test metrics are never consulted."""
    return max(cands, key=lambda r: (round(r["mean_cv_roc_auc"], 6), r["mean_cv_pr_auc"]))


# ─── Artifact contract ───────────────────────────────────────────────────────
def check_artifact(model, features: list[str], cal_method: str) -> None:
    if cal_method == "sigmoid":
        assert isinstance(model, CalibratedClassifierCV) and model.method == "sigmoid"
        assert len(model.calibrated_classifiers_) == 1, "expected exactly one calibrated classifier"
    elif cal_method == "raw":
        assert not isinstance(model, CalibratedClassifierCV), "raw artifact must not be wrapped in CalibratedClassifierCV"
        assert hasattr(model, "predict_proba"), "raw artifact must implement predict_proba"
    else:
        raise ValueError(f"Unsupported calibration method: {cal_method}")
    assert list(model.classes_) == [0, 1], model.classes_
    assert list(model.feature_names_in_) == list(features), "feature_names_in_ mismatch"
    p = model.predict_proba(pd.DataFrame([[np.nan] * len(features)], columns=features))[:, 1]
    assert np.isfinite(p).all() and 0 < p[0] < 1, "model must accept an all-NaN row"


# ─── Main ────────────────────────────────────────────────────────────────────
def run_stage_1f() -> None:
    leakage_guard_self_test()
    log.info("Leakage guard self-test passed.")
    for d in (STAGE_1F_DIR, CALIBRATION_DIR, THRESHOLDS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    for stale in MODELS_DIR.glob("*.pkl"):
        stale.unlink()

    t0 = time.time()
    candidates = load_candidates()
    results: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}

    # ── Phase 1: selection, calibration, threshold — TEST SPLIT NOT LOADED ──
    for cfg in CONFIGS:
        key, target = cfg["config_key"], cfg["target_name"]
        data = load_config_data(cfg, include_test=False)
        feats = data["feature_cols"]
        assert_no_leakage(feats, target, cfg["target_col"])

        cands = candidates[key]
        chosen = select_family(cands)
        assert chosen["feature_cols"] == feats, f"{key}: candidate feature list differs from data"
        log.info("=" * 78)
        log.info("%s: selected %s (CV ROC-AUC %.4f) from %s", key, chosen["candidate"], chosen["mean_cv_roc_auc"],
                 {c["candidate"]: round(c["mean_cv_roc_auc"], 4) for c in cands})

        base = clone(joblib.load(BACKEND_DIR / chosen["model_file"]))
        base.fit(data["X_train"], data["y_train"])
        X_val, y_val = data["X_val"], data["y_val"]

        p_raw = base.predict_proba(X_val)[:, 1]
        p_sig = oof_calibrated_probs(base, X_val, y_val, "sigmoid")
        p_iso = oof_calibrated_probs(base, X_val, y_val, "isotonic")
        m_raw, m_sig, m_iso = (probability_metrics(y_val, p) for p in (p_raw, p_sig, p_iso))

        sigmoid_worsens_both = (m_sig["brier_score"] > m_raw["brier_score"]) and (m_sig["ece"] > m_raw["ece"])
        selected_cal_method = "raw" if sigmoid_worsens_both else SHIPPED_METHOD
        m_selected = m_raw if selected_cal_method == "raw" else m_sig
        p_selected = p_raw if selected_cal_method == "raw" else p_sig

        iso_preferred = (m_iso["brier_score"] < m_selected["brier_score"] - 0.001) and (m_iso["ece"] < m_selected["ece"] - 0.005)
        if selected_cal_method == "raw":
            cal_rationale = (
                f"Selected raw (uncalibrated) base probabilities because 5-fold OOF sigmoid degraded BOTH validation "
                f"Brier score ({m_raw['brier_score']:.4f} -> {m_sig['brier_score']:.4f}) and ECE "
                f"({m_raw['ece']:.4f} -> {m_sig['ece']:.4f}); isotonic Brier={m_iso['brier_score']:.4f}/"
                f"ECE={m_iso['ece']:.4f}. Isotonic "
                + ("WOULD have been preferred by the rule (Brier lower by >0.001 and ECE lower by >0.005)."
                   if iso_preferred else "was not preferred over raw by the rule (needs Brier -0.001 and ECE -0.005).")
            )
        else:
            cal_rationale = (
                f"Selected sigmoid (Platt) calibration because 5-fold OOF sigmoid improved or held validation calibration "
                f"relative to raw (raw Brier={m_raw['brier_score']:.4f}/ECE={m_raw['ece']:.4f} -> "
                f"sigmoid Brier={m_sig['brier_score']:.4f}/ECE={m_sig['ece']:.4f}); isotonic "
                f"Brier={m_iso['brier_score']:.4f}/ECE={m_iso['ece']:.4f}. Isotonic "
                + ("WOULD have been preferred by the rule (Brier lower by >0.001 and ECE lower by >0.005)."
                   if iso_preferred else "was not preferred by the rule (needs Brier -0.001 and ECE -0.005).")
            )
        log.info("  OOF val  raw Brier=%.4f ECE=%.4f | sigmoid Brier=%.4f ECE=%.4f | isotonic Brier=%.4f ECE=%.4f -> %s",
                 m_raw["brier_score"], m_raw["ece"], m_sig["brier_score"], m_sig["ece"],
                 m_iso["brier_score"], m_iso["ece"], selected_cal_method.upper())

        cal_csv = CALIBRATION_DIR / f"{key}_calibration_data.csv"
        pd.DataFrame([{"target": target, "mode": cfg["mode"], "model": chosen["model_name"], "calibration_method": meth,
                       **b} for meth, m in (("raw", m_raw), ("sigmoid_oof", m_sig), ("isotonic_oof", m_iso))
                      for b in m["bin_details"]]).to_csv(cal_csv, index=False)

        sweep, best, thr_rule = select_threshold(y_val, p_selected)
        thr = float(best["threshold"])
        sweep_csv = THRESHOLDS_DIR / f"{key}_threshold_sweep.csv"
        sweep.to_csv(sweep_csv, index=False)

        final = make_calibrated(base, SHIPPED_METHOD).fit(X_val, y_val) if selected_cal_method == "sigmoid" else base
        check_artifact(final, feats, selected_cal_method)
        shipped_val = binary_metrics(y_val, final.predict_proba(X_val)[:, 1], thr)
        repro = {
            "oof_sensitivity": float(best["sensitivity"]), "oof_specificity": float(best["specificity"]),
            "shipped_model_sensitivity": shipped_val["sensitivity"],
            "shipped_model_specificity": shipped_val["specificity"],
            "tolerance": REPRODUCTION_TOLERANCE,
        }
        repro["passed"] = bool(abs(repro["oof_sensitivity"] - repro["shipped_model_sensitivity"]) <= REPRODUCTION_TOLERANCE
                               and abs(repro["oof_specificity"] - repro["shipped_model_specificity"]) <= REPRODUCTION_TOLERANCE)
        log.info("  threshold %.2f (%s) | val sens=%.4f spec=%.4f | shipped model on val sens=%.4f spec=%.4f | %s",
                 thr, selected_cal_method, best["sensitivity"], best["specificity"],
                 shipped_val["sensitivity"], shipped_val["specificity"],
                 "REPRODUCED" if repro["passed"] else "NOT REPRODUCED")

        joblib_path = MODELS_DIR / f"{key}_calibrated.joblib"
        joblib.dump(final, joblib_path)
        sha = sha256_file(joblib_path)
        reloaded = joblib.load(joblib_path)
        check_artifact(reloaded, feats, selected_cal_method)
        fitted[key] = joblib_path

        val_prob_source = "raw validation probabilities" if selected_cal_method == "raw" else "sigmoid OOF validation probabilities"
        results.append({
            "target": target,
            "mode": cfg["mode"],
            "config_key": key,
            "model_name": chosen["model_name"],
            "source_stage": f"Stage {chosen['stage']}",
            "source_model_file": Path(chosen["model_file"]).name,
            "model_selection": {
                "rule": "highest mean 5-fold CV ROC-AUC on the tuning pool (train+validation); ties by CV PR-AUC; "
                        "test metrics not used",
                "candidates": [{"candidate": c["candidate"], "model_name": c["model_name"], "stage": c["stage"],
                                "mean_cv_roc_auc": round(c["mean_cv_roc_auc"], 4),
                                "std_cv_roc_auc": round(c["std_cv_roc_auc"], 4),
                                "mean_cv_pr_auc": round(c["mean_cv_pr_auc"], 4)}
                               for c in sorted(cands, key=lambda c: -c["mean_cv_roc_auc"])],
                "selected": chosen["candidate"],
                "best_params": chosen["best_params"],
            },
            "n_train": int(len(data["y_train"])),
            "n_val": int(len(y_val)),
            "n_test": None,  # filled in phase 2
            "n_features": len(feats),
            "features": feats,
            "validation_calibration_comparison": {"raw": m_raw, "sigmoid_oof": m_sig, "isotonic_oof": m_iso},
            "selected_calibration_method": selected_cal_method,
            "isotonic_preferred_on_validation": bool(iso_preferred),
            "calibration_rationale": cal_rationale,
            "selected_threshold": thr,
            "threshold_selection_rationale": (
                f"Threshold chosen on {val_prob_source}: {thr_rule}. At t={thr:.2f}: "
                f"sensitivity={best['sensitivity']:.4f}, specificity={best['specificity']:.4f}, "
                f"Youden J={best['youden_j']:.4f}, F1={best['f1']:.4f}, F2={best['f2']:.4f}."),
            "validation_metrics_at_opt_threshold": {k: (v.item() if hasattr(v, "item") else v) for k, v in best.to_dict().items()},
            "validation_metrics_shipped_model_at_opt_threshold": shipped_val,
            "validation_reproduction_check": repro,
            "artifact_paths": {
                "joblib": backend_rel(joblib_path),
                "calibration_csv": backend_rel(cal_csv),
                "threshold_sweep_csv": backend_rel(sweep_csv),
            },
            "artifact_sha256": sha,
        })

    # ── Phase 2: all six models and thresholds are locked. Single test evaluation. ──
    log.info("=" * 78)
    log.info("All artifacts locked. Loading TEST split and evaluating each final model once.")
    comparison_rows = []
    for cfg, rec in zip(CONFIGS, results):
        data = load_config_data(cfg, include_test=True)
        model = joblib.load(fitted[cfg["config_key"]])
        assert sha256_file(fitted[cfg["config_key"]]) == rec["artifact_sha256"]
        y_test = data["y_test"]
        p_test = model.predict_proba(data["X_test"])[:, 1]
        m = probability_metrics(y_test, p_test)
        d50 = binary_metrics(y_test, p_test, 0.50)
        opt = binary_metrics(y_test, p_test, rec["selected_threshold"])
        rec["n_test"] = int(len(y_test))
        rec["test_metrics"] = {k: m[k] for k in ("roc_auc", "pr_auc", "brier_score", "ece", "mce",
                                                 "mean_pred_prob", "observed_rate")}
        rec["test_binary_at_default_050"] = d50
        rec["test_binary_at_optimized_threshold"] = opt
        rec["exploratory_risk_bands"] = risk_bands(y_test, p_test, rec["selected_threshold"])
        log.info("  %-20s %-24s t=%.2f ROC=%.4f PR=%.4f Brier=%.4f sens=%.4f spec=%.4f", rec["config_key"],
                 rec["model_name"], rec["selected_threshold"], m["roc_auc"], m["pr_auc"], m["brier_score"],
                 opt["sensitivity"], opt["specificity"])
        comparison_rows.append({
            "target": rec["target"], "mode": rec["mode"], "model": rec["model_name"],
            "source_stage": rec["source_stage"], "calibration": rec["selected_calibration_method"],
            "isotonic_preferred_on_validation": rec["isotonic_preferred_on_validation"],
            "opt_threshold": rec["selected_threshold"],
            "val_brier_selected": rec["validation_calibration_comparison"][
                "raw" if rec["selected_calibration_method"] == "raw" else "sigmoid_oof"
            ]["brier_score"],
            "test_roc_auc": m["roc_auc"], "test_pr_auc": m["pr_auc"], "test_brier": m["brier_score"],
            "test_ece": m["ece"], "default_sens_050": d50["sensitivity"], "default_spec_050": d50["specificity"],
            "opt_sens": opt["sensitivity"], "opt_spec": opt["specificity"], "opt_prec": opt["precision"],
            "opt_npv": opt["npv"], "opt_f1": opt["f1"], "opt_bal_acc": opt["balanced_accuracy"],
        })

    wall = time.time() - t0
    (STAGE_1F_DIR / "stage_1f_results.json").write_text(json.dumps({
        "stage": "1F",
        "description": "CV-based family selection, raw-vs-sigmoid validation calibration, validation threshold "
                       "selection, single final test evaluation",
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
        "wall_clock_seconds": round(wall, 2),
        "results": results,
    }, indent=2), encoding="utf-8")
    pd.DataFrame(comparison_rows).to_csv(STAGE_1F_DIR / "stage_1f_comparison.csv", index=False)
    write_report(STAGE_1F_DIR / "STAGE_1F_CALIBRATION_THRESHOLD_REPORT.md", results, wall)
    log.info("Stage 1F complete in %.1fs", wall)


# ─── Report (all numbers generated from the computed results) ────────────────
def write_report(path: Path, results: list[dict], wall: float) -> None:
    L: list[str] = []
    a = L.append
    a("# STAGE 1F — Model Selection, Calibration, Threshold Selection and Final Test Evaluation")
    a("")
    a(f"> scikit-learn `{sklearn.__version__}` | seed `{RANDOM_STATE}` | runtime `{wall:.1f}s`")
    a("> Generated by `backend/ml/scripts/calibrate_and_optimize_thresholds.py`; every number below is computed, not hand-written.")
    a("")
    a("## 1. Summary")
    a("")
    for r in results:
        d50, opt, tm = r["test_binary_at_default_050"], r["test_binary_at_optimized_threshold"], r["test_metrics"]
        a(f"- **{r['config_key']}** — {r['model_name']} (selected by CV ROC-AUC "
          f"{r['model_selection']['candidates'][0]['mean_cv_roc_auc']:.4f}); threshold t={r['selected_threshold']:.2f}. "
          f"Test ROC-AUC {tm['roc_auc']:.4f}, PR-AUC {tm['pr_auc']:.4f}, Brier {tm['brier_score']:.4f}. "
          f"Test sensitivity {100 * d50['sensitivity']:.1f}% at 0.50 vs {100 * opt['sensitivity']:.1f}% at t "
          f"(specificity {100 * d50['specificity']:.1f}% vs {100 * opt['specificity']:.1f}%, NPV at t {100 * opt['npv']:.1f}%).")
    iso = [r["config_key"] for r in results if r["isotonic_preferred_on_validation"]]
    a("")
    a("Shipped calibration: " + ", ".join(f"**{r['config_key']}**={r['selected_calibration_method']}" for r in results) + ". "
      + (f"Isotonic would have been preferred by the validation comparison rule for: {', '.join(iso)}." if iso else
         "Isotonic was not preferred by the validation comparison rule for any configuration."))
    a("")
    a("## 2. Protocol")
    a("")
    a("1. **Family selection:** highest mean 5-fold CV ROC-AUC (ties: CV PR-AUC) among the tuned Stage 1E-2 "
      "(Logistic Regression, HistGradientBoosting, XGBoost) and Stage 1E-3 (Random Forest) candidates. CV was run "
      "on the tuning pool = train + validation splits. Test metrics were not used.")
    a("2. **Base model:** the selected hyperparameters are refitted on the TRAIN split only.")
    a("3. **Calibration:** `CalibratedClassifierCV(FrozenEstimator(base), method)` fitted on the VALIDATION split "
      "was compared with 5-fold out-of-fold predictions on validation against the raw TRAIN-fitted base estimator. "
      "Sigmoid is shipped unless 5-fold OOF sigmoid worsens BOTH validation Brier score and ECE relative to raw, "
      "in which case the raw base estimator is retained.")
    a(f"4. **Threshold:** swept 0.05–0.95 (step 0.01) on the selected validation probabilities (raw or sigmoid OOF); constraint "
      f"sensitivity ≥ {MIN_SENS} and specificity ≥ {MIN_SPEC}; maximise Youden's J (ties: F2, F1).")
    a("5. **Deployment model:** when sigmoid is selected, the calibrator is refitted on the full validation split and "
      "its in-sample validation sensitivity/specificity are checked against the OOF values "
      f"(tolerance ±{REPRODUCTION_TOLERANCE}); when raw is selected, the TRAIN-fitted base estimator ships directly.")
    a("6. **Test:** loaded only after all six artifacts and thresholds were saved; each final calibrated model "
      "evaluated once.")
    a("")
    a("Limitation: the validation split was part of the hyperparameter-tuning CV pool (Stage 1E), so the "
      "calibration/threshold data are not fully independent of hyperparameter choice. The test split was not "
      "used for tuning, family selection, calibration or threshold selection.")
    a("")
    a("## 3. Model-family selection (CV ROC-AUC on train+validation)")
    a("")
    a("| Config | " + " | ".join(["Candidate (CV ROC-AUC ± sd, CV PR-AUC)"] * 1) + " | Selected |")
    a("|---|---|---|")
    for r in results:
        cs = "; ".join(f"{c['candidate']} {c['mean_cv_roc_auc']:.4f}±{c['std_cv_roc_auc']:.4f} ({c['mean_cv_pr_auc']:.4f})"
                       for c in r["model_selection"]["candidates"])
        a(f"| {r['config_key']} | {cs} | **{r['model_name']}** |")
    a("")
    a("## 4. Validation calibration comparison (5-fold OOF, shipped calibrator construction)")
    a("")
    a("| Config | Method | Brier | ECE | MCE | ROC-AUC | PR-AUC |")
    a("|---|---|---|---|---|---|---|")
    for r in results:
        sel = r["selected_calibration_method"]
        for k, lab in (("raw", "Raw (uncalibrated)"), ("sigmoid_oof", "Sigmoid OOF"), ("isotonic_oof", "Isotonic OOF")):
            m = r["validation_calibration_comparison"][k]
            tag = " *(shipped)*" if (k == "raw" and sel == "raw") or (k == "sigmoid_oof" and sel == "sigmoid") else ""
            a(f"| {r['config_key']} | {lab}{tag} | {m['brier_score']:.4f} | {m['ece']:.4f} | {m['mce']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} |")
    a("")
    a("## 5. Threshold selection and reproduction check (validation)")
    a("")
    a("| Config | t | OOF sens | OOF spec | Shipped-model val sens | Shipped-model val spec | Reproduced |")
    a("|---|---|---|---|---|---|---|")
    for r in results:
        c = r["validation_reproduction_check"]
        a(f"| {r['config_key']} | {r['selected_threshold']:.2f} | {c['oof_sensitivity']:.4f} | {c['oof_specificity']:.4f} | "
          f"{c['shipped_model_sensitivity']:.4f} | {c['shipped_model_specificity']:.4f} | {'yes' if c['passed'] else 'NO'} |")
    a("")
    a("## 6. Final test evaluation (single pass)")
    a("")
    a("| Config | Model | n_test | ROC-AUC | PR-AUC | Brier | ECE | t | Sens | Spec | PPV | NPV | F1 | Sens@0.50 | Spec@0.50 |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        tm, o, d = r["test_metrics"], r["test_binary_at_optimized_threshold"], r["test_binary_at_default_050"]
        a(f"| {r['config_key']} | {r['model_name']} | {r['n_test']} | {tm['roc_auc']:.4f} | {tm['pr_auc']:.4f} | "
          f"{tm['brier_score']:.4f} | {tm['ece']:.4f} | {o['threshold']:.2f} | {o['sensitivity']:.4f} | {o['specificity']:.4f} | "
          f"{o['precision']:.4f} | {o['npv']:.4f} | {o['f1']:.4f} | {d['sensitivity']:.4f} | {d['specificity']:.4f} |")
    a("")
    a("| Config | t | TP | FP | FN | TN |")
    a("|---|---|---|---|---|---|")
    for r in results:
        o = r["test_binary_at_optimized_threshold"]
        a(f"| {r['config_key']} | {o['threshold']:.2f} | {o['tp']} | {o['fp']} | {o['fn']} | {o['tn']} |")
    a("")
    a("## 7. Exploratory risk bands on test (prototype, not clinically validated)")
    a("")
    for r in results:
        a(f"**{r['config_key']}**: " + "; ".join(
            f"{b['tier']} {b['probability_range']}: {b['percentage_of_population']}% of participants, "
            f"observed rate {b['observed_positive_rate']}%" for b in r["exploratory_risk_bands"]))
        a("")
    a("## 8. Limitations")
    a("")
    a("1. Research prototype on US cross-sectional survey data (NHANES 2021-2023); not a clinical device.")
    a("2. Labels are prevalent disease status at exam time, not incident events. CVD is self-reported.")
    a("3. Diabetes cohort restricted to participants with HbA1c or fasting glucose measured; hypertension cohort "
      "to participants with >=1 valid BP reading (label-ascertainment fix).")
    a("4. Survey weights are not used; all metrics are unweighted sample estimates.")
    a("5. Validation data were part of the tuning CV pool (see §2).")
    a("")
    a("## 9. Reproduction")
    a("")
    a("```powershell")
    a("venv\\Scripts\\python.exe backend/ml/scripts/calibrate_and_optimize_thresholds.py")
    a("```")
    a("")
    a("Artifacts: `backend/ml/evaluation/stage_1f/models/{config}_calibrated.joblib` (SHA-256 in "
      "`stage_1f_results.json` → `artifact_sha256`).")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_stage_1f()
