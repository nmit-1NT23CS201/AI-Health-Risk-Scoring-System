"""
evaluate_synthetic.py
=====================
Compares the synthetic NHANES dataset with the real one and writes
``audit/fidelity_report.json`` and ``FIDELITY_REPORT.md`` next to the synthetic data.

USAGE (from the repository root, after synthesize_nhanes):
    python -m backend.ml.scripts.evaluate_synthetic

Checks
------
1. Structure: identical columns, order and dtypes for the merged file, the six
   processed files and the split files.
2. Univariate fidelity: missing %, mean, SD, Kolmogorov-Smirnov statistic
   (continuous) or total-variation distance (categorical) per column.
3. Multivariate fidelity: Spearman correlation matrix difference; target prevalence
   overall and by age band; a real-vs-synthetic discriminator (propensity AUC; 0.5
   means indistinguishable).
4. Utility (TSTR): a HistGradientBoosting model per configuration trained on
   synthetic train rows vs on real train rows, both scored on the REAL test split.
5. Privacy: exact copies of real records and distance to the closest real record
   (DCR) compared with the real-to-real nearest-neighbour distance.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.ml.scripts.synthesize_nhanes import (  # noqa: E402
    CATEGORICAL,
    OUT_DIR,
    REAL_MERGED,
    TARGETS,
    VISIT_ORDER,
    _encode,
)

log = logging.getLogger("evaluate_synthetic")

REAL_PROCESSED = REPO_ROOT / "backend" / "ml" / "data" / "processed" / "nhanes_2021_2023"
NON_FEATURES = {"SEQN", "WTINT2YR", "WTMEC2YR", "WTSAF2YR", "SDMVSTRA", "SDMVPSU"}
DCR_FEATURES = [
    "age", "gender", "education_level", "poverty_income_ratio", "bmi", "waist_circumference",
    "mean_sbp", "mean_dbp", "mean_pulse", "smoking_status", "alcohol_frequency",
    "physical_activity_level", "sedentary_minutes",
]
SEED = 42


def _r(x: float, d: int = 4) -> float:
    return float(round(float(x), d))


def structure_check(real_m: pd.DataFrame, syn_m: pd.DataFrame, syn_dir: Path) -> dict:
    out = {"merged": list(real_m.columns) == list(syn_m.columns)
           and all(real_m[c].dtype == syn_m[c].dtype for c in real_m.columns)}
    for t in TARGETS:
        for mode in ("a", "b"):
            name = f"nhanes_{t}_mode_{mode}.parquet"
            r = pd.read_parquet(REAL_PROCESSED / name)
            s = pd.read_parquet(syn_dir / "processed" / name)
            out[name] = list(r.columns) == list(s.columns) and all(r[c].dtype == s[c].dtype for c in r.columns)
        r = pd.read_csv(REAL_PROCESSED / "splits" / f"{t}_splits.csv")
        s = pd.read_csv(syn_dir / "processed" / "splits" / f"{t}_splits.csv")
        out[f"{t}_splits.csv"] = list(r.columns) == list(s.columns)
    out["all_match"] = all(out.values())
    return out


def univariate(real_m: pd.DataFrame, syn_m: pd.DataFrame) -> list[dict]:
    rows = []
    for c in real_m.columns:
        if c == "SEQN":
            continue
        r, s = real_m[c], syn_m[c]
        row = {"column": c, "real_missing_pct": _r(100 * r.isna().mean(), 1),
               "synthetic_missing_pct": _r(100 * s.isna().mean(), 1)}
        if r.dtype == object or str(r.dtype) in ("str", "string") or r.nunique() <= 15:
            rv = r.fillna("NA").astype(str).value_counts(normalize=True)
            sv = s.fillna("NA").astype(str).value_counts(normalize=True)
            row["kind"] = "categorical"
            row["tvd"] = _r(0.5 * rv.subtract(sv, fill_value=0).abs().sum())
        else:
            rd, sd = r.dropna(), s.dropna()
            row.update(kind="continuous", real_mean=_r(rd.mean(), 3), synthetic_mean=_r(sd.mean(), 3),
                       real_sd=_r(rd.std(), 3), synthetic_sd=_r(sd.std(), 3),
                       ks=_r(ks_2samp(rd, sd).statistic) if len(sd) else None)
        rows.append(row)
    return rows


def correlation_diff(real_m: pd.DataFrame, syn_m: pd.DataFrame) -> dict:
    cols = [c for c in real_m.columns if c not in ("SEQN", "PAD790U", "PAD810U")]
    rc = real_m[cols].corr(method="spearman", min_periods=50)
    sc = syn_m[cols].corr(method="spearman", min_periods=50)
    diff = (rc - sc).abs().where(~np.eye(len(cols), dtype=bool))
    stacked = diff.stack()
    worst = stacked.sort_values(ascending=False).head(8)
    key_pairs = [("age", "mean_sbp"), ("bmi", "waist_circumference"), ("hba1c", "fasting_glucose"),
                 ("total_cholesterol", "ldl_cholesterol"), ("BPXOSY1", "BPXOSY2"), ("age", "hba1c"),
                 ("bmi", "hba1c"), ("hemoglobin", "gender"), ("serum_creatinine", "blood_urea_nitrogen")]
    return {
        "mean_abs_diff": _r(stacked.mean()),
        "median_abs_diff": _r(stacked.median()),
        "share_pairs_within_0_1": _r((stacked <= 0.1).mean()),
        "largest_differences": [{"pair": f"{a} ~ {b}", "real": _r(rc.loc[a, b], 3), "synthetic": _r(sc.loc[a, b], 3)}
                                for (a, b), _ in worst.items() if a < b][:5],
        "key_pairs": [{"pair": f"{a} ~ {b}", "real": _r(rc.loc[a, b], 3), "synthetic": _r(sc.loc[a, b], 3)}
                      for a, b in key_pairs],
    }


def prevalence(syn_dir: Path) -> dict:
    out = {}
    bands = [19, 39, 59, 80]
    labels = ["20-39", "40-59", "60-80"]
    for t in TARGETS:
        tcol = f"target_{t}"
        r = pd.read_parquet(REAL_PROCESSED / f"nhanes_{t}_mode_a.parquet")
        s = pd.read_parquet(syn_dir / "processed" / f"nhanes_{t}_mode_a.parquet")
        by_age = {}
        for name, df in (("real", r), ("synthetic", s)):
            g = df.groupby(pd.cut(df["age"], bands, labels=labels), observed=False)[tcol].mean()
            by_age[name] = {k: _r(100 * v, 1) for k, v in g.items()}
        out[t] = {"real_rows": len(r), "synthetic_rows": len(s),
                  "real_prevalence_pct": _r(100 * r[tcol].mean(), 2),
                  "synthetic_prevalence_pct": _r(100 * s[tcol].mean(), 2),
                  "by_age_pct": by_age}
    return out


def discriminator(real_m: pd.DataFrame, syn_m: pd.DataFrame) -> dict:
    X = pd.concat([_encode(real_m[VISIT_ORDER]), _encode(syn_m[VISIT_ORDER])], ignore_index=True)
    y = np.r_[np.zeros(len(real_m)), np.ones(len(syn_m))]
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=SEED)
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
    c = len(syn_m) / len(X)
    return {"propensity_auc": _r(roc_auc_score(y, p)), "pmse": _r(np.mean((p - c) ** 2), 5),
            "note": "0.5 = a strong classifier cannot tell real from synthetic rows; 1.0 = perfectly separable"}


def tstr(syn_dir: Path) -> list[dict]:
    rows = []
    for t in TARGETS:
        tcol = f"target_{t}"
        r_split = pd.read_csv(REAL_PROCESSED / "splits" / f"{t}_splits.csv")[["SEQN", "split"]]
        s_split = pd.read_csv(syn_dir / "processed" / "splits" / f"{t}_splits.csv")[["SEQN", "split"]]
        for mode in ("a", "b"):
            name = f"nhanes_{t}_mode_{mode}.parquet"
            r = pd.read_parquet(REAL_PROCESSED / name).merge(r_split, on="SEQN")
            s = pd.read_parquet(syn_dir / "processed" / name).merge(s_split, on="SEQN")
            feats = [c for c in r.columns if c not in NON_FEATURES | {tcol, "split"}]
            test = r[r.split == "test"]
            res = {"config": f"{t}_mode_{mode}", "features": len(feats), "real_test_rows": len(test)}
            for label, train in (("trained_on_real", r[r.split == "train"]), ("trained_on_synthetic", s[s.split == "train"])):
                clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                     random_state=SEED)
                clf.fit(train[feats], train[tcol].astype(int))
                res[f"{label}_auc"] = _r(roc_auc_score(test[tcol], clf.predict_proba(test[feats])[:, 1]))
            res["auc_ratio"] = _r(res["trained_on_synthetic_auc"] / res["trained_on_real_auc"], 3)
            rows.append(res)
    return rows


def privacy(real_m: pd.DataFrame, syn_m: pd.DataFrame) -> dict:
    src = [c for c in VISIT_ORDER]
    r_src = _encode(real_m[src]).round(6).fillna(-999)
    s_src = _encode(syn_m[src]).round(6).fillna(-999)
    exact_full = int(s_src.merge(r_src.drop_duplicates(), how="inner").shape[0])

    r = real_m[DCR_FEATURES].dropna()
    s = syn_m[DCR_FEATURES].dropna()
    mu, sd = r.mean(), r.std().replace(0, 1)
    rz, sz = ((r - mu) / sd).to_numpy(), ((s - mu) / sd).to_numpy()
    nn = NearestNeighbors(n_neighbors=2).fit(rz)
    d_syn = nn.kneighbors(sz, n_neighbors=1)[0][:, 0]
    d_real = nn.kneighbors(rz, n_neighbors=2)[0][:, 1]   # nearest OTHER real record
    exact_13 = int((d_syn < 1e-9).sum())
    real_dupes = int((d_real < 1e-9).sum())
    q = lambda a, p: _r(np.percentile(a, p), 3)  # noqa: E731
    return {
        "exact_copies_of_a_real_record_all_source_columns": exact_full,
        "dcr_features": DCR_FEATURES,
        "rows_compared": {"real": len(r), "synthetic": len(s)},
        "synthetic_rows_identical_to_a_real_row_on_dcr_features": exact_13,
        "real_rows_identical_to_another_real_row_on_dcr_features": real_dupes,
        "dcr_synthetic_to_real": {"p5": q(d_syn, 5), "median": q(d_syn, 50)},
        "nn_distance_real_to_other_real": {"p5": q(d_real, 5), "median": q(d_real, 50)},
        "note": "Synthetic rows should be no closer to real rows than real rows are to each other.",
    }


def write_markdown(rep: dict, path: Path) -> None:
    uni = rep["univariate"]
    cont = [u for u in uni if u["kind"] == "continuous"]
    cat = [u for u in uni if u["kind"] == "categorical"]
    L = ["# Synthetic NHANES 2021–2023: fidelity, utility and privacy report", "",
         "Generated by `backend/ml/scripts/evaluate_synthetic.py`. Real data = `backend/ml/data/interim` and "
         "`processed/nhanes_2021_2023`; synthetic = this folder.", "",
         "## 1. Structure", "",
         f"All files have the same columns, column order and dtypes as the real ones: **{rep['structure']['all_match']}**.",
         "", "## 2. Target prevalence (analysis cohorts)", "",
         "| Target | Real rows | Synthetic rows | Real prevalence | Synthetic prevalence | Real by age 20-39 / 40-59 / 60-80 | Synthetic by age |",
         "|---|---|---|---|---|---|---|"]
    for t, v in rep["prevalence"].items():
        ra = " / ".join(f"{x}%" for x in v["by_age_pct"]["real"].values())
        sa = " / ".join(f"{x}%" for x in v["by_age_pct"]["synthetic"].values())
        L.append(f"| {t} | {v['real_rows']} | {v['synthetic_rows']} | {v['real_prevalence_pct']}% | "
                 f"{v['synthetic_prevalence_pct']}% | {ra} | {sa} |")
    L += ["", "## 3. Univariate fidelity", "",
          f"Continuous columns: median KS statistic **{np.median([u['ks'] for u in cont]):.3f}** "
          f"(max {max(u['ks'] for u in cont):.3f}). Categorical columns: median total-variation distance "
          f"**{np.median([u['tvd'] for u in cat]):.3f}** (max {max(u['tvd'] for u in cat):.3f}). "
          "Below 0.05 is a close match.", "",
          "| Column | Missing % real / synth | Mean real / synth | SD real / synth | KS |", "|---|---|---|---|---|"]
    for u in cont:
        L.append(f"| {u['column']} | {u['real_missing_pct']} / {u['synthetic_missing_pct']} | {u['real_mean']} / "
                 f"{u['synthetic_mean']} | {u['real_sd']} / {u['synthetic_sd']} | {u['ks']} |")
    L += ["", "| Categorical column | Missing % real / synth | TVD |", "|---|---|---|"]
    for u in cat:
        L.append(f"| {u['column']} | {u['real_missing_pct']} / {u['synthetic_missing_pct']} | {u['tvd']} |")
    c = rep["correlation"]
    L += ["", "## 4. Relationships between variables", "",
          f"Spearman correlations over {len(rep['univariate'])} columns: mean absolute difference "
          f"**{c['mean_abs_diff']}**, {100 * c['share_pairs_within_0_1']:.1f}% of pairs within 0.1.", "",
          "| Pair | Real | Synthetic |", "|---|---|---|"]
    L += [f"| {p['pair']} | {p['real']} | {p['synthetic']} |" for p in c["key_pairs"]]
    L += ["", "Largest differences:", ""]
    L += [f"- {p['pair']}: real {p['real']}, synthetic {p['synthetic']}" for p in c["largest_differences"]]
    d = rep["discriminator"]
    L += ["", f"Real-vs-synthetic discriminator (gradient boosting, 5-fold CV): AUC **{d['propensity_auc']}** "
          f"(pMSE {d['pmse']}). {d['note']}.", "",
          "## 5. Utility: train on synthetic, test on real (TSTR)", "",
          "Same model settings for both columns; both are scored on the real held-out test split.", "",
          "| Configuration | Features | AUC trained on real | AUC trained on synthetic | Ratio |", "|---|---|---|---|---|"]
    L += [f"| {r['config']} | {r['features']} | {r['trained_on_real_auc']} | {r['trained_on_synthetic_auc']} | "
          f"{r['auc_ratio']} |" for r in rep["tstr"]]
    p = rep["privacy"]
    L += ["", "## 6. Privacy", "",
          f"- Synthetic rows that exactly copy a real record (all {len(VISIT_ORDER)} source columns): "
          f"**{p['exact_copies_of_a_real_record_all_source_columns']}**.",
          f"- Synthetic rows identical to a real row on the 13 Mode A features: "
          f"{p['synthetic_rows_identical_to_a_real_row_on_dcr_features']} "
          f"(for comparison, real rows identical to another real row: "
          f"{p['real_rows_identical_to_another_real_row_on_dcr_features']}).",
          f"- Distance to closest real record (standardised Mode A features): synthetic p5 "
          f"{p['dcr_synthetic_to_real']['p5']}, median {p['dcr_synthetic_to_real']['median']}; real-to-other-real "
          f"p5 {p['nn_distance_real_to_other_real']['p5']}, median {p['nn_distance_real_to_other_real']['median']}.",
          f"- {p['note']}", "",
          "## 7. Caveats", "",
          "- The synthesiser learns from all 7,809 real adults, so the synthetic data inherits NHANES biases "
          "(US population, self-reported diagnoses) and is not a substitute for the real data when reporting "
          "model performance.",
          "- Relationships are reproduced through the tree visit order; rare combinations (e.g. extreme lab "
          "values) are smoothed and may be under-represented.",
          "- Survey weights are synthesised as ordinary variables; weighted population estimates from the "
          "synthetic file are not valid.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def evaluate(syn_dir: Path = OUT_DIR) -> dict:
    real_m = pd.read_parquet(REAL_MERGED)
    syn_m = pd.read_parquet(syn_dir / "nhanes_2021_2023_synthetic_merged.parquet")
    rep = {"structure": structure_check(real_m, syn_m, syn_dir)}
    log.info("structure: %s", rep["structure"]["all_match"])
    rep["prevalence"] = prevalence(syn_dir)
    rep["univariate"] = univariate(real_m, syn_m)
    rep["correlation"] = correlation_diff(real_m, syn_m)
    rep["discriminator"] = discriminator(real_m, syn_m)
    log.info("discriminator AUC %s", rep["discriminator"]["propensity_auc"])
    rep["tstr"] = tstr(syn_dir)
    rep["privacy"] = privacy(real_m, syn_m)
    (syn_dir / "audit").mkdir(parents=True, exist_ok=True)
    (syn_dir / "audit" / "fidelity_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    write_markdown(rep, syn_dir / "FIDELITY_REPORT.md")
    return rep


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    r = evaluate()
    print(json.dumps({k: r[k] for k in ("structure", "prevalence", "correlation", "discriminator", "tstr", "privacy")},
                     indent=1))
