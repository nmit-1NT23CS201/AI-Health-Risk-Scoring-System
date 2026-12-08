"""
synthesize_nhanes.py
====================
Synthetic NHANES 2021-2023 dataset with the same structure as the real one.

USAGE (from the repository root):
    python -m backend.ml.scripts.synthesize_nhanes            # n = size of the real data, seed 42
    python -m backend.ml.scripts.synthesize_nhanes --n 20000 --seed 7

METHOD: sequential CART synthesis (the approach of the R package ``synthpop``,
Nowok, Raab & Dibben 2016, used for synthetic census and survey microdata).

1. The *source* columns of the merged adult file (demographics, survey design and
   weights, questionnaire codes, the three raw BP readings, anthropometry and labs)
   are generated one at a time in a fixed visit order. The first column (age) is
   bootstrapped. Each later column is drawn from a decision tree fitted on the real
   data with all earlier columns as predictors: a synthetic row is dropped into the
   tree and receives the value of a random real record from the same leaf.
   - Missingness is synthesised the same way (a "missing?" tree, then a value tree
     for the rows that are not missing), so the exam / fasting-subsample / lab block
     structure and its link to age, weights, etc. is reproduced.
   - Continuous values are smoothed with a per-leaf Gaussian kernel (Silverman
     bandwidth), clipped to the real range and rounded to the precision NHANES
     records, so real values are not copied verbatim. Heaped values (e.g. the
     income-ratio top-code 5.0, WTMEC2YR = 0) and discrete codes are not smoothed.
   - Leaves have at least ``MIN_LEAF`` real records (privacy / over-fitting control).
2. NHANES skip patterns are then enforced as hard rules (e.g. SMQ040 only when
   SMQ020 = 1, no exam values when WTMEC2YR = 0); the number of fixes is reported.
3. Derived columns (BP means, smoking / alcohol / activity recodes, activity times
   per week, South-Asian flags) are recomputed with the *pipeline's own* functions,
   targets with ``nhanes_targets.construct_targets`` and the six leakage-controlled
   predictor files with ``build_nhanes_dataset.write_all_predictor_datasets``; splits
   use the same stratified 70/15/15 rule (random_state 42) as ``benchmark_models``.

The result is written to ``backend/ml/data/synthetic/nhanes_2021_2023_synthetic/``:
the merged file (same 65 columns, order and dtypes; plus a CSV copy), ``processed/`` with the six
``nhanes_<target>_mode_<a|b>.parquet`` files and ``splits/``, plus an audit folder.
SEQNs start at 900001 so synthetic rows can never be mistaken for real participants.

Synthetic rows are NOT real people. Use them for demos, teaching, pipeline testing
and sharing; report model performance on the real data.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.ml.scripts.nhanes_harmonizer import (  # noqa: E402
    _activity_times_per_week,
    _compute_bp_means,
    _recode_alcohol,
    _recode_physical_activity,
    _recode_smoking,
)
from backend.ml.scripts.nhanes_targets import construct_targets  # noqa: E402

log = logging.getLogger("synthesize_nhanes")

ML_DIR = REPO_ROOT / "backend" / "ml"
REAL_MERGED = ML_DIR / "data" / "interim" / "nhanes_2021_2023_merged.parquet"
OUT_DIR = ML_DIR / "data" / "synthetic" / "nhanes_2021_2023_synthetic"

DEFAULT_SEED = 42
MIN_LEAF = 10          # every tree leaf holds >= 10 real records
SMOOTH_FACTOR = 1.0    # multiplier on the Silverman bandwidth
SEQN_START = 900001
TARGETS = ("cvd", "diabetes", "hypertension")

# -------------------------------------------------------------------------- column roles
# Visit order: demographics and design -> questionnaires -> exam -> labs.
VISIT_ORDER: list[str] = [
    "age", "gender", "education_level", "poverty_income_ratio",
    "SDMVSTRA", "SDMVPSU", "WTINT2YR", "WTMEC2YR", "WTSAF2YR",
    "SMQ020", "SMQ040", "ALQ111", "ALQ121",
    "PAD790Q", "PAD790U", "PAD810Q", "PAD810U", "sedentary_minutes",
    "BPQ020", "DIQ010", "DIQ050", "DIQ070",
    "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F",
    "bmi", "waist_circumference",
    "BPXOSY1", "BPXODI1", "bpxopls1", "BPXOSY2", "BPXODI2", "bpxopls2", "BPXOSY3", "BPXODI3", "bpxopls3",
    "hba1c", "fasting_glucose",
    "total_cholesterol", "hdl_cholesterol", "triglycerides", "ldl_cholesterol",
    "serum_creatinine", "blood_urea_nitrogen", "serum_uric_acid", "alt_enzyme", "ast_enzyme", "serum_albumin",
    "hemoglobin", "wbc_count", "platelet_count", "rdw",
]

# Discrete codes / counts: sampled as-is (classification tree, no smoothing).
CATEGORICAL = {
    "gender", "education_level", "SDMVSTRA", "SDMVPSU",
    "SMQ020", "SMQ040", "ALQ111", "ALQ121", "PAD790U", "PAD810U",
    "BPQ020", "DIQ010", "DIQ050", "DIQ070",
    "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F",
}
# Numeric but heaped / integer-valued: regression tree, no smoothing (keeps heaping).
NO_SMOOTH = {"age", "PAD790Q", "PAD810Q", "sedentary_minutes"}
STRING_COLS = {"PAD790U", "PAD810U"}
UNIT_CODES = {"": 0, "D": 1, "W": 2, "M": 3, "Y": 4}

EXAM_COLS = [
    "bmi", "waist_circumference",
    "BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXODI1", "BPXODI2", "BPXODI3", "bpxopls1", "bpxopls2", "bpxopls3",
]
LAB_COLS = [c for c in VISIT_ORDER[VISIT_ORDER.index("hba1c"):]]
FASTING_COLS = ["fasting_glucose", "triglycerides", "ldl_cholesterol"]


# -------------------------------------------------------------------------- helpers
def _decimals(s: pd.Series) -> int:
    s = s.dropna()
    for d in range(0, 6):
        if np.allclose(s, s.round(d)):
            return d
    return 6


def _encode(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric copy for use as tree predictors (unit strings -> codes, NaN kept)."""
    out = df.copy()
    for c in STRING_COLS & set(out.columns):
        out[c] = out[c].map(lambda v: UNIT_CODES.get(v, np.nan) if isinstance(v, str) else np.nan).astype(float)
    return out.astype(float)


def _heap_values(s: pd.Series, share: float = 0.02) -> np.ndarray:
    """Values that hold at least ``share`` of the observed records (never smoothed)."""
    vc = s.dropna().value_counts(normalize=True)
    return vc[vc >= share].index.to_numpy(dtype=float)


def _leaf_sample(
    tree, X_fit: np.ndarray, y_fit: np.ndarray, X_new: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """For each new row, the y of a random real record in the same leaf, plus that leaf's id."""
    fit_leaves = tree.apply(X_fit)
    new_leaves = tree.apply(X_new)
    order = np.argsort(fit_leaves, kind="stable")
    sorted_leaves = fit_leaves[order]
    starts = np.searchsorted(sorted_leaves, new_leaves, side="left")
    ends = np.searchsorted(sorted_leaves, new_leaves, side="right")
    picks = starts + (rng.random(len(X_new)) * (ends - starts)).astype(int)
    return y_fit[order[picks]], new_leaves


# -------------------------------------------------------------------------- synthesiser
class CartSynthesizer:
    def __init__(self, min_leaf: int = MIN_LEAF, smooth: float = SMOOTH_FACTOR, seed: int = DEFAULT_SEED):
        self.min_leaf = min_leaf
        self.smooth = smooth
        self.seed = seed

    def synthesize(self, real: pd.DataFrame, n: int) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        R = _encode(real[VISIT_ORDER])
        S = pd.DataFrame(index=range(n), columns=VISIT_ORDER, dtype=float)

        first = VISIT_ORDER[0]
        S[first] = rng.choice(R[first].dropna().to_numpy(), size=n, replace=True)

        for j, col in enumerate(VISIT_ORDER[1:], start=1):
            preds = VISIT_ORDER[:j]
            X_real = R[preds].to_numpy()
            X_syn = S[preds].to_numpy(dtype=float)
            y = R[col].to_numpy()
            observed = ~np.isnan(y)
            values = np.full(n, np.nan)

            # (a) missingness
            if observed.all():
                syn_obs = np.ones(n, dtype=bool)
            elif not observed.any():
                syn_obs = np.zeros(n, dtype=bool)
            else:
                t = DecisionTreeClassifier(min_samples_leaf=self.min_leaf, random_state=self.seed + j)
                t.fit(X_real, observed)
                syn_obs, _ = _leaf_sample(t, X_real, observed, X_syn, rng)
                syn_obs = syn_obs.astype(bool)

            # (b) values for the rows that are observed
            if syn_obs.any():
                Xr, yr, Xs = X_real[observed], y[observed], X_syn[syn_obs]
                tree_cls = DecisionTreeClassifier if col in CATEGORICAL else DecisionTreeRegressor
                t = tree_cls(min_samples_leaf=self.min_leaf, random_state=self.seed + 1000 + j)
                t.fit(Xr, yr if col not in CATEGORICAL else yr.astype(int))
                drawn, leaves = _leaf_sample(t, Xr, yr, Xs, rng)
                if col not in CATEGORICAL and col not in NO_SMOOTH:
                    drawn = self._smooth(col, t, Xr, yr, drawn, leaves, real[col], rng)
                values[syn_obs] = drawn
            S[col] = values
            log.debug("synthesised %s", col)
        return S

    def _smooth(self, col, tree, Xr, yr, drawn, leaves, real_col, rng):
        fit_leaves = tree.apply(Xr)
        stats = pd.DataFrame({"leaf": fit_leaves, "y": yr}).groupby("leaf")["y"]
        n_leaf = stats.size()
        sd = stats.std().fillna(0.0)
        iqr = (stats.quantile(0.75) - stats.quantile(0.25)) / 1.34
        spread = np.minimum(sd, iqr.where(iqr > 0, sd))
        bw = (0.9 * spread * n_leaf.astype(float) ** (-0.2) * self.smooth).reindex(leaves).fillna(0.0).to_numpy()
        heap = _heap_values(real_col)
        keep = np.isin(drawn, heap)
        out = drawn + rng.normal(0.0, 1.0, len(drawn)) * bw * ~keep
        lo, hi = float(real_col.min()), float(real_col.max())
        return np.round(np.clip(out, lo, hi), _decimals(real_col))


# -------------------------------------------------------------------------- rules and derivation
def enforce_skip_patterns(S: pd.DataFrame) -> dict[str, int]:
    """Apply NHANES skip / gating rules. Returns how many values each rule changed."""
    fixes: dict[str, int] = {}

    def nan_where(rule: str, mask: pd.Series, cols: list[str]) -> None:
        changed = int(S.loc[mask, cols].notna().sum().sum())
        S.loc[mask, cols] = np.nan
        fixes[rule] = changed

    nan_where("smq040_only_if_ever_smoked", S["SMQ020"] != 1, ["SMQ040"])
    nan_where("alq121_not_for_never_drinkers", S["ALQ111"] == 2, ["ALQ121"])
    nan_where("diq050_only_if_diagnosed", S["DIQ010"] != 1, ["DIQ050"])
    nan_where("no_exam_values_without_exam_weight", S["WTMEC2YR"] == 0, EXAM_COLS + LAB_COLS)
    nan_where("no_fasting_values_outside_subsample", S["WTSAF2YR"].isna(), FASTING_COLS)

    # Smokers must have a current-status answer (real data: always present when SMQ020 = 1).
    need = (S["SMQ020"] == 1) & S["SMQ040"].isna()
    fixes["smq040_filled_for_smokers"] = int(need.sum())
    if need.any():
        S.loc[need, "SMQ040"] = 3.0

    for q, u in (("PAD790Q", "PAD790U"), ("PAD810Q", "PAD810U")):
        none = S[q].isna() | (S[q] == 0)
        fixes[f"{u}_blank_when_no_activity"] = int((none & (S[u] != 0) & S[u].notna()).sum())
        S.loc[none, u] = 0.0
        bad = (S[q] > 0) & ((S[u] == 0) | S[u].isna())
        fixes[f"{u}_unit_for_positive_frequency"] = int(bad.sum())
        S.loc[bad, u] = float(UNIT_CODES["W"])
    return fixes


def build_merged(S: pd.DataFrame, template: pd.DataFrame) -> pd.DataFrame:
    """Turn synthesised source columns into a merged file with the real column set, order and dtypes."""
    df = S.copy()
    inv_units = {v: k for k, v in UNIT_CODES.items()}
    for c in STRING_COLS:
        df[c] = df[c].map(lambda v: inv_units.get(int(v), "") if pd.notna(v) else "")
    df.insert(0, "SEQN", np.arange(SEQN_START, SEQN_START + len(df), dtype=float))

    # Derived columns via the pipeline's own functions.
    bp = df.rename(columns={"bpxopls1": "BPXOPLS1", "bpxopls2": "BPXOPLS2", "bpxopls3": "BPXOPLS3"})
    bp = _compute_bp_means(bp)
    df["mean_sbp"], df["mean_dbp"], df["mean_pulse"] = bp["mean_sbp"], bp["mean_dbp"], bp["mean_pulse"]
    df["smoking_status"] = _recode_smoking(df)
    df["alcohol_frequency"] = _recode_alcohol(df)
    df["moderate_times_per_week"] = _activity_times_per_week(df["PAD790Q"], df["PAD790U"])
    df["vigorous_times_per_week"] = _activity_times_per_week(df["PAD810Q"], df["PAD810U"])
    df["physical_activity_level"] = _recode_physical_activity(df)

    # Same rules as nhanes_harmonizer step 7.
    df["asian_obesity_flag"] = (df["bmi"] >= 25).astype(float)
    df.loc[df["bmi"].isna(), "asian_obesity_flag"] = np.nan
    waist_flag = pd.Series(np.nan, index=df.index)
    has_w = df["waist_circumference"].notna()
    men, women = df["gender"] == 1, df["gender"] == 2
    waist_flag[men & has_w] = (df.loc[men & has_w, "waist_circumference"] >= 90).astype(float)
    waist_flag[women & has_w] = (df.loc[women & has_w, "waist_circumference"] >= 80).astype(float)
    df["south_asian_waist_flag"] = waist_flag

    missing = [c for c in template.columns if c not in df.columns]
    if missing:
        raise RuntimeError(f"synthetic merged file is missing columns: {missing}")
    df = df[list(template.columns)]
    for c in template.columns:
        if c in STRING_COLS:
            df[c] = df[c].astype(template[c].dtype)
        else:
            df[c] = df[c].astype("float64")
    return df


def _display_path(p: Path) -> str:
    """Repo-relative path when inside the repository, otherwise the absolute path."""
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def make_splits(mode_a: pd.DataFrame, target: str, seed: int = 42) -> pd.DataFrame:
    """Same rule as benchmark_models._split_frame: stratified 70 / 15 / 15."""
    tcol = f"target_{target}"
    df = mode_a.dropna(subset=[tcol])
    seqns = df[["SEQN", tcol]]
    _train, temp = train_test_split(seqns, test_size=0.30, random_state=seed, stratify=seqns[tcol])
    val, test = train_test_split(temp, test_size=0.50, random_state=seed, stratify=temp[tcol])
    out = pd.DataFrame({"SEQN": df["SEQN"].to_numpy(), tcol: df[tcol].to_numpy(), "split": "train"})
    out.loc[out["SEQN"].isin(val["SEQN"]), "split"] = "validation"
    out.loc[out["SEQN"].isin(test["SEQN"]), "split"] = "test"
    return out


def generate(n: int | None = None, seed: int = DEFAULT_SEED, out_dir: Path = OUT_DIR,
             real_path: Path = REAL_MERGED) -> dict:
    """Synthesise, derive, and write every artefact. Returns a run summary."""
    from backend.ml.scripts.build_nhanes_dataset import write_all_predictor_datasets

    real = pd.read_parquet(real_path)
    n = int(n or len(real))
    log.info("Real merged data: %d rows x %d cols; synthesising %d rows (seed %d)", *real.shape, n, seed)

    S = CartSynthesizer(seed=seed).synthesize(real, n)
    fixes = enforce_skip_patterns(S)
    merged = build_merged(S, real)

    out_dir = Path(out_dir)
    audit_dir = out_dir / "audit"
    processed_dir = out_dir / "processed"
    splits_dir = processed_dir / "splits"
    for d in (audit_dir, splits_dir):
        d.mkdir(parents=True, exist_ok=True)

    merged.to_parquet(out_dir / "nhanes_2021_2023_synthetic_merged.parquet", index=False, engine="pyarrow")
    # CSV copy for spreadsheets / sharing (the parquet files are the canonical format).
    merged.to_csv(out_dir / "nhanes_2021_2023_synthetic_merged.csv", index=False)
    with_targets = construct_targets(merged, audit_dir=audit_dir)
    paths = write_all_predictor_datasets(with_targets, processed_dir)
    for t in TARGETS:
        mode_a = pd.read_parquet(processed_dir / f"nhanes_{t}_mode_a.parquet")
        make_splits(mode_a, t).to_csv(splits_dir / f"{t}_splits.csv", index=False)

    summary = {
        "rows": n,
        "seed": seed,
        "method": "sequential CART (synthpop-style), leaf sampling with per-leaf Gaussian smoothing",
        "min_leaf": MIN_LEAF,
        "visit_order": VISIT_ORDER,
        "skip_pattern_fixes": fixes,
        "files": {k: _display_path(Path(v)) for k, v in paths.items()},
        "targets": {
            t: {
                "positive": int((with_targets[f"target_{t}"] == 1).sum()),
                "evaluable": int(with_targets[f"target_{t}"].notna().sum()),
            }
            for t in TARGETS
        },
    }
    (audit_dir / "synthesis_run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("Synthetic dataset written to %s", out_dir)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--n", type=int, default=None, help="rows to generate (default: same as the real data)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    summary = generate(args.n, args.seed, args.out)
    print(json.dumps({k: summary[k] for k in ("rows", "targets", "skip_pattern_fixes")}, indent=2))


if __name__ == "__main__":
    main()
