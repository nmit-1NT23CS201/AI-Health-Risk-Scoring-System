"""Synthetic NHANES generator: structure parity with the real data, skip rules, determinism, privacy basics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.ml.scripts.synthesize_nhanes import OUT_DIR, REAL_MERGED, SEQN_START, TARGETS, generate

REAL_PROCESSED = REAL_MERGED.parents[1] / "processed" / "nhanes_2021_2023"
N = 1500


@pytest.fixture(scope="module")
def small_run(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("synthetic")
    generate(n=N, seed=123, out_dir=out)
    return out


def _same_schema(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return list(a.columns) == list(b.columns) and all(a[c].dtype == b[c].dtype for c in a.columns)


def test_merged_file_matches_real_schema(small_run: Path):
    real = pd.read_parquet(REAL_MERGED)
    syn = pd.read_parquet(small_run / "nhanes_2021_2023_synthetic_merged.parquet")
    assert len(syn) == N
    assert _same_schema(real, syn)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("mode", ["a", "b"])
def test_processed_files_match_real_schema(small_run: Path, target: str, mode: str):
    name = f"nhanes_{target}_mode_{mode}.parquet"
    real = pd.read_parquet(REAL_PROCESSED / name)
    syn = pd.read_parquet(small_run / "processed" / name)
    assert _same_schema(real, syn)
    assert syn[f"target_{target}"].notna().all()
    assert set(syn[f"target_{target}"].unique()) <= {0.0, 1.0}


@pytest.mark.parametrize("target", TARGETS)
def test_splits_are_stratified_70_15_15(small_run: Path, target: str):
    s = pd.read_csv(small_run / "processed" / "splits" / f"{target}_splits.csv")
    share = s["split"].value_counts(normalize=True)
    assert abs(share["train"] - 0.70) < 0.01 and abs(share["test"] - 0.15) < 0.01
    prev = s.groupby("split")[f"target_{target}"].mean()
    assert prev.max() - prev.min() < 0.02


def test_skip_patterns_and_derivations_hold(small_run: Path):
    m = pd.read_parquet(small_run / "nhanes_2021_2023_synthetic_merged.parquet")
    assert m.loc[m.SMQ020 != 1, "SMQ040"].isna().all()
    assert m.loc[m.SMQ020 == 1, "SMQ040"].notna().all()
    assert m.loc[m.ALQ111 == 2, "ALQ121"].isna().all()
    assert m.loc[m.DIQ010 != 1, "DIQ050"].isna().all()
    no_exam = m.WTMEC2YR == 0
    assert m.loc[no_exam, ["bmi", "BPXOSY1", "hba1c", "hemoglobin"]].isna().all().all()
    assert m.loc[m.WTSAF2YR.isna(), ["fasting_glucose", "triglycerides", "ldl_cholesterol"]].isna().all().all()
    for q, u in (("PAD790Q", "PAD790U"), ("PAD810Q", "PAD810U")):
        assert (m.loc[m[q].isna() | (m[q] == 0), u] == "").all()
        assert m.loc[m[q] > 0, u].isin(["D", "W", "M", "Y"]).all()
    # Derived columns follow the pipeline definitions.
    sbp = m[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1)
    assert np.allclose(m.mean_sbp, sbp, equal_nan=True)
    assert ((m.smoking_status == 0) == (m.SMQ020 == 2)).all()
    assert (m.loc[m.bmi.notna(), "asian_obesity_flag"] == (m.bmi >= 25)[m.bmi.notna()].astype(float)).all()


def test_values_stay_in_real_ranges_and_ids_are_synthetic(small_run: Path):
    real = pd.read_parquet(REAL_MERGED)
    syn = pd.read_parquet(small_run / "nhanes_2021_2023_synthetic_merged.parquet")
    for c in ["age", "bmi", "hba1c", "serum_creatinine", "sedentary_minutes", "poverty_income_ratio"]:
        assert syn[c].min() >= real[c].min() and syn[c].max() <= real[c].max(), c
    assert syn.SEQN.min() == SEQN_START and syn.SEQN.is_unique
    assert not set(syn.SEQN) & set(real.SEQN)


def test_generation_is_deterministic(tmp_path: Path, small_run: Path):
    generate(n=N, seed=123, out_dir=tmp_path)
    a = pd.read_parquet(small_run / "nhanes_2021_2023_synthetic_merged.parquet")
    b = pd.read_parquet(tmp_path / "nhanes_2021_2023_synthetic_merged.parquet")
    pd.testing.assert_frame_equal(a, b)


def test_no_synthetic_row_copies_a_real_record(small_run: Path):
    cols = ["age", "gender", "bmi", "waist_circumference", "mean_sbp", "mean_dbp", "hba1c", "total_cholesterol"]
    real = pd.read_parquet(REAL_MERGED)[cols].dropna()
    syn = pd.read_parquet(small_run / "nhanes_2021_2023_synthetic_merged.parquet")[cols].dropna()
    assert syn.merge(real.drop_duplicates(), how="inner").empty


def test_committed_synthetic_dataset_matches_real_schema():
    merged = OUT_DIR / "nhanes_2021_2023_synthetic_merged.parquet"
    assert merged.exists(), "run: python -m backend.ml.scripts.synthesize_nhanes"
    assert _same_schema(pd.read_parquet(REAL_MERGED), pd.read_parquet(merged))
    for t in TARGETS:
        for mode in ("a", "b"):
            name = f"nhanes_{t}_mode_{mode}.parquet"
            assert _same_schema(pd.read_parquet(REAL_PROCESSED / name), pd.read_parquet(OUT_DIR / "processed" / name))
    assert (OUT_DIR / "FIDELITY_REPORT.md").exists()
