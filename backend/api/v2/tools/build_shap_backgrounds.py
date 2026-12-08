"""Builds the training-split SHAP background assets for every LogisticRegression config.

LinearExplainer needs a reference sample; tree explainers do not. For each record in
stage_1f_results.json whose calibrated artifact wraps a LogisticRegression, this writes
``backend/api/v2/assets/{config_key}_shap_background.parquet``: ``SHAP_BACKGROUND_SIZE`` rows drawn
with ``SHAP_BACKGROUND_SEED`` from rows with ``split == "train"`` and a non-missing target, in the
registry feature order, plus SEQN for the startup split-hygiene assertion. Background files for
configs that are no longer linear are removed so stale assets cannot linger.

Re-run after every Stage 1F re-run. Usage (from the repo root):
    python -m backend.api.v2.tools.build_shap_backgrounds
"""
from __future__ import annotations

import json

import joblib
import pandas as pd

from backend.api.v2 import config
from backend.api.v2.explain import is_linear
from backend.api.v2.registry import resolve_artifact


def main() -> None:
    results = json.loads(config.results_json_path().read_text(encoding="utf-8"))["results"]
    processed = config.SPLITS_DIR.parent
    config.ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for rec in results:
        key, disease, features = rec["config_key"], rec["target"], rec["features"]
        out_path = config.shap_background_file(key)
        model = joblib.load(resolve_artifact(config.BACKEND_DIR, rec["artifact_paths"]["joblib"]))
        if not is_linear(model):
            if out_path.exists():
                out_path.unlink()
                print(f"removed stale {out_path.name} ({key} is not linear)")
            continue
        df = pd.read_parquet(processed / f"nhanes_{key}.parquet").dropna(subset=[f"target_{disease}"])
        splits = pd.read_csv(config.split_file(disease))
        train = df[df["SEQN"].isin(set(splits.loc[splits["split"] == "train", "SEQN"]))]
        bg = train.sample(n=config.SHAP_BACKGROUND_SIZE, random_state=config.SHAP_BACKGROUND_SEED)
        bg[["SEQN", *features]].reset_index(drop=True).to_parquet(out_path, index=False)
        print(f"wrote {out_path.name} ({config.SHAP_BACKGROUND_SIZE} rows from {len(train)} training rows)")


if __name__ == "__main__":
    main()
