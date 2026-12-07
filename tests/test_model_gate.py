import json

import joblib
import pandas as pd

from src.core.config import FEATURE_COLS, settings
from src.core.train import train_pipeline


def test_training_and_rmse_model_gate():
    metrics = train_pipeline()

    champ_rmse = metrics["champion_v1"]["rmse"]
    chall_rmse = metrics["challenger_v2"]["rmse"]

    assert champ_rmse < settings.rmse_threshold, f"MODEL GATE FAILED: champion_v1 RMSE ({champ_rmse}) >= soglia ({settings.rmse_threshold})"
    assert chall_rmse < settings.rmse_threshold, f"MODEL GATE FAILED: challenger_v2 RMSE ({chall_rmse}) >= soglia ({settings.rmse_threshold})"


def test_artifacts_integrity():
    assert (settings.artifacts_dir / "champion_v1.joblib").exists()
    assert (settings.artifacts_dir / "challenger_v2.joblib").exists()
    assert (settings.artifacts_dir / "metrics.json").exists()

    model = joblib.load(settings.artifacts_dir / "champion_v1.joblib")
    assert hasattr(model, "predict")

    ref_df = pd.read_parquet(settings.artifacts_dir / "reference_data.parquet")
    expected_cols = [*FEATURE_COLS, "prediction"]
    assert list(ref_df.columns) == expected_cols
    assert not ref_df.isna().any().any()

    saved_metrics = json.loads((settings.artifacts_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "champion_v1" in saved_metrics and "challenger_v2" in saved_metrics
