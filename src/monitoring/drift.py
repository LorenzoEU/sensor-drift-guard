import json
import pandas as pd
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from src.core.config import FEATURE_COLS, settings
from src.core.database import PredictionLog

try:
    from evidently import Report
    from evidently.presets import DataDriftPreset
except ImportError:
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report


def build_current_dataframe(db: Session, window_size: int = 100) -> pd.DataFrame:
    stmt = (
        select(PredictionLog)
        .order_by(desc(PredictionLog.created_at))
        .limit(window_size)
    )
    logs = db.execute(stmt).scalars().all()

    if not logs:
        return pd.DataFrame(columns=[*FEATURE_COLS, "prediction"])

    rows = []
    for entry in reversed(logs):
        row = {col: float(entry.features[col]) for col in FEATURE_COLS}
        row["prediction"] = float(entry.champion_rul)
        rows.append(row)

    return pd.DataFrame(rows)


def compute_drift_report(db: Session, window_size: int = 100) -> dict:
    ref_path = settings.artifacts_dir / "reference_data.parquet"
    if not ref_path.exists():
        raise FileNotFoundError("reference_data.parquet non trovato. Esegui prima il training.")

    reference_df = pd.read_parquet(ref_path)
    current_df = build_current_dataframe(db, window_size=window_size)

    if len(current_df) < 5:
        return {
            "status": "insufficient_data",
            "message": f"Servono almeno 5 predizioni per stimare il drift (attuali: {len(current_df)}).",
            "current_samples": len(current_df),
            "reference_samples": len(reference_df),
        }

    report = Report(metrics=[DataDriftPreset(num_method="ks", num_threshold=0.05)])
    snapshot = report.run(reference_data=reference_df, current_data=current_df)
    raw_dict = snapshot.dict() if hasattr(snapshot, "dict") else json.loads(snapshot.json())

    drifted_features: list[str] = []
    prediction_drifted = False
    drift_share = 0.0

    for metric in raw_dict.get("metrics", []):
        cfg = metric.get("config", {})
        metric_type = str(cfg.get("type", ""))
        value = metric.get("value")

        if "DriftedColumnsCount" in metric_type and isinstance(value, dict):
            drift_share = float(value.get("share", 0.0))

        elif "ValueDrift" in metric_type:
            col_name = str(cfg.get("column", ""))
            threshold = float(cfg.get("threshold", 0.05))
            method = str(cfg.get("method", "")).lower()
            score = float(value) if isinstance(value, (int, float)) else None

            is_p_value = any(k in method for k in ("p_value", "ks", "k-s", "chi", "z", "fisher", "mann"))
            is_drifted = (
                score is not None
                and ((score < threshold) if is_p_value else (score > threshold))
            )

            if is_drifted and col_name:
                if col_name == "prediction":
                    prediction_drifted = True
                else:
                    drifted_features.append(col_name)

    return {
        "status": "ok",
        "reference_samples": len(reference_df),
        "current_samples": len(current_df),
        "dataset_drift_detected": len(drifted_features) >= max(1, int(0.3 * len(FEATURE_COLS))),
        "drift_share": round(drift_share, 3),
        "prediction_drift_detected": prediction_drifted,
        "drifted_features": sorted(drifted_features),
        "n_drifted_features": len(drifted_features),
    }


