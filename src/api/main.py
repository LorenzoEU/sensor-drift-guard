import logging
import time
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.api.schemas import PredictionResponse, SensorReadingRequest
from src.core.config import FEATURE_COLS, settings
from src.core.database import PredictionLog, get_db, init_db
from src.monitoring.drift import compute_drift_report

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    champ_path = settings.artifacts_dir / "champion_v1.joblib"
    chall_path = settings.artifacts_dir / "challenger_v2.joblib"

    if not champ_path.exists() or not chall_path.exists():
        raise RuntimeError("Artefatti modello mancanti. Esegui prima: python -m src.core.train")

    app.state.champion = joblib.load(champ_path)
    app.state.challenger = joblib.load(chall_path)
    if not getattr(app.state, "skip_init_db", False):
        init_db()
    logger.info("Modelli champion_v1 e challenger_v2 caricati in memoria.")
    yield


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "models_loaded": hasattr(app.state, "champion") and hasattr(app.state, "challenger"),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_rul(payload: SensorReadingRequest, db: Session = Depends(get_db)):
    feature_dict = {col: getattr(payload, col) for col in FEATURE_COLS}
    X_input = np.array([[feature_dict[col] for col in FEATURE_COLS]], dtype=np.float64)

    t0 = time.perf_counter()
    raw_champ = float(app.state.champion.booster_.predict(X_input)[0])
    champ_latency_ms = (time.perf_counter() - t0) * 1000.0
    champ_rul = round(float(np.clip(raw_champ, 0.0, settings.rul_clip_max)), 2)

    shadow_ok = True
    try:
        t1 = time.perf_counter()
        raw_chall = float(app.state.challenger.booster_.predict(X_input)[0])
        chall_latency_ms = (time.perf_counter() - t1) * 1000.0
        chall_rul = round(float(np.clip(raw_chall, 0.0, settings.rul_clip_max)), 2)
    except Exception as exc:
        logger.exception("Errore durante shadow inference challenger_v2: %s", exc)
        shadow_ok = False
        chall_rul = champ_rul
        chall_latency_ms = 0.0

    log_entry = PredictionLog(
        unit_id=payload.unit_id,
        features=feature_dict,
        champion_rul=champ_rul,
        challenger_rul=chall_rul,
        rul_delta=round(chall_rul - champ_rul, 2),
        champion_latency_ms=round(champ_latency_ms, 3),
        challenger_latency_ms=round(chall_latency_ms, 3),
    )
    db.add(log_entry)
    db.commit()

    return PredictionResponse(
        unit_id=payload.unit_id,
        predicted_rul=champ_rul,
        model_version="champion_v1",
        latency_ms=round(champ_latency_ms, 3),
        shadow_executed=shadow_ok,
    )


@app.get("/shadow/summary")
def shadow_summary(db: Session = Depends(get_db)):
    stmt = select(
        func.count(PredictionLog.id),
        func.avg(PredictionLog.champion_rul),
        func.avg(PredictionLog.challenger_rul),
        func.avg(func.abs(PredictionLog.rul_delta)),
        func.avg(PredictionLog.champion_latency_ms),
        func.avg(PredictionLog.challenger_latency_ms),
    )
    row = db.execute(stmt).one()
    if row[0] == 0:
        raise HTTPException(status_code=404, detail="Nessuna predizione registrata nel database.")

    return {
        "total_predictions": row[0],
        "avg_champion_rul": round(float(row[1]), 2),
        "avg_challenger_rul": round(float(row[2]), 2),
        "mean_abs_delta_rul": round(float(row[3]), 2),
        "avg_champion_latency_ms": round(float(row[4]), 3),
        "avg_challenger_latency_ms": round(float(row[5]), 3),
    }


@app.get("/monitor/drift")
def get_drift_report(
    window_size: int = Query(default=100, ge=5, le=2000),
    db: Session = Depends(get_db),
):
    return compute_drift_report(db, window_size=window_size)


@app.get("/samples")
def get_reference_samples(n: int = Query(default=5, ge=1, le=50)):
    ref_path = settings.artifacts_dir / "reference_data.parquet"
    if not ref_path.exists():
        raise HTTPException(status_code=404, detail="reference_data.parquet non trovato.")

    df = pd.read_parquet(ref_path)
    sample_df = df.sample(n=min(n, len(df)))
    records = [{col: round(float(row[col]), 4) for col in FEATURE_COLS} for _, row in sample_df.iterrows()]
    return {"samples": records}
