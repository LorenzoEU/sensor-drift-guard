import logging #Traccia errori
import time
from contextlib import asynccontextmanager #Permette scrittura asincrona (yield)

import joblib #Carica modelli
import numpy as np
from fastapi import Depends, FastAPI, HTTPException #Per iniezione dipendenze, creare app ASGI (Asynchronous Server Gateway Interface) tramite server Uvicorn, eccezioni
from sqlalchemy import func, select #Per query
from sqlalchemy.orm import Session

#Altre cose già presenti
from src.api.schemas import PredictionResponse, SensorReadingRequest
from src.core.config import FEATURE_COLS, settings
from src.core.database import PredictionLog, get_db, init_db

logger = logging.getLogger(__name__)


@asynccontextmanager
#Attiva ciclo di vita dell'applicazione. 
#Carica modelli e garantisce presenza di tabella predictions prima di servire richieste
async def lifespan(app: FastAPI):
    champ_path = settings.artifacts_dir / "champion_v1.joblib"
    chall_path = settings.artifacts_dir / "challenger_v2.joblib"

    if not champ_path.exists() or not chall_path.exists():
        raise RuntimeError("Artefatti modello mancanti. Esegui prima: python -m src.core.train")

    app.state.champion = joblib.load(champ_path)
    app.state.challenger = joblib.load(chall_path)
    init_db()
    logger.info("Modelli champion_v1 e challenger_v2 caricati in memoria.")
    yield

#Istanzia l'app collegando titolo, versione e lifespan
app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)

#Verifica presenza dei modelli (def è sincrono)
# Endpoint Asincroni: Vengono eseguiti direttamente nel ciclo di eventi. ⁠ Se si usano operazioni non bloccanti (await), FastAPI può gestire migliaia di connessioni concorrenti in modo efficiente. ⁠
# Endpoint Sincroni: Vengono eseguiti in un pool di thread. ⁠ Questo evita di bloccare il ciclo di eventi, permettendo al server di accettare nuove richieste mentre un thread elabora un'operazione lunga o bloccante. 
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "models_loaded": hasattr(app.state, "champion") and hasattr(app.state, "challenger"),
    }


#Prepara input (payload già pydantic evaluated)
@app.post("/predict", response_model=PredictionResponse)
def predict_rul(payload: SensorReadingRequest, db: Session = Depends(get_db)):
    feature_dict = {col: getattr(payload, col) for col in FEATURE_COLS}
    X_input = np.array([[feature_dict[col] for col in FEATURE_COLS]], dtype=np.float64)

    #Inferenza primaria: Champion v1
    t0 = time.perf_counter()
    raw_champ = float(app.state.champion.predict(X_input)[0])
    champ_latency_ms = (time.perf_counter() - t0) * 1000.0
    champ_rul = round(float(np.clip(raw_champ, 0.0, settings.rul_clip_max)), 2)

    #Shadow Inference: Challenger v2 (isolata da errori)
    shadow_ok = True
    try:
        t1 = time.perf_counter()
        raw_chall = float(app.state.challenger.predict(X_input)[0])
        chall_latency_ms = (time.perf_counter() - t1) * 1000.0
        chall_rul = round(float(np.clip(raw_chall, 0.0, settings.rul_clip_max)), 2) #Clippa la RUL in intervallo sensato
    except Exception as exc: #Assegna fallback se challenger ha sbagliato
        logger.exception("Errore durante shadow inference challenger_v2: %s", exc)
        shadow_ok = False
        chall_rul = champ_rul
        chall_latency_ms = 0.0

    #Scrittura su PostgreSQL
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

#Endpoint per osservabilitò. Aggrega direttamente dal DB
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