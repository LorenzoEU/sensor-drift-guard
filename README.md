Il progetto è utilizzabile come:
1. Produzione/Demo usando `docker compose up -d` e avvia PostgreSQL, FastAPI, Streamlit. Dati da sensori vengono inviati a POST/predict ricevendo risposta da modello champion, mentre modello challenger agisce in shadow mode salvando i log in Postgres per valutarne differenze. Vengono monitorati data e prediction drift.
2. Sviluppo/Training usando `uv run pytest -v` dopo aver modificato feature/hyperparameters in `src/core/train.py`, verificando se modello superi threshold RMSE < 22 e comunichi correttamente in API. Quindi si può aprire pool request.



# Sensor RUL & Drift Guard

Sistema end-to-end di **Manutenzione Predittiva (Remaining Useful Life)** e **Monitoraggio del Drift** su motori turbofan (dataset NASA CMAPSS FD001).

## Architettura del Sistema

Il sistema è disaccoppiato in tre servizi containerizzati orchestrati via Docker Compose:

1. **PostgreSQL (`db`):** Scrittura di dati in ingresso (`JSON`), predizioni dei modelli (principale e candidato (agisce in shadow mode)), e delle latenze di inferenza.
2. **FastAPI Inference & Monitoring Engine (`api` — porta `8000`):**
   * `POST /predict`: validazione rigorosa del payload (blocco di valori `NaN`/`Inf`), inferenza primaria tramite `champion_v1`, esecuzione isolata in **Shadow Deployment** di `challenger_v2` e logging transazionale su DB.
   * `GET /monitor/drift`: analisi statistica su finestra mobile tramite **Evidently AI** confrontando le ultime N letture di produzione con la baseline `reference_data.parquet`.
   * `GET /shadow/summary`: telemetria comparativa (RUL medio, divergenza assoluta media, latenze) tra Champion e Challenger.
3. **Control Room UI (`ui` — porta `8501`):** dashboard interattiva in **Streamlit** per simulare telemetrie di flotta, iniettare starature su alcuni sensori, ispezionare gli allarmi di drift e valutare i modelli.


## Concetti MLOps & Data Science Implementati

* **Prevenzione del Data Leakage (`GroupShuffleSplit`):** lo split train/validation viene eseguito raggruppando per `unit_nr` (singolo motore), evitando che cicli adiacenti dello stesso motore finiscano sia in training sia in validation.
* **Piecewise-Linear RUL Clipping:** il target RUL viene limitato superiormente a `125` cicli, poiché il degrado fisico del turbofan diventa osservabile dopo gran parte della vita operativa.
* **Shadow Deployment Isolato:** `challenger_v2` riceve il traffico reale di produzione in parallelo a `champion_v1`, ma eventuali eccezioni o latenze vengono catturate senza impattare il client pubblico.
* **Calibrazione Statistica del Drift (Kolmogorov-Smirnov vs Wasserstein):** utilizzo esplicito del test di Kolmogorov-Smirnov (`num_method="ks"`, $\alpha = 0.05$) con soglia di consenso multi-sensore ($\ge 30\%$ delle feature) per evitare il bias da campione finito $O(1/\sqrt{n})$ su finestre mobili ridotte e controllare il *Family-Wise Error Rate*.
* **Docker Multi-Stage Build con `uv`:** separazione tra stadio *builder* (risoluzione deterministica tramite `uv.lock`) e stadio *runtime* leggero (`python:3.12-slim` + `libgomp1`), sfruttando il layer caching per rebuild istantanei.
* **CI/CD & Model Gate (GitHub Actions):** ogni Pull Request verso `main` esegue linting (`ruff`), test di contratto API su SQLite in-memory (`pytest`), verifica di build Docker e un **Model Gate automatico** che blocca il merge se l'RMSE sul validation set supera `22.0` cicli.

---

## Quickstart Operativo

### 1. Avvio con Docker Compose (Consigliato)
```bash
docker compose up --build -d
Control Room (Streamlit): http://localhost:8501
Documentazione Interattiva API (Swagger): http://localhost:8000/docs
Arresto dello stack: docker compose down
```

### 2. Avvio con Docker Compose (Consigliato)
```bash
#Installa le dipendenze esatte dal lockfile
uv sync --frozen
#Esegui il training e genera gli artefatti in artifacts/
uv run python -m src.core.train
#Esegui e suite di test
uv run ruff check src tests
uv run pytest -v

```


## Struttura Repository

sensor-drift-guard/

├── .github/workflows/ci.yml   # Pipeline CI: Ruff, Pytest Model Gate, Docker Build

├── src/

│   ├── api/                   # FastAPI app, lifespan, endpoint e schemi Pydantic
│   ├── core/                  # Configurazione, modelli SQLAlchemy, pipeline di training
│   ├── monitoring/            # Motore di analisi drift con Evidently AI
│   └── ui/                    # Dashboard Streamlit (Control Room)
├── tests/                     # Test di contratto API e Model Gate automatico
├── Dockerfile                 # Build multi-stage (builder + runtime slim)
├── docker-compose.yml         # Orchestrazione Postgres + FastAPI + Streamlit
└── pyproject.toml             # Dipendenze, configurazione Ruff e Pytest
