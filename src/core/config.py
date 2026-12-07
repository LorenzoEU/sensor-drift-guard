from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Centralizza progetto qui definendo colonne attese, parametri da leggere da variabili/env
# Usa tipizzazione pydantic

ROOT_DIR = Path(__file__).resolve().parents[2]  # sensor-drift-guard

# Fissa ordine e nomi delle stringhe (sensori turbofan con varianza non nulla)
FEATURE_COLS: list[str] = [
    "s_2",
    "s_3",
    "s_4",
    "s_7",
    "s_8",
    "s_9",
    "s_11",
    "s_12",
    "s_13",
    "s_14",
    "s_15",
    "s_17",
    "s_20",
    "s_21",
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Sensor RUL & Drift Guard"
    data_dir: Path = ROOT_DIR / "data"
    artifacts_dir: Path = ROOT_DIR / "artifacts"
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/rul_guard"  # Da cambiare in produzione (così è solo per locale9)

    rul_clip_max: int = 125
    rmse_threshold: float = 22


settings = Settings()
