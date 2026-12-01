#Sovrascrive metriche/modelli già create

import json
import logging
import urllib.request
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit

from src.core.config import FEATURE_COLS, settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CMAPSS_URLS = [
    "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/refs/heads/master/CMAPSSData/train_FD001.txt",
    "https://raw.githubusercontent.com/jiaxiang-cheng/CMAPSS-RUL/master/CMAPSSData/train_FD001.txt",
]

RAW_COLUMNS = (
    ["unit_nr", "time_cycles", "setting_1", "setting_2", "setting_3"]
    + [f"s_{i}" for i in range(1, 22)]
)


def download_dataset(dest_path: Path) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        logger.info("Dataset già presente in %s", dest_path)
        return dest_path

    for url in CMAPSS_URLS:
        try:
            logger.info("Download NASA CMAPSS FD001 da %s...", url)
            urllib.request.urlretrieve(url, dest_path)
            logger.info("Download completato (%d bytes)", dest_path.stat().st_size)
            return dest_path
        except Exception as exc:
            logger.warning("Mirror fallito (%s): %s", url, exc)

    raise RuntimeError("Impossibile scaricare train_FD001.txt da nessun mirror.")


def load_and_prepare(raw_path: Path, rul_clip: int) -> pd.DataFrame:
    df = pd.read_csv(raw_path, sep=r"\s+", header=None, names=RAW_COLUMNS)
    max_cycles = df.groupby("unit_nr")["time_cycles"].transform("max")
    df["RUL"] = (max_cycles - df["time_cycles"]).clip(upper=rul_clip)
    return df


def train_pipeline() -> dict:
    raw_path = download_dataset(settings.data_dir / "train_FD001.txt")
    df = load_and_prepare(raw_path, settings.rul_clip_max)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42) 
    train_idx, val_idx = next(splitter.split(df, df["RUL"], groups=df["unit_nr"])) #Mantiene le unità distinte divise

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    X_train, y_train = train_df[FEATURE_COLS], train_df["RUL"]
    X_val, y_val = val_df[FEATURE_COLS], val_df["RUL"]

    # Champion v1: modello conservativo di riferimento
    champion = lgb.LGBMRegressor(
        n_estimators=100,
        max_depth=4,
        num_leaves=15,
        learning_rate=0.05,
        random_state=42,
        verbose=-1,
    )
    champion.fit(X_train, y_train)
    champ_preds = champion.predict(X_val)

    # Challenger v2: modello candidato con maggiore capacità
    challenger = lgb.LGBMRegressor(
        n_estimators=250,
        max_depth=6,
        num_leaves=31,
        learning_rate=0.03,
        subsample_for_bin=50000,
        random_state=42,
        verbose=-1,
    )
    challenger.fit(X_train, y_train)
    chall_preds = challenger.predict(X_val)

    metrics = {
        "champion_v1": {
            "rmse": round(float(root_mean_squared_error(y_val, champ_preds)), 4),
            "mae": round(float(mean_absolute_error(y_val, champ_preds)), 4),
        },
        "challenger_v2": {
            "rmse": round(float(root_mean_squared_error(y_val, chall_preds)), 4),
            "mae": round(float(mean_absolute_error(y_val, chall_preds)), 4),
        },
        "n_train_rows": len(train_df),
        "n_val_rows": len(val_df),
    }

    #Salva i due stimatori negli artifact in .joblib e reference data in partquet
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion, settings.artifacts_dir / "champion_v1.joblib")
    joblib.dump(challenger, settings.artifacts_dir / "challenger_v2.joblib")

    # Reference dataset per Evidently AI (feature + predizione baseline)
    ref_df = X_val.copy()
    ref_df["prediction"] = np.clip(champ_preds, 0, settings.rul_clip_max)
    ref_df.to_parquet(settings.artifacts_dir / "reference_data.parquet", index=False)

    metrics_path = settings.artifacts_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    logger.info("Metriche validazione: %s", json.dumps(metrics))
    return metrics


if __name__ == "__main__":
    train_pipeline()