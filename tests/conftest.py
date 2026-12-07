import pytest

from src.core.config import settings
from src.core.train import train_pipeline


@pytest.fixture(scope="session", autouse=True)
def ensure_model_artifacts():
    champ_path = settings.artifacts_dir / "champion_v1.joblib"
    chall_path = settings.artifacts_dir / "challenger_v2.joblib"
    if not champ_path.exists() or not chall_path.exists():
        train_pipeline()
