import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.main import app
from src.core.database import Base, get_db

SAMPLE_PAYLOAD = {
    "unit_id": "test-engine-01",
    "s_2": 642.35,
    "s_3": 1589.70,
    "s_4": 1400.60,
    "s_7": 554.36,
    "s_8": 2388.06,
    "s_9": 9046.19,
    "s_11": 47.47,
    "s_12": 521.66,
    "s_13": 2388.02,
    "s_14": 8138.62,
    "s_15": 8.4195,
    "s_17": 392.0,
    "s_20": 39.06,
    "s_21": 23.4190,
}


@pytest.fixture()
def client():
    test_engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.state.skip_init_db = True
    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()
    app.state.skip_init_db = False


def test_health_endpoint(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] is True


def test_predict_and_shadow_logging(client: TestClient):
    res = client.post("/predict", json=SAMPLE_PAYLOAD)
    assert res.status_code == 200
    data = res.json()
    assert data["unit_id"] == "test-engine-01"
    assert 0.0 <= data["predicted_rul"] <= 125.0
    assert data["model_version"] == "champion_v1"
    assert data["shadow_executed"] is True

    summary_res = client.get("/shadow/summary")
    assert summary_res.status_code == 200
    assert summary_res.json()["total_predictions"] == 1


def test_rejects_nan_sensor_reading(client: TestClient):
    # JSON standard non ammette NaN: FastAPI/Starlette restituisce 422 o ValueError lato client
    res = client.post(
        "/predict",
        content='{"unit_id":"bad","s_2":642,"s_3":1589,"s_4":"NaN","s_7":554,"s_8":2388,"s_9":9046,"s_11":47,"s_12":521,"s_13":2388,"s_14":8138,"s_15":8.4,"s_17":392,"s_20":39,"s_21":23.4}',
        headers={"Content-Type": "application/json"},
    )
    assert res.status_code == 422
