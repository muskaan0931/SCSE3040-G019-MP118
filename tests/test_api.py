"""Tests for the MP118 FastAPI prediction service."""

from fastapi.testclient import TestClient

from app.main import app, get_model


class DummyModel:
    def predict(self, frame):
        # A deterministic value makes API tests independent of model training.
        return [123.45] * len(frame)


client = TestClient(app)


VALID_PAYLOAD = {
    "trip_hours": 6.5,
    "distance_from_shore_km": 18.0,
    "crew": 5,
    "wave_height_m": 1.2,
    "water_temp_c": 27.5,
    "net_length_m": 450,
    "boat": "trawler",
    "harbour": "Lagoon",
}


def setup_function():
    get_model.cache_clear()


def teardown_function():
    get_model.cache_clear()


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_numeric_prediction(monkeypatch):
    monkeypatch.setattr("app.main.get_model", lambda: DummyModel())
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    assert response.json() == {"prediction": 123.45}


def test_predict_rejects_distance_above_150():
    payload = {**VALID_PAYLOAD, "distance_from_shore_km": 151}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_negative_wave_height():
    payload = {**VALID_PAYLOAD, "wave_height_m": -0.1}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_missing_feature():
    payload = {key: value for key, value in VALID_PAYLOAD.items() if key != "crew"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_extra_feature():
    payload = {**VALID_PAYLOAD, "catch_kg": 999}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
