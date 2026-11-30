import os
import sys

from fastapi.testclient import TestClient

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from main import app  # noqa: E402

client = TestClient(app)


def test_health_and_metrics():
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] is True
    assert body["live_models_loaded"] is True
    assert body["trains_count"] == 50

    m_res = client.get("/metrics")
    assert m_res.status_code == 200
    metrics = m_res.json()
    assert metrics["validation_strategy"] == "chronological_date_split"
    assert metrics["live_propagation_models"]["arrival"]["r2"] > 0.9


def test_trains_and_train_stats():
    res = client.get("/trains")
    assert res.status_code == 200
    trains = res.json()
    assert len(trains) == 50
    names = [t["train_name"] for t in trains]
    assert "12129 - AZAD HIND EXP" in names

    s_res = client.get("/stats/12129 - AZAD HIND EXP")
    assert s_res.status_code == 200
    stations = s_res.json()
    assert "PUNE" in stations
    assert "HWH" in stations
    assert stations["PUNE"]["is_origin"] is True
    assert stations["HWH"]["is_terminus"] is True
    assert stations["HWH"]["station_name"] != ""


def test_predict_origin_terminus_and_live_propagation():
    # Origin station: arrival delay must be None
    origin_res = client.post("/predict", json={
        "train_name": "12129 - AZAD HIND EXP",
        "station": "PUNE",
        "station_index": 0,
        "day_of_week": 0,
        "is_holiday": 0,
    })
    assert origin_res.status_code == 200
    origin_data = origin_res.json()
    assert origin_data["is_origin"] is True
    assert origin_data["predicted_arrival_delay_mins"] is None
    assert origin_data["predicted_departure_delay_mins"] is not None
    assert origin_data["mode"] == "context_only"

    # Terminus station: departure delay must be None
    term_res = client.post("/predict", json={
        "train_name": "12129 - AZAD HIND EXP",
        "station": "HWH",
        "station_index": 33,
        "day_of_week": 0,
        "is_holiday": 0,
        "prev_delay_mins": 120.0,
    })
    assert term_res.status_code == 200
    term_data = term_res.json()
    assert term_data["is_terminus"] is True
    assert term_data["predicted_departure_delay_mins"] is None
    assert term_data["predicted_arrival_delay_mins"] is not None
    assert term_data["mode"] == "live_propagation"


def test_route_predict():
    res = client.post("/route-predict", json={
        "train_name": "12129 - AZAD HIND EXP",
        "day_of_week": 1,
        "is_holiday": 0,
        "initial_delay_mins": 30.0,
    })
    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "live_propagation"
    assert body["summary"]["total_stops"] >= 30
    assert body["stops"][0]["is_origin"] is True
    assert body["stops"][0]["predicted_arrival_delay_mins"] is None
    assert body["stops"][0]["predicted_departure_delay_mins"] == 30.0
    assert body["stops"][-1]["is_terminus"] is True
    assert body["stops"][-1]["predicted_departure_delay_mins"] is None
