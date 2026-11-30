import json
import os
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Train Scheduling ML API")

default_origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
env_origins = os.getenv("ALLOWED_ORIGINS", "")
allowed_origins = [o.strip() for o in env_origins.split(",") if o.strip()] or default_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(__file__)
ML_DIR = os.path.join(BASE_DIR, "ml_engine")


def _load_json(path: str, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


stats_data = _load_json(os.path.join(BASE_DIR, "stats_baseline.json"), {})
station_metadata = _load_json(os.path.join(BASE_DIR, "station_metadata.json"), {})
model_metrics = _load_json(os.path.join(ML_DIR, "model_metrics.json"), {})

try:
    rf_arr = joblib.load(os.path.join(ML_DIR, "rf_arrival_model.joblib"))
    rf_dep = joblib.load(os.path.join(ML_DIR, "rf_departure_model.joblib"))
    encoders = joblib.load(os.path.join(ML_DIR, "encoders.joblib"))
    models_loaded = True
except FileNotFoundError:
    rf_arr = rf_dep = encoders = None
    models_loaded = False

try:
    rf_arr_live = joblib.load(os.path.join(ML_DIR, "rf_arrival_live_model.joblib"))
    rf_dep_live = joblib.load(os.path.join(ML_DIR, "rf_departure_live_model.joblib"))
    live_models_loaded = True
except FileNotFoundError:
    rf_arr_live = rf_dep_live = None
    live_models_loaded = False


class PredictionRequest(BaseModel):
    train_name: str
    station: str
    station_index: int
    day_of_week: int
    is_holiday: int
    scheduled_hour: Optional[int] = None
    prev_delay_mins: Optional[float] = None
    segment_mins: Optional[float] = None
    weather: Optional[str] = None


class RoutePredictionRequest(BaseModel):
    train_name: str
    day_of_week: int
    is_holiday: int
    initial_delay_mins: Optional[float] = None


def _predict_stop(
    train_encoded: int,
    station_encoded: int,
    station_index: int,
    day_of_week: int,
    is_holiday: int,
    sched_hour: int,
    segment_mins: float,
    prev_delay_mins: Optional[float],
    is_origin: bool,
    is_terminus: bool,
):
    use_live = prev_delay_mins is not None and live_models_loaded
    row = {
        "Train_Name_Encoded": train_encoded,
        "Station_Encoded": station_encoded,
        "Station_Index": station_index,
        "Day_of_Week": day_of_week,
        "Is_Holiday": is_holiday,
        "Scheduled_Hour": sched_hour,
    }
    if use_live:
        row["Segment_Mins"] = segment_mins
        row["Prev_Delay_Mins"] = float(prev_delay_mins)
        features = pd.DataFrame([row])
        arr_pred = None if is_origin else round(float(rf_arr_live.predict(features)[0]), 1)
        dep_pred = None if is_terminus else round(float(rf_dep_live.predict(features)[0]), 1)
        mode = "live_propagation"
    else:
        features = pd.DataFrame([row])
        arr_pred = None if is_origin else round(float(rf_arr.predict(features)[0]), 1)
        dep_pred = None if is_terminus else round(float(rf_dep.predict(features)[0]), 1)
        mode = "context_only"

    return arr_pred, dep_pred, mode


@app.get("/")
def root():
    return {"message": "Train Scheduling API is running."}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": models_loaded,
        "live_models_loaded": live_models_loaded,
        "trains_count": len(stats_data),
    }


@app.get("/metrics")
def get_metrics():
    if not model_metrics:
        raise HTTPException(status_code=404, detail="Model metrics not found. Run training script.")
    return model_metrics


@app.get("/trains")
def get_trains():
    if not stats_data:
        raise HTTPException(status_code=404, detail="Stats data not found. Run statistical baseline script.")
    trains = []
    for train_name, stations_map in stats_data.items():
        codes = list(stations_map.keys())
        origin_code = codes[0] if codes else ""
        dest_code = codes[-1] if codes else ""
        origin_name = stations_map.get(origin_code, {}).get("station_name", origin_code)
        dest_name = stations_map.get(dest_code, {}).get("station_name", dest_code)
        trains.append({
            "train_name": train_name,
            "station_count": len(codes),
            "origin": f"{origin_name} ({origin_code})" if origin_code else "",
            "terminus": f"{dest_name} ({dest_code})" if dest_code else "",
        })
    return trains


@app.get("/stats")
def get_stats():
    if not stats_data:
        raise HTTPException(status_code=404, detail="Stats data not found. Run statistical baseline script.")
    return stats_data


@app.get("/stats/{train_name}")
def get_train_stats(train_name: str):
    if train_name not in stats_data:
        raise HTTPException(status_code=404, detail=f"Train '{train_name}' not found.")
    return stats_data[train_name]


@app.post("/predict")
def predict_delay(req: PredictionRequest):
    if not models_loaded:
        raise HTTPException(status_code=500, detail="Models not loaded. Run training script.")

    try:
        train_encoded = int(encoders["train"].transform([req.train_name])[0])
        station_encoded = int(encoders["station"].transform([req.station])[0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    station_info = stats_data.get(req.train_name, {}).get(req.station, {})
    sched_hour = req.scheduled_hour if req.scheduled_hour is not None else station_info.get("scheduled_hour", 0)
    segment_mins = req.segment_mins if req.segment_mins is not None else station_info.get("segment_mins", 0.0)
    is_origin = bool(station_info.get("is_origin", False))
    is_terminus = bool(station_info.get("is_terminus", False))

    arr_pred, dep_pred, mode = _predict_stop(
        train_encoded=train_encoded,
        station_encoded=station_encoded,
        station_index=req.station_index,
        day_of_week=req.day_of_week,
        is_holiday=req.is_holiday,
        sched_hour=sched_hour,
        segment_mins=segment_mins,
        prev_delay_mins=req.prev_delay_mins,
        is_origin=is_origin,
        is_terminus=is_terminus,
    )

    return {
        "predicted_arrival_delay_mins": arr_pred,
        "predicted_departure_delay_mins": dep_pred,
        "is_origin": is_origin,
        "is_terminus": is_terminus,
        "mode": mode,
    }


@app.post("/route-predict")
def predict_route(req: RoutePredictionRequest):
    if not models_loaded:
        raise HTTPException(status_code=500, detail="Models not loaded. Run training script.")
    if req.train_name not in stats_data:
        raise HTTPException(status_code=404, detail=f"Train '{req.train_name}' not found.")

    try:
        train_encoded = int(encoders["train"].transform([req.train_name])[0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    stations_map = stats_data[req.train_name]
    ordered_stations = sorted(stations_map.items(), key=lambda kv: kv[1].get("station_index", 0))

    stops = []
    running_prev_delay = req.initial_delay_mins
    total_buffer = 0.0
    mode_used = "context_only"

    for station_code, info in ordered_stations:
        try:
            station_encoded = int(encoders["station"].transform([station_code])[0])
        except Exception:
            continue

        is_origin = bool(info.get("is_origin", False))
        is_terminus = bool(info.get("is_terminus", False))

        if is_origin and req.initial_delay_mins is not None:
            # At origin, initial_delay_mins seeds the departure delay
            arr_pred = None
            dep_pred = round(float(req.initial_delay_mins), 1)
            mode_used = "live_propagation"
        else:
            arr_pred, dep_pred, mode_used = _predict_stop(
                train_encoded=train_encoded,
                station_encoded=station_encoded,
                station_index=int(info.get("station_index", 0)),
                day_of_week=req.day_of_week,
                is_holiday=req.is_holiday,
                sched_hour=int(info.get("scheduled_hour", 0)),
                segment_mins=float(info.get("segment_mins", 0.0)),
                prev_delay_mins=running_prev_delay,
                is_origin=is_origin,
                is_terminus=is_terminus,
            )

        if running_prev_delay is not None:
            next_seed = dep_pred if dep_pred is not None else arr_pred
            if next_seed is not None:
                running_prev_delay = next_seed

        rec_buffer = float(info.get("recommended_buffer_mins", 0.0))
        total_buffer += rec_buffer

        stops.append({
            "station": station_code,
            "station_name": info.get("station_name", station_code),
            "station_index": int(info.get("station_index", 0)),
            "scheduled_arrival": info.get("scheduled_arrival", ""),
            "scheduled_departure": info.get("scheduled_departure", ""),
            "is_origin": is_origin,
            "is_terminus": is_terminus,
            "predicted_arrival_delay_mins": arr_pred,
            "predicted_departure_delay_mins": dep_pred,
            "mean_arr_delay": info.get("mean_arr_delay", 0.0),
            "p85_arr_delay": info.get("p85_arr_delay", 0.0),
            "recommended_buffer_mins": rec_buffer,
            "sample_count": info.get("sample_count", 0),
        })

    final_arr = stops[-1]["predicted_arrival_delay_mins"] if stops else None
    return {
        "train_name": req.train_name,
        "mode": mode_used,
        "summary": {
            "total_stops": len(stops),
            "total_recommended_buffer_mins": round(total_buffer, 1),
            "final_predicted_arrival_delay_mins": final_arr,
        },
        "stops": stops,
    }
