import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

BASE_FEATURES = [
    "Train_Name_Encoded",
    "Station_Encoded",
    "Station_Index",
    "Day_of_Week",
    "Is_Holiday",
    "Scheduled_Hour",
]

LIVE_FEATURES = BASE_FEATURES + [
    "Segment_Mins",
    "Prev_Delay_Mins",
]


def _train_chronological(
    df: pd.DataFrame,
    features: list[str],
    target_col: str,
    cutoff_date: str,
    label: str,
):
    subset = df.dropna(subset=[target_col]).copy()
    train_df = subset[subset["Date"] < cutoff_date]
    test_df = subset[subset["Date"] >= cutoff_date]

    # Fallback if a single-date file is passed
    if len(train_df) == 0 or len(test_df) == 0:
        split_idx = int(len(subset) * 0.8)
        train_df = subset.iloc[:split_idx]
        test_df = subset.iloc[split_idx:]

    eval_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    eval_model.fit(train_df[features], train_df[target_col])
    preds = eval_model.predict(test_df[features])

    r2 = float(r2_score(test_df[target_col], preds))
    mae = float(mean_absolute_error(test_df[target_col], preds))
    print(
        f"{label} -> Chronological R^2: {r2:.4f}, MAE: {mae:.2f} mins "
        f"(train={len(train_df):,}, test={len(test_df):,})"
    )

    # Refit on 100% of available historical records for deployment
    full_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    full_model.fit(subset[features], subset[target_col])

    metrics = {
        "r2": round(r2, 4),
        "mae_mins": round(mae, 2),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "total_rows": int(len(subset)),
    }
    return full_model, metrics


def train_delay_model():
    models_dir = os.path.dirname(__file__)
    data_path = os.path.join(models_dir, "..", "train_data.csv")
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}")
        return

    df = pd.read_csv(data_path)

    le_train = LabelEncoder()
    df["Train_Name_Encoded"] = le_train.fit_transform(df["Train_Name"])

    le_station = LabelEncoder()
    df["Station_Encoded"] = le_station.fit_transform(df["Station"])

    for col, default in [("Scheduled_Hour", 0), ("Segment_Mins", 0.0), ("Prev_Delay_Mins", 0.0)]:
        if col not in df.columns:
            df[col] = default

    unique_dates = sorted(df["Date"].unique())
    split_pos = max(1, int(len(unique_dates) * 0.8))
    cutoff_date = unique_dates[min(split_pos, len(unique_dates) - 1)]
    print(
        f"Chronological validation split: train < {cutoff_date}, test >= {cutoff_date} "
        f"({len(unique_dates)} total dates)"
    )

    rf_arr_base, arr_base_metrics = _train_chronological(
        df, BASE_FEATURES, "Arrival_Delay_Mins", cutoff_date, "Context Arrival"
    )
    rf_dep_base, dep_base_metrics = _train_chronological(
        df, BASE_FEATURES, "Departure_Delay_Mins", cutoff_date, "Context Departure"
    )
    rf_arr_live, arr_live_metrics = _train_chronological(
        df, LIVE_FEATURES, "Arrival_Delay_Mins", cutoff_date, "Live Propagation Arrival"
    )
    rf_dep_live, dep_live_metrics = _train_chronological(
        df, LIVE_FEATURES, "Departure_Delay_Mins", cutoff_date, "Live Propagation Departure"
    )

    joblib.dump(rf_arr_base, os.path.join(models_dir, "rf_arrival_model.joblib"))
    joblib.dump(rf_dep_base, os.path.join(models_dir, "rf_departure_model.joblib"))
    joblib.dump(rf_arr_live, os.path.join(models_dir, "rf_arrival_live_model.joblib"))
    joblib.dump(rf_dep_live, os.path.join(models_dir, "rf_departure_live_model.joblib"))

    encoders = {
        "train": le_train,
        "station": le_station,
    }
    joblib.dump(encoders, os.path.join(models_dir, "encoders.joblib"))

    metrics_payload = {
        "validation_strategy": "chronological_date_split",
        "date_range": {"start": unique_dates[0], "end": unique_dates[-1], "cutoff": cutoff_date},
        "dataset": {
            "total_records": int(len(df)),
            "trains": int(df["Train_Name"].nunique()),
            "stations": int(df["Station"].nunique()),
        },
        "context_models": {
            "arrival": arr_base_metrics,
            "departure": dep_base_metrics,
        },
        "live_propagation_models": {
            "arrival": arr_live_metrics,
            "departure": dep_live_metrics,
        },
    }
    with open(os.path.join(models_dir, "model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("Models, encoders, and evaluation metrics saved successfully.")


if __name__ == "__main__":
    train_delay_model()
