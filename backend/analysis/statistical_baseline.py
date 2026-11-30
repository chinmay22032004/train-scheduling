import json
import os
import warnings

import numpy as np
import pandas as pd
import scipy.stats as stats

warnings.filterwarnings('ignore')


def _fit_distribution(values: np.ndarray, dist_name: str, dist_obj):
    if len(values) < 5 or np.sum(values > 0) == 0:
        return {"distribution": dist_name, "error": "Not enough data"}

    positive_vals = np.clip(values, a_min=0.5, a_max=None)
    try:
        shape, _loc, scale = dist_obj.fit(positive_vals, floc=0)
        return {
            "distribution": dist_name,
            "shape": round(float(shape), 4),
            "scale": round(float(scale), 4),
        }
    except Exception:
        return {"distribution": dist_name, "error": "Fit failed"}


def _summary_stats(values: np.ndarray) -> dict:
    if len(values) == 0:
        return {"mean": 0.0, "p50": 0.0, "p85": 0.0, "p90": 0.0}
    return {
        "mean": round(float(np.mean(values)), 2),
        "p50": round(float(np.percentile(values, 50)), 2),
        "p85": round(float(np.percentile(values, 85)), 2),
        "p90": round(float(np.percentile(values, 90)), 2),
    }


def _mode_str(series: pd.Series) -> str:
    cleaned = series.dropna().astype(str)
    cleaned = cleaned[cleaned != ""]
    if cleaned.empty:
        return ""
    mode_vals = cleaned.mode()
    return str(mode_vals.iloc[0]) if not mode_vals.empty else str(cleaned.iloc[0])


def analyze_delays():
    base_dir = os.path.dirname(__file__)
    data_path = os.path.join(base_dir, "..", "train_data.csv")
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}")
        return

    df = pd.read_csv(data_path)
    trains = sorted(df["Train_Name"].unique())
    results = {}

    for train in trains:
        results[train] = {}
        train_df = df[df["Train_Name"] == train]

        # Order stations by route sequence
        station_order = (
            train_df.groupby("Station")["Station_Index"]
            .median()
            .sort_values()
            .index.tolist()
        )

        for station in station_order:
            station_df = train_df[train_df["Station"] == station]

            arr_delays = station_df["Arrival_Delay_Mins"].dropna().values.astype(float)
            dep_delays = station_df["Departure_Delay_Mins"].dropna().values.astype(float)

            arr_fit = _fit_distribution(arr_delays, "Weibull", stats.weibull_min)
            dep_fit = _fit_distribution(dep_delays, "Lognormal", stats.lognorm)

            arr_stats = _summary_stats(arr_delays)
            dep_stats = _summary_stats(dep_delays)

            is_origin = bool(
                len(arr_delays) == 0
                or ("Is_Origin" in station_df.columns and station_df["Is_Origin"].mean() >= 0.5)
            )
            is_terminus = bool(
                len(dep_delays) == 0
                or ("Is_Terminus" in station_df.columns and station_df["Is_Terminus"].mean() >= 0.5)
            )

            # Recommended schedule slack to absorb typical tail (P85 - P50) delay growth
            recommended_buffer = 0.0 if is_origin else round(max(0.0, arr_stats["p85"] - arr_stats["p50"]), 1)

            station_name = (
                _mode_str(station_df["Station_Full_Name"])
                if "Station_Full_Name" in station_df.columns
                else station
            ) or station

            results[train][station] = {
                "station_name": station_name,
                "station_index": int(station_df["Station_Index"].median()),
                "scheduled_hour": int(station_df["Scheduled_Hour"].median())
                if "Scheduled_Hour" in station_df.columns
                else 0,
                "segment_mins": round(float(station_df["Segment_Mins"].median()), 1)
                if "Segment_Mins" in station_df.columns
                else 0.0,
                "scheduled_arrival": _mode_str(station_df["Scheduled_Arrival"])
                if "Scheduled_Arrival" in station_df.columns
                else "",
                "scheduled_departure": _mode_str(station_df["Scheduled_Departure"])
                if "Scheduled_Departure" in station_df.columns
                else "",
                "is_origin": is_origin,
                "is_terminus": is_terminus,
                "sample_count": int(len(station_df)),
                "arr_sample_count": int(len(arr_delays)),
                "dep_sample_count": int(len(dep_delays)),
                "arrival_fit": arr_fit,
                "departure_fit": dep_fit,
                "mean_arr_delay": arr_stats["mean"],
                "p50_arr_delay": arr_stats["p50"],
                "p85_arr_delay": arr_stats["p85"],
                "p90_arr_delay": arr_stats["p90"],
                "mean_dep_delay": dep_stats["mean"],
                "p50_dep_delay": dep_stats["p50"],
                "p85_dep_delay": dep_stats["p85"],
                "p90_dep_delay": dep_stats["p90"],
                "recommended_buffer_mins": recommended_buffer,
            }

    output_path = os.path.join(base_dir, "..", "stats_baseline.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Statistical baseline calculated for {len(results)} trains and saved to {output_path}")


if __name__ == "__main__":
    analyze_delays()
