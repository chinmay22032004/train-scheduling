import glob
import json
import os
import pandas as pd

# Gazetted Indian national/public holidays falling in Oct 2026
INDIAN_HOLIDAYS_OCT_2026 = {
    "2026-10-02",  # Gandhi Jayanti
    "2026-10-20",  # Dussehra (Vijayadashami)
}

# Flagship Mumbai/Pune - Howrah corridor trains from the original prototype
CORRIDOR_TRAINS = [
    "12129", "12130",  # Azad Hind Express
    "12859", "12860",  # Gitanjali Express
    "12809", "12810",  # Howrah Mail
    "12101", "12102",  # Jnaneswari Express
]


def load_station_lookup(raw_dir: str) -> dict:
    stations_path = os.path.join(raw_dir, "stations.json")
    lookup = {}
    if not os.path.exists(stations_path):
        return lookup

    with open(stations_path, "r", encoding="utf-8") as f:
        geo = json.load(f)

    for feat in geo.get("features", []):
        props = feat.get("properties") or {}
        code = props.get("code")
        if not code:
            continue
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates") or [None, None]
        lookup[code] = {
            "name": props.get("name") or code,
            "zone": props.get("zone") or "",
            "state": props.get("state") or "",
            "lon": coords[0] if len(coords) > 0 else None,
            "lat": coords[1] if len(coords) > 1 else None,
        }
    return lookup


def prepare_real_dataset(max_trains: int = 50):
    base_dir = os.path.dirname(__file__)
    raw_dir = os.path.join(base_dir, "raw")
    parquet_files = sorted(glob.glob(os.path.join(raw_dir, "*.parquet")))

    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {raw_dir}")

    station_lookup = load_station_lookup(raw_dir)
    print(f"Loaded metadata for {len(station_lookup):,} stations.")
    print(f"Loading {len(parquet_files)} Parquet files from {raw_dir}...")
    df = pd.concat([pd.read_parquet(f) for f in parquet_files], ignore_index=True)
    print(f"Raw records loaded: {len(df):,}")

    # Keep completed and partially completed runs that have actual timing records
    df = df[df["status"].isin(["completed", "partially_cancelled"])].copy()
    df = df[df["arrival_delay_min"].notna() | df["departure_delay_min"].notna()].copy()

    # Select flagship corridor trains plus busiest Express/Superfast/Rajdhani/Vande Bharat trains
    major_cats = ["SUF", "MEX", "RAJ", "SHT", "VNDB"]
    major_df = df[df["category"].isin(major_cats)]
    top_trains = (
        major_df.groupby("train_number")["start_date"]
        .nunique()
        .sort_values(ascending=False)
        .head(max_trains)
        .index.tolist()
    )

    selected_trains = []
    for tn in CORRIDOR_TRAINS + top_trains:
        if tn not in selected_trains and tn in df["train_number"].values:
            selected_trains.append(tn)
        if len(selected_trains) >= max_trains:
            break

    sub = df[df["train_number"].isin(selected_trains)].copy()

    # Canonical train label with train_number to distinguish Up/Down directions
    canonical_names = (
        sub.groupby("train_number")["train_name"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
        .to_dict()
    )
    sub["Train_Name"] = sub["train_number"].map(lambda tn: f"{tn} - {canonical_names[tn]}")

    start_dt = pd.to_datetime(sub["start_date"])
    sub["Date"] = start_dt.dt.strftime("%Y-%m-%d")
    sub["Day_of_Week"] = start_dt.dt.weekday
    sub["Is_Holiday"] = sub["Date"].isin(INDIAN_HOLIDAYS_OCT_2026).astype(int)
    sub["Station_Index"] = sub["seq"].astype(int) - 1

    # Sort each journey chronologically along its route to compute propagation features
    sub = sub.sort_values(["train_number", "Date", "Station_Index"]).reset_index(drop=True)

    run_keys = ["train_number", "Date"]
    prev_dep = sub.groupby(run_keys)["departure_delay_min"].shift(1)
    prev_arr = sub.groupby(run_keys)["arrival_delay_min"].shift(1)
    sub["Prev_Delay_Mins"] = prev_dep.fillna(prev_arr).fillna(0.0)

    # Scheduled travel minutes from previous stop's departure to this stop's arrival
    prev_sched_dep = sub.groupby(run_keys)["scheduled_departure"].shift(1)
    seg_mins = (sub["scheduled_arrival"] - prev_sched_dep).dt.total_seconds() / 60.0
    sub["Segment_Mins"] = seg_mins.clip(lower=0.0).fillna(0.0)

    # Origin / terminus flags based on scheduled_arrival / scheduled_departure availability
    sub["Is_Origin"] = sub["scheduled_arrival"].isna().astype(int)
    sub["Is_Terminus"] = sub["scheduled_departure"].isna().astype(int)

    # Scheduled hour feature (fallback to departure at origin)
    sched_ref = sub["scheduled_arrival"].fillna(sub["scheduled_departure"])
    sub["Scheduled_Hour"] = sched_ref.dt.hour.fillna(0).astype(int)

    def fmt_time(series):
        return series.dt.strftime("%H:%M").fillna("")

    sub["Station_Full_Name"] = sub["station_code"].map(
        lambda c: station_lookup.get(c, {}).get("name", c)
    )

    out = pd.DataFrame({
        "Train_Number": sub["train_number"],
        "Train_Name": sub["Train_Name"],
        "Category": sub["category"],
        "Date": sub["Date"],
        "Day_of_Week": sub["Day_of_Week"],
        "Is_Holiday": sub["Is_Holiday"],
        "Station": sub["station_code"],
        "Station_Full_Name": sub["Station_Full_Name"],
        "Station_Index": sub["Station_Index"],
        "Is_Origin": sub["Is_Origin"],
        "Is_Terminus": sub["Is_Terminus"],
        "Scheduled_Hour": sub["Scheduled_Hour"],
        "Segment_Mins": sub["Segment_Mins"].round(1),
        "Prev_Delay_Mins": sub["Prev_Delay_Mins"],
        "Scheduled_Arrival": fmt_time(sub["scheduled_arrival"]),
        "Scheduled_Departure": fmt_time(sub["scheduled_departure"]),
        "Actual_Arrival": fmt_time(sub["actual_arrival"]),
        "Actual_Departure": fmt_time(sub["actual_departure"]),
        "Arrival_Delay_Mins": sub["arrival_delay_min"],
        "Departure_Delay_Mins": sub["departure_delay_min"],
    })

    output_path = os.path.join(base_dir, "..", "train_data.csv")
    out.to_csv(output_path, index=False)

    # Save compact station metadata subset for used stations
    used_codes = sorted(out["Station"].unique())
    used_meta = {
        code: station_lookup.get(code, {"name": code, "zone": "", "state": "", "lat": None, "lon": None})
        for code in used_codes
    }
    meta_path = os.path.join(base_dir, "..", "station_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(used_meta, f, indent=2)

    print(
        f"Saved {len(out):,} real historical records across {out['Train_Name'].nunique()} trains "
        f"and {out['Station'].nunique()} stations to {os.path.abspath(output_path)}"
    )


if __name__ == "__main__":
    prepare_real_dataset()
