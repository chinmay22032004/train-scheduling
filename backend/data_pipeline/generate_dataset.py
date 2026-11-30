import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import os

def generate_synthetic_data():
    stations = [
        "Mumbai Central", "Kalyan", "Igatpuri", "Nasik Road", "Manmad", 
        "Jalgaon", "Bhusaval", "Akola", "Badnera", "Wardha", "Nagpur", 
        "Gondia", "Durg", "Raipur", "Bilaspur", "Raigarh", "Jharsuguda", 
        "Rourkela", "Chakradharpur", "Tatanagar", "Kharagpur", "Howrah"
    ]
    
    trains = ["Azad Hind Express", "Gitanjali Express", "Howrah Mail", "Jnaneswari Express"]
    weathers = ["Clear", "Rain", "Fog"]
    
    start_date = datetime(2015, 1, 14)
    num_days = 30
    
    data = []
    
    for train in trains:
        for day in range(num_days):
            current_date = start_date + timedelta(days=day)
            day_of_week = current_date.weekday()
            is_holiday = 1 if current_date.day in [26] else 0 # Mock Republic Day holiday
            
            # Weather affects the whole journey to some extent
            daily_weather = random.choices(weathers, weights=[0.8, 0.1, 0.1])[0]
            
            # Initial scheduled time
            current_scheduled_time = datetime(current_date.year, current_date.month, current_date.day, 6, 0)
            
            # Accumulated delay to simulate propagation
            accumulated_delay = 0 
            
            for i, station in enumerate(stations):
                # Generate base delays using distributions observed in thesis
                # Arrival delay -> Weibull/Logistic-ish (Right skewed)
                arr_delay_base = np.random.weibull(1.5) * 10
                
                # Departure delay -> Lognormal-ish
                dep_delay_base = np.random.lognormal(mean=1.5, sigma=0.5)
                
                # Add context effects
                weather_penalty = 15 if daily_weather != "Clear" else 0
                holiday_penalty = 10 if is_holiday else 0
                
                # Arrival delay = accumulated delay from previous + new base + penalties
                if i == 0:
                    arr_delay = 0
                else:
                    arr_delay = max(0, int(accumulated_delay + arr_delay_base + weather_penalty + holiday_penalty + random.randint(-5, 5)))
                
                # Dwell time
                dwell = 5
                
                # Departure delay
                if i == len(stations) - 1:
                    dep_delay = 0 # No departure from destination
                else:
                    dep_delay = max(0, int(arr_delay + dep_delay_base))
                
                # Update accumulated delay for next station
                accumulated_delay = dep_delay
                
                # Calculate times
                sched_arr = current_scheduled_time
                sched_dep = sched_arr + timedelta(minutes=dwell)
                
                act_arr = sched_arr + timedelta(minutes=arr_delay)
                act_dep = sched_dep + timedelta(minutes=dep_delay)
                
                data.append({
                    "Train_Name": train,
                    "Date": current_date.strftime("%Y-%m-%d"),
                    "Day_of_Week": day_of_week,
                    "Is_Holiday": is_holiday,
                    "Weather": daily_weather,
                    "Station": station,
                    "Station_Index": i,
                    "Scheduled_Arrival": sched_arr.strftime("%H:%M"),
                    "Scheduled_Departure": sched_dep.strftime("%H:%M"),
                    "Actual_Arrival": act_arr.strftime("%H:%M"),
                    "Actual_Departure": act_dep.strftime("%H:%M"),
                    "Arrival_Delay_Mins": arr_delay,
                    "Departure_Delay_Mins": dep_delay
                })
                
                # Next station is ~2 hours away roughly
                current_scheduled_time = sched_dep + timedelta(minutes=120)

    df = pd.DataFrame(data)
    
    # Save in the backend folder
    output_path = os.path.join(os.path.dirname(__file__), "..", "train_data.csv")
    df.to_csv(output_path, index=False)
    print(f"Generated synthetic dataset with {len(df)} records at {output_path}")

if __name__ == "__main__":
    generate_synthetic_data()
