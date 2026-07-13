import numpy as np
from typing import Dict, List
from collections import namedtuple
import json
import config

with open(config.AREA_FEATURES_PATH) as f:
    area_db = json.load(f)

def get_area_features(area, road):
    return area_db.get(area, {}).get(road, None)

def simulate_congestion(base_features: np.ndarray, sim_request) -> np.ndarray:
    f = base_features.copy()

    if sim_request.signal_green_time is not None:
        reduction = max(0, min(20, (sim_request.signal_green_time - 60) * 0.5))
        f[3] = max(0, f[3] - reduction)

    if sim_request.diversion_percent > 0:
        f[0] *= (1 - sim_request.diversion_percent / 100)

    if sim_request.truck_restriction:
        f[0] *= 0.9
        f[4] = max(0, f[4] - 1)

    if sim_request.event_day:
        f[0] *= 1.3
        f[4] += 2

    rain_mod = {"No Rain": 0, "Light Rain": 1, "Moderate Rain": 2, "Heavy Rain": 3}
    intensity = rain_mod.get(sim_request.rain_intensity, 0)
    f[1] -= intensity * 4
    f[4] += intensity * 1.5
    f[5] += intensity * 0.2

    if sim_request.bus_priority_lane:
        f[0] *= 0.95
        f[1] += 3

    f[0] = max(100, f[0])
    f[1] = max(5, f[1])
    f[3] = max(10, min(100, f[3]))
    f[4] = max(0, f[4])
    f[5] = max(0, f[5])

    return f

def recommend_strategy(base_features: np.ndarray, model, context=None) -> List[Dict]:
    strategies = [
        {"name": "Signal Optimization", "signal_green_time": 90, "diversion_percent": 0,
         "truck_restriction": False, "event_day": False, "rain_intensity": "No Rain", "bus_priority_lane": False},
        {"name": "Diversion 15%", "signal_green_time": 60, "diversion_percent": 15,
         "truck_restriction": False, "event_day": False, "rain_intensity": "No Rain", "bus_priority_lane": False},
        {"name": "Truck Restriction", "signal_green_time": 60, "diversion_percent": 0,
         "truck_restriction": True, "event_day": False, "rain_intensity": "No Rain", "bus_priority_lane": False},
        {"name": "Bus Priority Lane", "signal_green_time": 60, "diversion_percent": 0,
         "truck_restriction": False, "event_day": False, "rain_intensity": "No Rain", "bus_priority_lane": True},
        {"name": "Combined (Signal + Diversion)", "signal_green_time": 90, "diversion_percent": 15,
         "truck_restriction": True, "event_day": False, "rain_intensity": "No Rain", "bus_priority_lane": True},
    ]
    SimReq = namedtuple("SimReq", ["signal_green_time","diversion_percent","truck_restriction",
                                   "event_day","rain_intensity","bus_priority_lane"])
    current_congestion = model.predict(base_features.reshape(1, -1))[0]
    results = []
    for strat in strategies:
        req = SimReq(**{k: v for k, v in strat.items() if k != "name"})
        mod_feats = simulate_congestion(base_features, req)
        new_congestion = model.predict(mod_feats.reshape(1, -1))[0]
        improvement = round(float(current_congestion - new_congestion), 2)
        results.append({
            "strategy": strat["name"],
            "congestion": round(float(new_congestion), 2),
            "improvement": improvement
        })
    results.sort(key=lambda x: x["improvement"], reverse=True)
    return results[:3]
