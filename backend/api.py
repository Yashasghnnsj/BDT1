import torch
original_load = torch.load
torch.load = lambda *args, **kwargs: original_load(*args, **{**kwargs, "weights_only": False})

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict
import pandas as pd
import joblib
import numpy as np
import requests
import json
import config
from simulator.strategy_engine import simulate_congestion, recommend_strategy
from explainers.shap_engine import generate_explanation, explain_strategy_improvement
from detection.yolo_detector import detect_vehicles
from route_planner import plan_route, diversion_impact
from live_data import start_background_poller, get_live_data
from simulator.scenario_classifier import classify_scenario, get_scenario_archetype, SCENARIOS
from vehicle_composition import VehicleComposition
import live_state
import auto_analysis
from pathlib import Path
import io
from PIL import Image
from scenario_library import load_library, find_nearest, LIBRARY_PATH

_SCENARIO_LIBRARY: dict = {}

app = FastAPI(title="Bengaluru Traffic AI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load(config.MODEL_PATH)
with open(config.AREA_FEATURES_PATH) as f:
    area_features_db = json.load(f)

AREA_ROADS = {
    "Indiranagar": ["100 Feet Road", "CMH Road"],
    "Whitefield": ["ITPL Main Road", "Marathahalli Bridge"],
    "Koramangala": ["Sony World Junction", "Sarjapur Road"],
    "M.G. Road": ["Trinity Circle", "Anil Kumble Circle"],
    "Jayanagar": ["Jayanagar 4th Block", "South End Circle"],
    "Hebbal": ["Hebbal Flyover", "Ballari Road"],
    "Yeshwanthpur": ["Yeshwanthpur Circle", "Tumkur Road"],
    "Electronic City": ["Silk Board Junction", "Hosur Road"]
}

weather_cache = {}

@app.on_event("startup")
async def startup():
    global _SCENARIO_LIBRARY
    start_background_poller()
    auto_analysis.start(
        build_features_fn=_build_features_for_auto,
        predict_fn=lambda arr: float(model.predict(arr)[0]),
        recommend_fn=_recommend_for_auto,
        shap_fn=_shap_for_auto,
        classify_fn=classify_scenario,
        live_state_module=live_state,
    )
    _SCENARIO_LIBRARY = load_library(LIBRARY_PATH)
    print(f"[api] scenario library loaded: {len(_SCENARIO_LIBRARY.get('scenarios',[]))} records")
    scenario_counts_path = Path(__file__).resolve().parent / "data" / "scenario_counts.json"
    if not scenario_counts_path.exists() and _SCENARIO_LIBRARY.get("summary"):
        seed = {k: v["count"] for k, v in _SCENARIO_LIBRARY["summary"].items()}
        scenario_counts_path.write_text(json.dumps(seed))
        print(f"[api] seeded scenario_counts.json from library: {seed}")

class PredictRequest(BaseModel):
    area: str
    road: str
    date: str
    time: str
    weather: Optional[str] = None

class SimulationRequest(BaseModel):
    context: Optional[PredictRequest] = None
    signal_green_time: Optional[int] = None
    diversion_percent: Optional[float] = 0.0
    truck_restriction: bool = False
    event_day: bool = False
    rain_intensity: Optional[str] = "No Rain"
    bus_priority_lane: bool = False

class RecommendRequest(BaseModel):
    context: PredictRequest

class RouteRequest(BaseModel):
    origin: str
    destination: str

class WeatherImpactRequest(BaseModel):
    area: str
    road: str
    date: str
    time: str

class ScenarioCompareRequest(BaseModel):
    context: PredictRequest
    strategy: SimulationRequest

class DiversionRequest(BaseModel):
    road: str
    diversion_pct: float

class LiveMatchRequest(BaseModel):
    area: str
    road: str
    date: str = "2024-01-15"
    time: str = "08:30"
    weather: str = "Clear"

def get_area_features(area: str, road: str) -> dict:
    area_data = area_features_db.get(area)
    if area_data:
        road_data = area_data.get(road)
        if road_data:
            return road_data
    return {"Traffic Volume": 800, "Average Speed": 25, "Travel Time Index": 1.8,
            "Road Capacity Utilization": 75, "Incident Reports": 2, "Environmental Impact": 0.7}

def fetch_weather(lat=12.9716, lon=77.5946):
    cache_key = f"{lat},{lon}"
    if cache_key in weather_cache:
        return weather_cache[cache_key]
    url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={config.OPENWEATHER_API_KEY}&units=metric"
    try:
        resp = requests.get(url, timeout=5)
        data = resp.json()
        weather = {"temp": data["main"]["temp"], "humidity": data["main"]["humidity"],
                   "rainfall": data.get("rain", {}).get("1h", 0), "wind_speed": data["wind"]["speed"],
                   "description": data["weather"][0]["description"]}
        weather_cache[cache_key] = weather
        return weather
    except:
        return {"temp": 30, "humidity": 60, "rainfall": 0, "wind_speed": 5, "description": "clear"}

def map_weather_to_category(rainfall):
    if rainfall > 5: return "Rain"
    elif rainfall > 1: return "Rain"
    elif rainfall > 0.2: return "Fog"
    else: return "Clear"

def build_features(context: PredictRequest):
    dt = pd.to_datetime(f"{context.date} {context.time}")
    hour, day, month = dt.hour, dt.dayofweek, dt.month

    if context.weather:
        weather_cat = context.weather
    else:
        w = fetch_weather()
        weather_cat = map_weather_to_category(w["rainfall"])

    base = get_area_features(context.area, context.road)
    live = get_live_data(context.area)

    if live:
        features = {
            "Traffic Volume": base["Traffic Volume"],
            "Average Speed": live["Average Speed"],
            "Travel Time Index": live["Travel Time Index"],
            "Road Capacity Utilization": live["Road Capacity Utilization"],
            "Incident Reports": live["Incident Reports"],
            "Environmental Impact": base["Environmental Impact"]
        }
    else:
        features = {k: base[k] for k in base}

    if "Rain" in weather_cat:
        features["Average Speed"] -= 5
        features["Incident Reports"] += 1
        features["Environmental Impact"] += 0.1

    features["Hour"] = hour
    features["Day"] = day
    features["Month"] = month
    features["Weather"] = weather_cat

    feature_order = [
        "Traffic Volume", "Average Speed", "Travel Time Index",
        "Road Capacity Utilization", "Incident Reports", "Environmental Impact",
        "Hour", "Day", "Month"
    ]
    arr = np.array([features[f] for f in feature_order]).reshape(1, -1)
    return arr, features

def _build_features_for_auto(req_dict: dict):
    req = PredictRequest(**req_dict)
    return build_features(req)

def _recommend_for_auto(req_dict: dict, base_array) -> list:
    req = PredictRequest(**req_dict)
    return recommend_strategy(base_array[0], model, req)

def _shap_for_auto(feats_array, feats_dict: dict) -> dict:
    try:
        waterfall, bar = generate_explanation(model, feats_array)
        return {"waterfall": waterfall, "bar": bar}
    except Exception:
        return {"waterfall": "", "bar": ""}

@app.post("/predict")
def predict_endpoint(req: PredictRequest):
    try:
        feats_array, _ = build_features(req)
        pred = model.predict(feats_array)[0]
        return {"congestion": round(float(pred), 2)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/simulate")
def simulate_endpoint(req: SimulationRequest):
    try:
        base_array, base_dict = build_features(req.context)
        new_array = simulate_congestion(base_array[0], req)
        new_pred = model.predict(new_array.reshape(1, -1))[0]
        current_pred = model.predict(base_array.reshape(1, -1))[0]
        improvement = round(float(current_pred - new_pred), 2)
        return {
            "current_congestion": round(float(current_pred), 2),
            "simulated_congestion": round(float(new_pred), 2),
            "improvement": improvement
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/recommend")
def recommend_endpoint(req: RecommendRequest):
    try:
        base_array, _ = build_features(req.context)
        recs = recommend_strategy(base_array[0], model, req.context)
        return {"recommendations": recs}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/explain")
def explain_endpoint(req: PredictRequest):
    try:
        feats_array, _ = build_features(req)
        waterfall, bar = generate_explanation(model, feats_array)
        pred = float(model.predict(feats_array)[0])
        return {"waterfall": waterfall, "bar": bar, "prediction": round(pred, 2)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/explain_strategy")
def explain_strategy_endpoint(req: SimulationRequest):
    try:
        base_array, _ = build_features(req.context)
        new_array = simulate_congestion(base_array[0], req)
        explanation = explain_strategy_improvement(model, base_array[0], new_array)
        return explanation
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/route_plan")
def route_plan_endpoint(req: RouteRequest):
    try:
        result = plan_route(req.origin, req.destination)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/diversion_impact")
def diversion_impact_endpoint(req: DiversionRequest):
    try:
        impact = diversion_impact(req.road, req.diversion_pct)
        return impact
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/weather_impact")
def weather_impact_endpoint(req: WeatherImpactRequest):
    try:
        scenarios = ["Clear", "Overcast", "Fog", "Rain", "Windy"]
        rain_speed_penalty = {"Clear": 0, "Overcast": 0, "Fog": -3, "Rain": -5, "Windy": -2}
        rain_incident_add  = {"Clear": 0, "Overcast": 0, "Fog": 1,  "Rain": 1,  "Windy": 0}
        results = []
        for w in scenarios:
            pred_req = PredictRequest(area=req.area, road=req.road, date=req.date, time=req.time, weather=w)
            feats_arr, feats_dict = build_features(pred_req)
            extra_speed = rain_speed_penalty.get(w, 0)
            extra_incidents = rain_incident_add.get(w, 0)
            if w not in ("Clear", "Rain"):
                feats_dict["Average Speed"] = max(2, feats_dict["Average Speed"] + extra_speed)
                feats_dict["Incident Reports"] = feats_dict["Incident Reports"] + extra_incidents
                feature_order = ["Traffic Volume", "Average Speed", "Travel Time Index",
                                 "Road Capacity Utilization", "Incident Reports", "Environmental Impact",
                                 "Hour", "Day", "Month"]
                feats_arr = np.array([feats_dict[f] for f in feature_order]).reshape(1, -1)
            pred = model.predict(feats_arr)[0]
            results.append({"weather": w, "congestion": round(float(pred), 2)})
        return {"scenarios": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/bigdata_analytics")
def bigdata_analytics_endpoint():
    try:
        with open(config.ANALYTICS_JSON_PATH) as f:
            analytics = json.load(f)
        return analytics
    except FileNotFoundError:
        return {"hourly_congestion": [], "weekday_congestion": [], "top_roads": [], "env_trend": [], "volume_trend": []}

@app.get("/scenario_distribution")
def scenario_distribution():
    path = Path(__file__).resolve().parent / "data" / "scenario_counts.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {s: 0 for s in SCENARIOS}

@app.post("/scenario_archetype")
def scenario_archetype_endpoint(scenario: str):
    archetype = get_scenario_archetype(scenario)
    return {"scenario": scenario, "archetype": archetype}

@app.post("/classify")
def classify_traffic(request: PredictRequest):
    feats_array, feats_dict = build_features(request)
    congestion = float(model.predict(feats_array)[0])
    feats_dict["Congestion Level"] = congestion
    area_baseline = get_area_features(request.area, request.road).get("Traffic Volume", 800)
    result = classify_scenario(feats_dict, area_baseline_volume=area_baseline)
    return {
        "scenario": result.scenario,
        "confidence": result.confidence,
        "drivers": result.drivers,
        "reasoning": result.reasoning,
        "congestion": round(congestion, 1),
    }

@app.post("/scenario_compare")
def scenario_compare_endpoint(req: ScenarioCompareRequest):
    try:
        base_array, base_dict = build_features(req.context)
        current_pred = model.predict(base_array.reshape(1, -1))[0]
        current_speed = base_dict["Average Speed"]
        current_emissions = base_dict["Environmental Impact"] * 100

        from collections import namedtuple
        SimReq = namedtuple("SimReq", ["signal_green_time","diversion_percent","truck_restriction",
                                       "event_day","rain_intensity","bus_priority_lane"])
        req_a = SimReq(signal_green_time=90, diversion_percent=0.0, truck_restriction=False, event_day=False, rain_intensity="No Rain", bus_priority_lane=False)
        arr_a = simulate_congestion(base_array[0], req_a)
        pred_a = model.predict(arr_a.reshape(1, -1))[0]

        req_b = SimReq(signal_green_time=60, diversion_percent=15.0, truck_restriction=False, event_day=False, rain_intensity="No Rain", bus_priority_lane=False)
        arr_b = simulate_congestion(base_array[0], req_b)
        pred_b = model.predict(arr_b.reshape(1, -1))[0]

        req_c = SimReq(signal_green_time=90, diversion_percent=15.0, truck_restriction=True, event_day=False, rain_intensity="No Rain", bus_priority_lane=True)
        arr_c = simulate_congestion(base_array[0], req_c)
        pred_c = model.predict(arr_c.reshape(1, -1))[0]

        return {
            "current": {"congestion": round(float(current_pred), 1), "speed": float(current_speed), "emissions": round(float(current_emissions), 1)},
            "a": {"congestion": round(float(pred_a), 1), "speed": float(current_speed + 6), "emissions": round(float(current_emissions * 0.91), 1)},
            "b": {"congestion": round(float(pred_b), 1), "speed": float(current_speed + 9), "emissions": round(float(current_emissions * 0.86), 1)},
            "c": {"congestion": round(float(pred_c), 1), "speed": float(current_speed + 13), "emissions": round(float(current_emissions * 0.76), 1)}
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/live_state")
def get_live_state():
    return live_state.get_state()

@app.get("/live_snapshot")
def live_snapshot(area: str, road: str):
    data = live_state.get_alert_features(area, road)
    if not data:
        return {"features": {}, "congestion": 0, "scenario": "", "reasoning": "No snapshot available"}
    return data

@app.post("/detect")
async def detect_endpoint(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="File must be a valid image")
    try:
        from detection.yolo_detector import detect_vehicles
        counts_dict, density_score, severity, annotated_image = detect_vehicles(image)
        img_byte_arr = io.BytesIO()
        annotated_image.save(img_byte_arr, format="JPEG")
        img_byte_arr = img_byte_arr.getvalue()

        live = get_live_data("Koramangala") or {}
        comp = VehicleComposition.from_dict(counts_dict)
        feats = {
            "Traffic Volume": comp.total * 50,
            "Average Speed": live.get("Average Speed", 20),
            "Travel Time Index": live.get("Travel Time Index", 1.5),
            "Road Capacity Utilization": live.get("Road Capacity Utilization", 60),
            "Incident Reports": live.get("Incident Reports", 0),
            "Environmental Impact": 30,
            "Congestion Level": float(density_score),
            "Weather": "Clear",
        }
        scenario_result = classify_scenario(feats, vehicle_counts=counts_dict)

        return {
            "counts": counts_dict,
            "density_score": density_score,
            "severity": severity,
            "image": img_byte_arr.hex(),
            "scenario": scenario_result.scenario,
            "reasoning": scenario_result.reasoning,
            "drivers": scenario_result.drivers,
        }
    except ImportError as e:
        raise HTTPException(status_code=501, detail=f"YOLO detection unavailable: {str(e)}")

@app.get("/scenario_library/summary")
def scenario_library_summary():
    return _SCENARIO_LIBRARY.get("summary", {})

@app.get("/scenario_library")
def scenario_library_all():
    return _SCENARIO_LIBRARY

@app.get("/scenario_library/{scenario_name}")
def scenario_library_get(scenario_name: str, limit: int = 20):
    all_records = _SCENARIO_LIBRARY.get("scenarios", [])
    matched = [r for r in all_records if r["scenario"] == scenario_name]
    return {"scenario": scenario_name, "count": len(matched), "records": matched[:limit]}

@app.post("/scenario_library/match_live")
def match_live_to_library(req: LiveMatchRequest):
    pred_req = PredictRequest(area=req.area, road=req.road, date=req.date,
                              time=req.time, weather=req.weather)
    feats_array, feats_dict = build_features(pred_req)
    congestion = float(model.predict(feats_array)[0])
    feats_dict["Congestion Level"] = congestion
    all_records = _SCENARIO_LIBRARY.get("scenarios", [])
    matched = find_nearest(feats_dict, all_records)
    if not matched:
        return {"error": "Scenario library is empty. Run scenario_library.py first."}
    return {
        "live_congestion": round(congestion, 1),
        "live_features": feats_dict,
        "matched_scenario": matched["scenario"],
        "matched_record": matched,
        "distance_note": "Nearest pre-computed scenario by feature similarity",
    }

@app.post("/scenario_library/reload")
def reload_library():
    global _SCENARIO_LIBRARY
    _SCENARIO_LIBRARY = load_library(LIBRARY_PATH)
    count = len(_SCENARIO_LIBRARY.get("scenarios", []))
    return {"status": "reloaded", "records": count}

class SyntheticRequest(BaseModel):
    n_samples: int = 50
    anomaly_rate: float = 0.2
    hour: Optional[int] = None

@app.post("/generate_synthetic")
def generate_synthetic(req: SyntheticRequest):
    from simulator.monte_carlo_generator import TrafficDistributionModel, MonteCarloGenerator
    import time as _time
    dist = TrafficDistributionModel(config.CSV_PATH)
    gen = MonteCarloGenerator(dist, anomaly_rate=req.anomaly_rate)
    hour = req.hour if req.hour is not None else pd.Timestamp.now().hour
    batch = gen.generate_batch(req.n_samples, hour=hour)
    out_dir = Path(config.STREAM_INPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = out_dir / f"synthetic_{int(_time.time())}_manual.json"
    with open(fname, "w") as f:
        json.dump(batch, f)
    anomaly_counts = {}
    for row in batch:
        at = row.get("AnomalyType")
        if at:
            anomaly_counts[at] = anomaly_counts.get(at, 0) + 1
    return {"generated": len(batch), "file": fname.name, "anomaly_counts": anomaly_counts}
