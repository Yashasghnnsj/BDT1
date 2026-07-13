from dataclasses import dataclass
from typing import Dict, List, Optional
from vehicle_composition import VehicleComposition

SCENARIOS = [
    "Free Flow",
    "Moderate Congestion",
    "Severe Congestion - Volume Driven",
    "Severe Congestion - Weather Driven",
    "Severe Congestion - Incident Driven",
    "Event / Anomaly Spike",
]

THRESH = {
    "congestion_moderate": 40,
    "congestion_severe": 70,
    "high_volume": 1000,
    "low_speed_weather": 15,
    "incident_severe_count": 2,
    "event_volume_spike_ratio": 1.5,
}

@dataclass
class ScenarioResult:
    scenario: str
    confidence: float
    drivers: List[str]
    reasoning: str

def classify_scenario(
    features: Dict,
    area_baseline_volume: Optional[float] = None,
    vehicle_counts: Optional[Dict[str, int]] = None,
) -> ScenarioResult:
    congestion = features.get("Congestion Level", 0)
    volume = features.get("Traffic Volume", 0)
    speed = features.get("Average Speed", 999)
    incidents = features.get("Incident Reports", 0)
    weather = (features.get("Weather") or "Clear").lower()
    is_rain = "rain" in weather

    drivers = []
    scenario = "Free Flow"
    confidence = 0.6

    if congestion < THRESH["congestion_moderate"]:
        scenario = "Free Flow"
        drivers.append(f"congestion {congestion:.0f}% below moderate threshold")
        confidence = 0.85
    elif congestion < THRESH["congestion_severe"]:
        scenario = "Moderate Congestion"
        drivers.append(f"congestion {congestion:.0f}% in moderate band")
        confidence = 0.75
    else:
        scores = {}
        if incidents >= THRESH["incident_severe_count"]:
            scores["Severe Congestion - Incident Driven"] = float(incidents)
        if is_rain and speed <= THRESH["low_speed_weather"]:
            scores["Severe Congestion - Weather Driven"] = float(THRESH["low_speed_weather"] - speed + 1)
        if volume >= THRESH["high_volume"]:
            scores["Severe Congestion - Volume Driven"] = float(volume / THRESH["high_volume"])
        if area_baseline_volume and volume >= area_baseline_volume * THRESH["event_volume_spike_ratio"]:
            scores["Event / Anomaly Spike"] = float(volume / area_baseline_volume)

        if scores:
            scenario = max(scores, key=scores.get)
            top_score = scores[scenario]
            confidence = min(0.95, 0.6 + 0.1 * top_score)
        else:
            scenario = "Severe Congestion - Volume Driven"
            confidence = 0.55

        drivers.append(f"congestion {congestion:.0f}% (severe)")
        if incidents:
            drivers.append(f"{incidents} active incident(s)")
        if is_rain:
            drivers.append(f"rain, avg speed {speed:.0f} km/h")
        if volume:
            drivers.append(f"volume {volume:.0f} vehicles")

    if vehicle_counts:
        comp = VehicleComposition.from_dict(vehicle_counts)
        tag = comp.composition_tag()
        if comp.truck_ratio > 0.15 and congestion >= THRESH["congestion_moderate"]:
            scenario = "Severe Congestion - Volume Driven"
            confidence = min(0.95, confidence + 0.10)
            drivers.append(tag)
        elif comp.heavy_ratio > 0.25 and congestion >= THRESH["congestion_moderate"]:
            scenario = "Severe Congestion - Volume Driven"
            drivers.append(tag)
        elif comp.bike_ratio > 0.60 and congestion < THRESH["congestion_severe"]:
            scenario = "Moderate Congestion"
            drivers.append(tag)
        else:
            drivers.append(tag)

    reasoning = _build_reasoning(scenario, drivers, congestion)
    return ScenarioResult(scenario=scenario, confidence=round(confidence, 2), drivers=drivers, reasoning=reasoning)

def _build_reasoning(scenario, drivers, congestion):
    driver_text = "; ".join(drivers) if drivers else "no dominant factor identified"
    return f"Classified as '{scenario}' (congestion {congestion:.0f}%) based on: {driver_text}."

def get_scenario_archetype(scenario: str, historical_df=None) -> Dict:
    defaults = {
        "Free Flow": {
            "Traffic Volume": 400, "Average Speed": 35, "Travel Time Index": 1.1,
            "Road Capacity Utilization": 35, "Incident Reports": 0,
            "Environmental Impact": 20, "Congestion Level": 20, "Weather": "Clear",
        },
        "Moderate Congestion": {
            "Traffic Volume": 750, "Average Speed": 25, "Travel Time Index": 1.4,
            "Road Capacity Utilization": 55, "Incident Reports": 0,
            "Environmental Impact": 40, "Congestion Level": 50, "Weather": "Clear",
        },
        "Severe Congestion - Volume Driven": {
            "Traffic Volume": 1300, "Average Speed": 14, "Travel Time Index": 2.2,
            "Road Capacity Utilization": 90, "Incident Reports": 0,
            "Environmental Impact": 65, "Congestion Level": 82, "Weather": "Clear",
        },
        "Severe Congestion - Weather Driven": {
            "Traffic Volume": 900, "Average Speed": 10, "Travel Time Index": 2.5,
            "Road Capacity Utilization": 80, "Incident Reports": 1,
            "Environmental Impact": 75, "Congestion Level": 78, "Weather": "Heavy Rain",
        },
        "Severe Congestion - Incident Driven": {
            "Traffic Volume": 850, "Average Speed": 9, "Travel Time Index": 2.8,
            "Road Capacity Utilization": 85, "Incident Reports": 3,
            "Environmental Impact": 60, "Congestion Level": 85, "Weather": "Clear",
        },
        "Event / Anomaly Spike": {
            "Traffic Volume": 1600, "Average Speed": 8, "Travel Time Index": 3.0,
            "Road Capacity Utilization": 95, "Incident Reports": 1,
            "Environmental Impact": 70, "Congestion Level": 90, "Weather": "Clear",
        },
    }
    if historical_df is not None and hasattr(historical_df, "columns") and "Scenario" in historical_df.columns:
        subset = historical_df[historical_df["Scenario"] == scenario]
        if len(subset) > 0:
            return subset.mean(numeric_only=True).to_dict()
    return defaults.get(scenario, defaults["Moderate Congestion"])
