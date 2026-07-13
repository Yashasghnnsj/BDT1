"""
scenario_classifier.py
Classifies a traffic feature snapshot into an actionable scenario category.
Rule-based (interpretable by design - feeds Explainable AI layer) with
thresholds derived from the historical dataset's distribution.
Used by: streaming aggregator (live tagging), simulator (scenario dropdown).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dataclasses import dataclass, asdict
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

# Thresholds (tune against your CSV's actual percentiles if needed)
THRESH = {
    "congestion_moderate": 40,
    "congestion_severe": 70,
    "high_volume": 1000,          # vehicles
    "low_speed_weather": 15,      # km/h under rain
    "incident_severe_count": 2,
    "event_volume_spike_ratio": 1.5,  # vs area baseline
}


@dataclass
class ScenarioResult:
    scenario: str
    confidence: float
    drivers: List[str]          # human-readable contributing factors
    reasoning: str               # templated one-line explanation


def classify_scenario(
    features: Dict,
    area_baseline_volume: Optional[float] = None,
    vehicle_counts: Optional[Dict[str, int]] = None,
) -> ScenarioResult:
    """
    features expected keys (matches existing build_features() schema):
        Traffic Volume, Average Speed, Travel Time Index,
        Road Capacity Utilization, Incident Reports, Environmental Impact,
        Congestion Level (predicted, if available), Weather (raw label optional)
    """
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
        # Severe band - determine dominant driver
        scores = {}
        if incidents >= THRESH["incident_severe_count"]:
            scores["Severe Congestion - Incident Driven"] = incidents
        if is_rain and speed <= THRESH["low_speed_weather"]:
            scores["Severe Congestion - Weather Driven"] = THRESH["low_speed_weather"] - speed + 1
        if volume >= THRESH["high_volume"]:
            scores["Severe Congestion - Volume Driven"] = volume / THRESH["high_volume"]
        if area_baseline_volume and volume >= area_baseline_volume * THRESH["event_volume_spike_ratio"]:
            scores["Event / Anomaly Spike"] = volume / area_baseline_volume

        if scores:
            scenario = max(scores, key=scores.get)
            top_score = scores[scenario]
            confidence = min(0.95, 0.6 + 0.1 * top_score)
        else:
            scenario = "Severe Congestion - Volume Driven"  # fallback
            confidence = 0.55

        drivers.append(f"congestion {congestion:.0f}% (severe)")
        if incidents:
            drivers.append(f"{incidents} active incident(s)")
        if is_rain:
            drivers.append(f"rain, avg speed {speed:.0f} km/h")
        if volume:
            drivers.append(f"volume {volume:.0f} vehicles")

    # Vehicle composition overrides — applied after base classification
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

    return ScenarioResult(
        scenario=scenario,
        confidence=round(confidence, 2),
        drivers=drivers,
        reasoning=reasoning,
    )


def _build_reasoning(scenario: str, drivers: List[str], congestion: float) -> str:
    driver_text = "; ".join(drivers) if drivers else "no dominant factor identified"
    return f"Classified as '{scenario}' (congestion {congestion:.0f}%) based on: {driver_text}."


def get_scenario_archetype(scenario: str, historical_df=None) -> Dict:
    """
    Returns a representative feature vector for a given scenario - used by the
    simulator to seed sliders when a planner picks a scenario type without a
    live snapshot. Falls back to hand-tuned defaults if no historical_df given.
    """
    defaults = {
        "Free Flow": {
            "Traffic Volume": 400, "Average Speed": 35, "Travel Time Index": 1.1,
            "Road Capacity Utilization": 35, "Incident Reports": 0,
            "Environmental Impact": 20, "Congestion Level": 20,
        },
        "Moderate Congestion": {
            "Traffic Volume": 750, "Average Speed": 25, "Travel Time Index": 1.4,
            "Road Capacity Utilization": 55, "Incident Reports": 0,
            "Environmental Impact": 40, "Congestion Level": 50,
        },
        "Severe Congestion - Volume Driven": {
            "Traffic Volume": 1300, "Average Speed": 14, "Travel Time Index": 2.2,
            "Road Capacity Utilization": 90, "Incident Reports": 0,
            "Environmental Impact": 65, "Congestion Level": 82,
        },
        "Severe Congestion - Weather Driven": {
            "Traffic Volume": 900, "Average Speed": 10, "Travel Time Index": 2.5,
            "Road Capacity Utilization": 80, "Incident Reports": 1,
            "Environmental Impact": 75, "Congestion Level": 78,
            "Weather": "Heavy Rain",
        },
        "Severe Congestion - Incident Driven": {
            "Traffic Volume": 850, "Average Speed": 9, "Travel Time Index": 2.8,
            "Road Capacity Utilization": 85, "Incident Reports": 3,
            "Environmental Impact": 60, "Congestion Level": 85,
        },
        "Event / Anomaly Spike": {
            "Traffic Volume": 1600, "Average Speed": 8, "Travel Time Index": 3.0,
            "Road Capacity Utilization": 95, "Incident Reports": 1,
            "Environmental Impact": 70, "Congestion Level": 90,
        },
    }

    if historical_df is not None and "Scenario" in getattr(historical_df, "columns", []):
        subset = historical_df[historical_df["Scenario"] == scenario]
        if len(subset) > 0:
            return subset.mean(numeric_only=True).to_dict()

    return defaults.get(scenario, defaults["Moderate Congestion"])


if __name__ == "__main__":
    # quick smoke test
    sample = {
        "Traffic Volume": 1250, "Average Speed": 11, "Travel Time Index": 2.6,
        "Road Capacity Utilization": 88, "Incident Reports": 1,
        "Environmental Impact": 70, "Congestion Level": 86, "Weather": "Heavy Rain",
    }
    result = classify_scenario(sample, area_baseline_volume=900)
    print(asdict(result))
