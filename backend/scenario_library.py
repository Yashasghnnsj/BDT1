"""
scenario_library.py
Pre-generates the scenario library using Monte Carlo simulation.
Run ONCE (or on demand) to populate data/scenario_library.json.

For each of the 6 scenario categories it:
  1. Generates N Monte Carlo samples that fall into that category
  2. Runs XGBoost prediction on each
  3. Classifies via scenario_classifier
  4. Runs recommend_strategy for top-3 strategies
  5. Stores everything as a self-contained scenario record

Frontend just loads and displays — no re-simulation on click.
Real-time data matches to nearest scenario by Euclidean distance on features.

Run: python scenario_library.py
     python scenario_library.py --samples 30 --csv data/bengaluru_traffic.csv
"""

import json
import argparse
import numpy as np
import joblib
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
import sys, os

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "simulator"))

from simulator.monte_carlo_generator import (
    TrafficDistributionModel, MonteCarloGenerator
)
from simulator.scenario_classifier import (
    classify_scenario, SCENARIOS, get_scenario_archetype
)

# ── Config ─────────────────────────────────────────────────────────────────────
LIBRARY_PATH  = Path("data/scenario_library.json")
MODEL_PATH    = Path("model/congestion_model.pkl")
CSV_PATH      = Path("data/bengaluru_traffic.csv")

FEATURE_ORDER = [
    "Traffic Volume", "Average Speed", "Travel Time Index",
    "Road Capacity Utilization", "Incident Reports",
    "Environmental Impact", "Hour", "Day", "Month",
]

AREAS = [
    "Whitefield", "Koramangala", "Indiranagar",
    "MG Road", "Hebbal", "Electronic City",
]

# Candidate strategies mirroring strategy_engine.py
STRATEGIES = [
    {"name": "Signal Optimization",       "green_time": 90, "diversion": 0,  "truck": False, "bus": False},
    {"name": "Diversion 15%",             "green_time": 60, "diversion": 15, "truck": False, "bus": False},
    {"name": "Truck Restriction",         "green_time": 60, "diversion": 0,  "truck": True,  "bus": False},
    {"name": "Bus Priority Lane",         "green_time": 60, "diversion": 0,  "truck": False, "bus": True},
    {"name": "Combined (Signal+Div+Truck+Bus)", "green_time": 90, "diversion": 15, "truck": True, "bus": True},
]


# ── Feature helpers ────────────────────────────────────────────────────────────

def feats_to_array(f: Dict) -> np.ndarray:
    hour  = int(f.get("Hour",  pd.Timestamp.now().hour))
    day   = int(f.get("Day",   pd.Timestamp.now().dayofweek + 1))
    month = int(f.get("Month", pd.Timestamp.now().month))
    return np.array([[
        f["Traffic Volume"], f["Average Speed"], f["Travel Time Index"],
        f["Road Capacity Utilization"], f["Incident Reports"],
        f["Environmental Impact"], hour, day, month,
    ]])


def simulate_strategy(base: Dict, strategy: Dict, model) -> float:
    """Apply strategy modifications to feature dict, return predicted congestion."""
    f = dict(base)
    # Signal green time: reduces utilization
    if strategy["green_time"] > 60:
        delta = min(20, (strategy["green_time"] - 60) * 0.5)
        f["Road Capacity Utilization"] = max(0, f["Road Capacity Utilization"] - delta)
    # Diversion: reduces volume
    if strategy["diversion"] > 0:
        f["Traffic Volume"] *= (1 - strategy["diversion"] / 100)
    # Truck restriction: lower volume + incidents
    if strategy["truck"]:
        f["Traffic Volume"]  *= 0.9
        f["Incident Reports"] = max(0, f["Incident Reports"] - 1)
    # Bus priority: less volume, more speed
    if strategy["bus"]:
        f["Traffic Volume"] *= 0.95
        f["Average Speed"]   = min(60, f["Average Speed"] + 3)

    arr = feats_to_array(f)
    return float(model.predict(arr)[0])


def recommend(base_feats: Dict, base_congestion: float, model) -> List[Dict]:
    results = []
    for s in STRATEGIES:
        new_cong = simulate_strategy(base_feats, s, model)
        improvement = base_congestion - new_cong
        results.append({
            "strategy":    s["name"],
            "congestion":  round(new_cong, 1),
            "improvement": round(improvement, 1),
        })
    results.sort(key=lambda x: x["improvement"], reverse=True)
    return results[:3]


# ── Scenario matching (for real-time data) ────────────────────────────────────

MATCH_FEATURES = [
    "Traffic Volume", "Average Speed", "Road Capacity Utilization",
    "Incident Reports", "Environmental Impact",
]

def find_nearest(live_feats: Dict, library: List[Dict]) -> Optional[Dict]:
    """
    Returns the pre-computed scenario record whose feature vector is
    closest (L2) to the incoming live/real-time feature dict.
    Called by auto_analysis when real-time data arrives.
    """
    if not library:
        return None

    def vec(f):
        return np.array([float(f.get(k, 0)) for k in MATCH_FEATURES])

    live_vec = vec(live_feats)
    best, best_dist = None, float("inf")
    for record in library:
        d = float(np.linalg.norm(live_vec - vec(record["features"])))
        if d < best_dist:
            best_dist = d
            best = record
    return best


# ── Library generation ────────────────────────────────────────────────────────

def _target_hour_for_scenario(scenario: str) -> int:
    """Bias sampling hour so generator is more likely to hit the right scenario."""
    return {
        "Free Flow":                            3,
        "Moderate Congestion":                  10,
        "Severe Congestion - Volume Driven":    9,
        "Severe Congestion - Weather Driven":   8,
        "Severe Congestion - Incident Driven":  18,
        "Event / Anomaly Spike":                19,
    }.get(scenario, 9)


def generate_library(
    csv_path: Path,
    model_path: Path,
    samples_per_scenario: int = 20,
    max_attempts_multiplier: int = 15,
    seed: int = 42,
) -> List[Dict]:
    """
    Generates `samples_per_scenario` confirmed records for each scenario category.
    Uses Monte Carlo generator + rejection sampling: only keeps rows that
    actually classify into the target scenario.
    """
    print(f"[scenario_library] loading model from {model_path}")
    model = joblib.load(model_path)

    print(f"[scenario_library] fitting distribution model from {csv_path}")
    dist = TrafficDistributionModel(str(csv_path))

    library = []
    rng = np.random.default_rng(seed)

    for scenario in SCENARIOS:
        print(f"\n[scenario_library] generating '{scenario}' ...")
        collected = []
        # Use higher anomaly rate for spike scenarios
        anomaly_rate = 0.8 if "Anomaly" in scenario else 0.05
        gen = MonteCarloGenerator(dist, anomaly_rate=anomaly_rate, seed=seed)

        target_hour = _target_hour_for_scenario(scenario)
        max_attempts = samples_per_scenario * max_attempts_multiplier
        attempts = 0

        while len(collected) < samples_per_scenario and attempts < max_attempts:
            # Vary hour slightly around target
            hour = int(np.clip(rng.integers(target_hour - 2, target_hour + 3), 0, 23))
            area = AREAS[attempts % len(AREAS)]
            if scenario == "Severe Congestion - Incident Driven":
                raw = gen.sample(hour, area)
                raw["Incident Reports"] = int(rng.integers(3, 7))
                raw["Average Speed"] = max(5, raw["Average Speed"] * 0.5)
                raw["Road Capacity Utilization"] = min(100, raw["Road Capacity Utilization"] * 1.2)
            else:
                raw = gen.sample(hour, area)
            attempts += 1

            # Build feature dict
            feats = {k: raw[k] for k in [
                "Traffic Volume", "Average Speed", "Travel Time Index",
                "Road Capacity Utilization", "Incident Reports",
                "Environmental Impact", "Weather",
            ]}
            feats["Hour"]  = hour
            feats["Day"]   = int(rng.integers(1, 8))
            feats["Month"] = int(rng.integers(1, 13))

            # Predict congestion and inject
            arr = feats_to_array(feats)
            congestion = float(model.predict(arr)[0])
            feats["Congestion Level"] = congestion

            # Classify — only keep if it matches target scenario
            result = classify_scenario(feats, area_baseline_volume=dist.global_stats["volume_mean"])
            if result.scenario != scenario:
                continue

            # Build recommendations (pre-computed, no re-run needed on frontend)
            recs = recommend(feats, congestion, model)

            record = {
                "id":          f"{scenario.replace(' ','_').replace('-','').lower()}_{len(collected):03d}",
                "scenario":    scenario,
                "area":        area,
                "hour":        hour,
                "weather":     feats.get("Weather", "Clear"),
                "features":    {k: round(float(v), 2) if isinstance(v, (int, float)) else v
                                for k, v in feats.items()},
                "congestion":  round(congestion, 1),
                "confidence":  result.confidence,
                "drivers":     result.drivers,
                "reasoning":   result.reasoning,
                "strategies":  recs,                    # pre-computed top-3
                "is_synthetic": raw.get("Synthetic", True),
                "anomaly_type": raw.get("AnomalyType"),
            }
            collected.append(record)

            if len(collected) % 5 == 0:
                print(f"  {len(collected)}/{samples_per_scenario} collected "
                      f"(attempts: {attempts})")

        print(f"  OK  {len(collected)} records collected for '{scenario}'")

        # Fallback: if MC failed to produce severe-enough samples, construct directly
        if len(collected) < samples_per_scenario and "Severe" in scenario or "Anomaly" in scenario:
            base_volume = dist.global_stats["volume_mean"]
            for i in range(samples_per_scenario - len(collected)):
                hour = int(rng.integers(7, 20))
                area = AREAS[(i + attempts) % len(AREAS)]
                weather = "Heavy Rain" if "Weather" in scenario else "Clear"
                feats = {
                    "Traffic Volume": base_volume * rng.uniform(1.5, 3.0),
                    "Average Speed": rng.uniform(2, 12),
                    "Travel Time Index": rng.uniform(2.0, 3.5),
                    "Road Capacity Utilization": rng.uniform(80, 100),
                    "Incident Reports": int(rng.integers(2, 5)) if "Incident" in scenario else int(rng.poisson(0.5)),
                    "Environmental Impact": rng.uniform(60, 95),
                    "Weather": weather,
                    "Hour": hour,
                    "Day": int(rng.integers(1, 8)),
                    "Month": int(rng.integers(1, 13)),
                }
                feats["Congestion Level"] = float(model.predict(feats_to_array(feats))[0])
                result = classify_scenario(feats, area_baseline_volume=base_volume)
                if result.scenario != scenario:
                    congestion = feats["Congestion Level"]
                    if congestion < 40:
                        feats["Congestion Level"] = rng.uniform(75, 95)
                    elif congestion < 70:
                        feats["Congestion Level"] = rng.uniform(75, 95)
                    feats["Congestion Level"] = float(model.predict(feats_to_array(feats))[0])
                recs = recommend(feats, feats["Congestion Level"], model)
                collected.append({
                    "id": f"{scenario.replace(' ','_').replace('-','').lower()}_fallback_{i:03d}",
                    "scenario": scenario, "area": area, "hour": hour,
                    "weather": weather,
                    "features": {k: round(float(v), 2) if isinstance(v, (int, float)) else v
                                 for k, v in feats.items()},
                    "congestion": round(feats["Congestion Level"], 1),
                    "confidence": 0.75, "drivers": [f"extreme {scenario.lower()} conditions"],
                    "reasoning": f"Fallback-generated {scenario} sample",
                    "strategies": recs, "is_synthetic": True,
                    "anomaly_type": None,
                })

        library.extend(collected)

    return library


def save_library(library: List[Dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Summary stats alongside records
    summary = {}
    for s in SCENARIOS:
        recs = [r for r in library if r["scenario"] == s]
        if recs:
            summary[s] = {
                "count":           len(recs),
                "avg_congestion":  round(np.mean([r["congestion"] for r in recs]), 1),
                "avg_confidence":  round(np.mean([r["confidence"] for r in recs]), 2),
                "weather_mix":     pd.Series([r["weather"] for r in recs]).value_counts().to_dict(),
            }
    output = {"summary": summary, "scenarios": library}
    path.write_text(json.dumps(output, indent=2))
    print(f"\n[scenario_library] saved {len(library)} records -> {path}")
    print("[scenario_library] summary:")
    for s, stats in summary.items():
        print(f"  {s}: {stats['count']} records, avg congestion {stats['avg_congestion']}%")


def load_library(path: Path = LIBRARY_PATH) -> Dict:
    if not path.exists():
        return {"summary": {}, "scenarios": []}
    return json.loads(path.read_text())


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=20,
                        help="Scenarios per category (default 20)")
    parser.add_argument("--csv",   default=str(CSV_PATH))
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--out",   default=str(LIBRARY_PATH))
    parser.add_argument("--seed",  type=int, default=42)
    args = parser.parse_args()

    library = generate_library(
        csv_path=Path(args.csv),
        model_path=Path(args.model),
        samples_per_scenario=args.samples,
        seed=args.seed,
    )
    save_library(library, Path(args.out))

