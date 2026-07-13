import json
import time
import argparse
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import pandas as pd

WEATHER_STATES = ["Clear", "Light Rain", "Moderate Rain", "Heavy Rain"]
WEATHER_TRANSITIONS = np.array([
    [0.92, 0.06, 0.015, 0.005],
    [0.30, 0.55, 0.12, 0.03],
    [0.10, 0.25, 0.50, 0.15],
    [0.05, 0.10, 0.25, 0.60],
])

class TrafficDistributionModel:
    def __init__(self, csv_path: str):
        df = pd.read_csv(csv_path, parse_dates=["Date"])
        df["Hour"] = df["Date"].dt.hour
        self.hourly_stats = {}
        for hour, group in df.groupby("Hour"):
            self.hourly_stats[int(hour)] = {
                "volume_mean": float(group["Traffic Volume"].mean()),
                "volume_std": float(max(group["Traffic Volume"].std(), 1)),
                "speed_mean": float(group["Average Speed"].mean()),
                "speed_std": float(max(group["Average Speed"].std(), 1)),
                "env_mean": float(group["Environmental Impact"].mean()),
                "env_std": float(max(group["Environmental Impact"].std(), 1)),
                "incident_lambda": float(max(group["Incident Reports"].mean(), 0.05)),
            }
        self.global_stats = {
            "volume_mean": float(df["Traffic Volume"].mean()),
            "volume_std": float(df["Traffic Volume"].std()),
            "speed_mean": float(df["Average Speed"].mean()),
            "speed_std": float(df["Average Speed"].std()),
            "env_mean": float(df["Environmental Impact"].mean()),
            "env_std": float(df["Environmental Impact"].std()),
            "incident_lambda": float(df["Incident Reports"].mean()),
        }

    def stats_for_hour(self, hour: int) -> Dict:
        return self.hourly_stats.get(hour, self.global_stats)

class MonteCarloGenerator:
    def __init__(self, dist_model: TrafficDistributionModel, anomaly_rate: float = 0.05, seed: int = None):
        self.dist = dist_model
        self.anomaly_rate = anomaly_rate
        self.rng = np.random.default_rng(seed)
        self._weather_idx = 0

    def _step_weather(self) -> str:
        probs = WEATHER_TRANSITIONS[self._weather_idx]
        self._weather_idx = self.rng.choice(len(WEATHER_STATES), p=probs)
        return WEATHER_STATES[self._weather_idx]

    def _sample_base(self, hour: int):
        s = self.dist.stats_for_hour(hour)
        volume = max(0, self.rng.normal(s["volume_mean"], s["volume_std"]))
        speed = max(2, self.rng.normal(s["speed_mean"], s["speed_std"]))
        env = float(np.clip(self.rng.normal(s["env_mean"], s["env_std"]), 0, 100))
        incidents = int(self.rng.poisson(s["incident_lambda"]))
        return volume, speed, env, incidents

    def _apply_weather(self, speed, incidents, env, weather):
        if weather == "Light Rain":
            speed *= 0.92; incidents += int(self.rng.binomial(1, 0.15)); env *= 1.1
        elif weather == "Moderate Rain":
            speed *= 0.78; incidents += int(self.rng.binomial(1, 0.30)); env *= 1.25
        elif weather == "Heavy Rain":
            speed *= 0.55; incidents += int(self.rng.binomial(1, 0.50)); env *= 1.45
        return speed, incidents, env

    def _force_anomaly(self, volume, speed, incidents, env):
        kind = self.rng.choice(["event_spike", "incident_pileup", "gridlock"])
        if kind == "event_spike":
            volume *= self.rng.uniform(1.6, 2.2)
        elif kind == "incident_pileup":
            incidents += int(self.rng.integers(2, 5))
            speed *= 0.5
        elif kind == "gridlock":
            speed = max(2, speed * 0.25)
            volume *= 1.3
        return volume, speed, incidents, env, str(kind)

    def sample(self, hour: int, area: str = "Generic") -> Dict:
        weather = self._step_weather()
        volume, speed, env, incidents = self._sample_base(hour)
        speed, incidents, env = self._apply_weather(speed, incidents, env, weather)

        anomaly_tag = None
        if self.rng.random() < self.anomaly_rate:
            volume, speed, incidents, env, anomaly_tag = self._force_anomaly(volume, speed, incidents, env)

        global_speed_mean = self.dist.global_stats["speed_mean"]
        capacity_util = float(np.clip(100 - (speed / max(global_speed_mean, 1)) * 40, 5, 100))
        tti = round(float(max(1.0, global_speed_mean / max(speed, 1))), 2)

        return {
            "Area": str(area),
            "Hour": int(hour),
            "Traffic Volume": round(float(volume), 1),
            "Average Speed": round(float(speed), 1),
            "Travel Time Index": tti,
            "Road Capacity Utilization": round(capacity_util, 1),
            "Incident Reports": int(incidents),
            "Environmental Impact": round(float(np.clip(env, 0, 100)), 1),
            "Weather": str(weather),
            "Synthetic": True,
            "AnomalyType": anomaly_tag,
        }

    def generate_batch(self, n: int, hour: int = None, area: str = "Generic"):
        h = hour if hour is not None else pd.Timestamp.now().hour
        return [self.sample(h, area) for _ in range(n)]

def stream_to_disk(generator, out_dir, interval_sec=5.0, area="Generic", batch_size=1):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    i = 0
    while True:
        hour = pd.Timestamp.now().hour
        batch = generator.generate_batch(batch_size, hour=hour, area=area)
        fname = out_path / f"synthetic_{int(time.time())}_{i}.json"
        with open(fname, "w") as f:
            json.dump(batch, f)
        print(f"[monte_carlo] wrote {fname.name} ({len(batch)} rows, hour={hour})")
        i += 1
        time.sleep(interval_sec)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(Path(__file__).resolve().parent.parent / "data" / "bengaluru_traffic.csv"))
    parser.add_argument("--mode", choices=["test", "stream"], default="test")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "stream_input"))
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--anomaly_rate", type=float, default=0.05)
    args = parser.parse_args()

    dist = TrafficDistributionModel(args.csv)
    gen = MonteCarloGenerator(dist, anomaly_rate=args.anomaly_rate)

    if args.mode == "test":
        for row in gen.generate_batch(5, hour=9):
            print(row)
    else:
        stream_to_disk(gen, args.out, interval_sec=args.interval)
