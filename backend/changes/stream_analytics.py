"""
stream_analytics.py  (pandas-based Spark replacement)
Watches stream_input/ for new JSON batches (from stream_producer.py OR
monte_carlo_generator.py), maintains a 2-hour rolling window, computes
aggregations, and writes spark_analytics.json + scenario_counts.json.
Run as a separate process: python stream_analytics.py
"""
import json
import time
import glob
import os
import sys
from pathlib import Path
from typing import Set

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from simulator.scenario_classifier import classify_scenario, SCENARIOS

STREAM_DIR   = Path("data/stream_input")
ANALYTICS_OUT = Path("data/spark_analytics.json")
SCENARIO_OUT  = Path("data/scenario_counts.json")
WINDOW_HOURS  = 2
POLL_INTERVAL = 5   # seconds


class RollingAggregator:
    def __init__(self):
        self.df: pd.DataFrame = pd.DataFrame()
        self._seen_files: Set[str] = set()

    def _load_new(self):
        files = sorted(glob.glob(str(STREAM_DIR / "*.json")))
        new_rows = []
        for fpath in files:
            if fpath in self._seen_files:
                continue
            try:
                data = json.loads(Path(fpath).read_text())
                if isinstance(data, list):
                    new_rows.extend(data)
                elif isinstance(data, dict):
                    new_rows.append(data)
                self._seen_files.add(fpath)
            except Exception as e:
                print(f"[stream_analytics] skip {fpath}: {e}")

        if new_rows:
            new_df = pd.DataFrame(new_rows)
            self.df = pd.concat([self.df, new_df], ignore_index=True)

        # Rolling window: keep only last WINDOW_HOURS of data
        if "Timestamp" in self.df.columns:
            self.df["Timestamp"] = pd.to_datetime(self.df["Timestamp"], errors="coerce")
            cutoff = pd.Timestamp.now() - pd.Timedelta(hours=WINDOW_HOURS)
            self.df = self.df[self.df["Timestamp"] >= cutoff].reset_index(drop=True)
        elif len(self.df) > 5000:
            self.df = self.df.tail(5000).reset_index(drop=True)

    def _source_breakdown(self) -> dict:
        if "Synthetic" not in self.df.columns:
            return {"real": len(self.df), "synthetic": 0, "anomaly_counts": {}}
        synth_mask = self.df["Synthetic"].astype(bool)
        real_count = int((~synth_mask).sum())
        synth_count = int(synth_mask.sum())
        anomaly_counts = {}
        if "AnomalyType" in self.df.columns:
            ac = (
                self.df[synth_mask & self.df["AnomalyType"].notna()]
                ["AnomalyType"].value_counts().to_dict()
            )
            anomaly_counts = {str(k): int(v) for k, v in ac.items()}
        return {"real": real_count, "synthetic": synth_count,
                "anomaly_counts": anomaly_counts}

    def _scenario_counts(self) -> dict:
        counts = {s: 0 for s in SCENARIOS}
        for _, row in self.df.iterrows():
            feats = row.to_dict()
            try:
                result = classify_scenario(feats)
                counts[result.scenario] = counts.get(result.scenario, 0) + 1
            except Exception:
                pass
        return counts

    def compute(self) -> dict:
        df = self.df
        if df.empty:
            return None

        def safe_groupby(col, val_col):
            if col not in df.columns or val_col not in df.columns:
                return {}
            g = df.groupby(col)[val_col].mean().round(2)
            return {str(k): float(v) for k, v in g.items()}

        hourly   = safe_groupby("Hour", "Congestion Level")
        weekday  = safe_groupby("Day",  "Congestion Level")
        env      = safe_groupby("Month", "Environmental Impact")
        volume   = safe_groupby("Month", "Traffic Volume")

        weather_impact = {}
        if "Weather" in df.columns and "Congestion Level" in df.columns:
            weather_impact = {
                str(k): round(float(v), 2)
                for k, v in df.groupby("Weather")["Congestion Level"].mean().items()
            }

        area_congestion = {}
        if "Area" in df.columns and "Congestion Level" in df.columns:
            area_congestion = {
                str(k): round(float(v), 2)
                for k, v in df.groupby("Area")["Congestion Level"].mean().items()
            }

        return {
            "hourly_congestion":  hourly,
            "weekday_congestion": weekday,
            "env_trend":          env,
            "volume_trend":       volume,
            "weather_impact":     weather_impact,
            "area_congestion":    area_congestion,
            "top_roads":          [],
            "source_breakdown":   self._source_breakdown(),
            "window_rows":        len(df),
            "window_hours":       WINDOW_HOURS,
        }

    def write(self, analytics: dict, scenario_counts: dict):
        ANALYTICS_OUT.parent.mkdir(parents=True, exist_ok=True)
        ANALYTICS_OUT.write_text(json.dumps(analytics, indent=2))
        SCENARIO_OUT.write_text(json.dumps(scenario_counts, indent=2))

    def run(self):
        print(f"[stream_analytics] watching {STREAM_DIR}, poll={POLL_INTERVAL}s")
        STREAM_DIR.mkdir(parents=True, exist_ok=True)
        while True:
            self._load_new()
            analytics = self.compute()
            if analytics:
                scenario_counts = self._scenario_counts()
                self.write(analytics, scenario_counts)
                breakdown = analytics["source_breakdown"]
                print(
                    f"[stream_analytics] rows={analytics['window_rows']} "
                    f"real={breakdown['real']} synthetic={breakdown['synthetic']} "
                    f"anomalies={breakdown['anomaly_counts']}"
                )
            time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    RollingAggregator().run()
