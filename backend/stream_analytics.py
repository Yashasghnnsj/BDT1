import json
import time
import glob
import shutil
from pathlib import Path
from datetime import timedelta

import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent
STREAM_INPUT = BASE / "data" / "stream_input"
ANALYTICS_OUT = BASE / "data" / "spark_analytics.json"
SCENARIO_OUT = BASE / "data" / "scenario_counts.json"
ROLLING_WINDOW = timedelta(hours=2)
PROCESS_INTERVAL = 5

class RollingAggregator:
    def __init__(self):
        self.df = pd.DataFrame()
        self.processed = set()

    def _load_new(self):
        files = sorted(glob.glob(str(STREAM_INPUT / "*.json")) +
                       glob.glob(str(STREAM_INPUT / "*.csv")))
        new_dfs = []
        for fpath in files:
            if fpath in self.processed:
                continue
            try:
                if fpath.lower().endswith(".csv"):
                    df = pd.read_csv(fpath)
                    df = df.rename(columns={
                        "Weather Conditions": "Weather",
                        "Roadwork and Construction Activity": "Roadwork",
                    })
                    if "Date" in df.columns:
                        _d = pd.to_datetime(df["Date"], errors="coerce")
                        if "Hour" not in df.columns:
                            df["Hour"] = _d.dt.hour.fillna(0).astype(int)
                        if "Day" not in df.columns:
                            df["Day"] = _d.dt.dayofweek
                        if "Month" not in df.columns:
                            df["Month"] = _d.dt.month
                else:
                    df = pd.read_json(fpath)
                for col in ["Traffic Volume", "Average Speed", "Congestion Level",
                            "Environmental Impact", "Incident Reports", "Hour", "Day", "Month",
                            "source"]:
                    if col not in df.columns:
                        df[col] = "replay" if col == "source" else 0
                if "Date" in df.columns:
                    df["Date"] = pd.to_datetime(df["Date"])
                new_dfs.append(df)
                self.processed.add(fpath)
            except Exception as e:
                print(f"[agg] skip {Path(fpath).name}: {e}")

        if new_dfs:
            combined = pd.concat(new_dfs, ignore_index=True)
            self.df = pd.concat([self.df, combined], ignore_index=True)
            MAX_ROWS = 5000   # keep last 5000 rows (~33 minutes of data at 15 rows/3s)
            if len(self.df) > MAX_ROWS:
                self.df = self.df.tail(MAX_ROWS).reset_index(drop=True)
            self.processed = {f for f in self.processed if Path(f).exists()}

    def compute(self):
        if self.df.empty:
            return None, {}

        hourly = self.df.groupby("Hour")["Congestion Level"].mean().reset_index()
        hourly.columns = ["hour", "avg_congestion"]

        weekday = self.df.groupby("Day")["Congestion Level"].mean().reset_index()
        weekday.columns = ["day", "avg_congestion"]

        env = pd.DataFrame()
        if "Month" in self.df.columns and self.df["Month"].nunique() > 1:
            env = self.df.groupby("Month")["Environmental Impact"].mean().reset_index()
            env.columns = ["month", "avg_env"]

        volume = self.df.groupby("Hour")["Traffic Volume"].mean().reset_index()
        volume.columns = ["hour", "avg_volume"]

        area_congestion = {}
        if "Area Name" in self.df.columns and "Congestion Level" in self.df.columns:
            area_congestion = {
                str(k): round(float(v), 2)
                for k, v in self.df.groupby("Area Name")["Congestion Level"].mean().items()
            }
        elif "Area" in self.df.columns and "Congestion Level" in self.df.columns:
            area_congestion = {
                str(k): round(float(v), 2)
                for k, v in self.df.groupby("Area")["Congestion Level"].mean().items()
            }

        source_brk = {"replay": 0, "synthetic": 0}
        if "source" in self.df.columns:
            src_counts = self.df["source"].value_counts().to_dict()
            source_brk = {"replay": src_counts.get("replay", 0), "synthetic": src_counts.get("synthetic", 0)}

        analytics = {
            "hourly_congestion": hourly.to_dict(orient="records"),
            "weekday_congestion": weekday.to_dict(orient="records"),
            "env_trend": env.to_dict(orient="records") if not env.empty else [],
            "volume_trend": volume.to_dict(orient="records"),
            "area_congestion": area_congestion,
            "source_breakdown": source_brk,
            "last_updated": time.time(),
        }

        scenarios = []
        for _, row in self.df.iterrows():
            row_dict = row.to_dict()
            scenarios.append(row_dict.get("scenario", "Unknown"))
        counts = pd.Series(scenarios).value_counts().to_dict() if scenarios else {}

        return analytics, counts

    def write(self, analytics, scenario_counts):
        if analytics:
            tmp = str(ANALYTICS_OUT) + ".tmp"
            with open(tmp, "w") as f:
                json.dump(analytics, f, default=str)
            shutil.move(tmp, str(ANALYTICS_OUT))
        if scenario_counts:
            tmp = str(SCENARIO_OUT) + ".tmp"
            with open(tmp, "w") as f:
                json.dump(scenario_counts, f)
            shutil.move(tmp, str(SCENARIO_OUT))

def main():
    STREAM_INPUT.mkdir(parents=True, exist_ok=True)
    agg = RollingAggregator()
    print(f"[aggregator] watching {STREAM_INPUT}")
    while True:
        agg._load_new()
        analytics, counts = agg.compute()
        agg.write(analytics, counts)
        if analytics:
            print(f"[aggregator] updated ({len(agg.df)} rows in window)")
        time.sleep(PROCESS_INTERVAL)

if __name__ == "__main__":
    main()
