import pandas as pd
import time
import json
import argparse
from pathlib import Path

BATCH_SIZE = 15
SLEEP_SEC = 3

def replay(csv_path, batch_size=BATCH_SIZE, interval_sec=SLEEP_SEC):
    stream_dir = Path(__file__).resolve().parent / "data" / "stream_input"
    stream_dir.mkdir(exist_ok=True)
    import time as _t
    cutoff = _t.time() - 600   # 10 minutes
    for pattern in ("*.json", "*.csv"):
        for f in stream_dir.glob(pattern):
            try:
                if f.stat().st_mtime < cutoff:
                    f.unlink()
            except Exception:
                pass

    df = pd.read_csv(csv_path, parse_dates=["Date"]).sort_values("Date")
    df["Hour"] = df["Date"].dt.hour
    df["Day"] = df["Date"].dt.dayofweek + 1
    df["Month"] = df["Date"].dt.month
    df["Weather"] = "Clear"

    keep = ["Traffic Volume", "Average Speed", "Travel Time Index",
            "Road Capacity Utilization", "Incident Reports",
            "Environmental Impact", "Congestion Level",
            "Hour", "Day", "Month", "Date", "Weather"]
    df = df[keep]
    total = len(df)
    seq = 0

    print(f"Replay producer: {total} rows, batch={batch_size}, interval={interval_sec}s")
    while True:
        for start in range(0, total, batch_size):
            batch = df.iloc[start:start + batch_size]
            records = []
            for _, row in batch.iterrows():
                rec = row.to_dict()
                rec["Date"] = rec["Date"].isoformat()
                rec["Synthetic"] = False
                rec["AnomalyType"] = None
                records.append(rec)
            fname = stream_dir / f"replay_{int(time.time())}_{seq}.json"
            with open(fname, "w") as f:
                json.dump(records, f)
            print(f"[replay] {fname.name} ({len(records)} rows)")
            seq += 1
            time.sleep(interval_sec)
        print("[replay] loop complete, restarting...")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(Path(__file__).resolve().parent / "data" / "bengaluru_traffic.csv"))
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--interval", type=float, default=SLEEP_SEC)
    args = parser.parse_args()
    replay(args.csv, args.batch_size, args.interval)
