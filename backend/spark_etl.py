import pandas as pd

df = pd.read_csv("data/bengaluru_traffic.csv", parse_dates=["Date"])

df["Hour"] = df["Date"].dt.hour
df["Day"] = df["Date"].dt.dayofweek + 1
df["Month"] = df["Date"].dt.month

cols = [
    "Traffic Volume", "Average Speed", "Travel Time Index",
    "Road Capacity Utilization", "Incident Reports", "Environmental Impact",
    "Hour", "Day", "Month", "Congestion Level"
]
df = df[cols].dropna()

df.to_parquet("data/processed_traffic.parquet", index=False)
print(f"Processed {len(df)} rows, saved to data/processed_traffic.parquet")
