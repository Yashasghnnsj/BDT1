import pandas as pd
import json
import config

df = pd.read_csv(config.CSV_PATH, parse_dates=["Date"])
df["Day"] = df["Date"].dt.dayofweek + 1
df["Month"] = df["Date"].dt.month

weekday = df.groupby("Day")["Congestion Level"].mean().reset_index()
weekday.columns = ["day", "avg_congestion"]
weekday["avg_congestion"] = weekday["avg_congestion"].round(2)

env_trend = df.groupby("Month")["Environmental Impact"].mean().reset_index()
env_trend.columns = ["month", "avg_env"]
env_trend["avg_env"] = env_trend["avg_env"].round(2)

volume_trend = df.groupby("Month")["Traffic Volume"].mean().reset_index()
volume_trend.columns = ["month", "avg_volume"]
volume_trend["avg_volume"] = volume_trend["avg_volume"].round(0)

top_roads = df.groupby(["Area Name", "Road/Intersection Name"])["Congestion Level"].mean().reset_index()
top_roads.columns = ["Area", "Road", "avg_congestion"]
top_roads = top_roads.sort_values("avg_congestion", ascending=False).head(10)
top_roads["avg_congestion"] = top_roads["avg_congestion"].round(2)
top_roads_list = top_roads.to_dict(orient="records")

area_congestion = df.groupby("Area Name")["Congestion Level"].mean().reset_index()
area_congestion.columns = ["area", "avg_congestion"]
area_congestion["avg_congestion"] = area_congestion["avg_congestion"].round(2)
area_congestion = area_congestion.sort_values("avg_congestion", ascending=False).to_dict(orient="records")

weather_impact = df.groupby("Weather Conditions")["Congestion Level"].mean().reset_index()
weather_impact.columns = ["weather", "avg_congestion"]
weather_impact["avg_congestion"] = weather_impact["avg_congestion"].round(2)
weather_impact = weather_impact.sort_values("avg_congestion", ascending=False).to_dict(orient="records")

hourly_by_area = df.groupby(["Area Name", "Day"])["Congestion Level"].mean().reset_index()
hourly_by_area.columns = ["area", "day", "avg_congestion"]
hourly_by_area["avg_congestion"] = hourly_by_area["avg_congestion"].round(2)
heatmap = hourly_by_area.pivot(index="area", columns="day", values="avg_congestion").fillna(0)
heatmap_data = heatmap.values.tolist()
heatmap_areas = heatmap.index.tolist()
heatmap_days = [int(c) for c in heatmap.columns]

analytics = {
    "weekday_congestion": weekday.to_dict(orient="records"),
    "top_roads": top_roads_list,
    "env_trend": env_trend.to_dict(orient="records"),
    "volume_trend": volume_trend.to_dict(orient="records"),
    "area_congestion": area_congestion,
    "weather_impact": weather_impact,
    "heatmap": {"areas": heatmap_areas, "days": heatmap_days, "data": heatmap_data},
    "last_updated": pd.Timestamp.now().isoformat()
}

with open(config.ANALYTICS_JSON_PATH, "w") as f:
    json.dump(analytics, f, indent=2)
print("Analytics saved to", config.ANALYTICS_JSON_PATH)
print(f"  {len(weekday)} weekday, {len(top_roads_list)} top roads, {len(area_congestion)} areas, {len(weather_impact)} weather")
