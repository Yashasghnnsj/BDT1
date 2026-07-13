import os
import json
from datetime import datetime
from pyspark.sql import SparkSession

def run_map_reduce():
    # Initialize Spark Session (MapReduce execution environment)
    spark = SparkSession.builder \
        .appName("BengaluruTrafficMapReduce") \
        .master("local[*]") \
        .getOrCreate()
        
    print("Spark Session initialized successfully.")
    
    # 1. Read input dataset as an RDD (Resilient Distributed Dataset)
    csv_path = "data/bengaluru_traffic.csv"
    rdd = spark.read.csv(csv_path, header=True).rdd
    
    # Filter out empty or header corruption rows
    valid_rdd = rdd.filter(lambda row: row['Date'] is not None and row['Congestion Level'] is not None)
    
    # Cache RDD for faster processing across multiple MapReduce passes
    valid_rdd.cache()
    
    # -------------------------------------------------------------
    # PASS 1: Hourly Congestion Analysis (MapReduce)
    # -------------------------------------------------------------
    # Mapper: Key = Hour (int), Value = (Congestion Level, 1)
    hourly_map = valid_rdd.map(lambda r: (
        datetime.strptime(r['Date'], "%Y-%m-%d").hour if len(r['Date']) <= 10 
        else datetime.strptime(r['Date'], "%Y-%m-%d %H:%M:%S").hour if ":" in r['Date'] 
        else 0, 
        (float(r['Congestion Level']), 1)
    ))
    # Reducer: Combine counts and sums by Hour key
    hourly_reduce = hourly_map.reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
    # Final projection to compute average
    hourly_congestion = hourly_reduce.mapValues(lambda v: round(v[0] / v[1], 2)).collect()
    
    # -------------------------------------------------------------
    # PASS 2: Weekday Congestion Analysis (MapReduce)
    # -------------------------------------------------------------
    # Mapper: Key = Weekday (int, 1-7), Value = (Congestion Level, 1)
    weekday_map = valid_rdd.map(lambda r: (
        datetime.strptime(r['Date'], "%Y-%m-%d").isoweekday() if len(r['Date']) <= 10
        else datetime.strptime(r['Date'], "%Y-%m-%d %H:%M:%S").isoweekday() if ":" in r['Date']
        else 1,
        (float(r['Congestion Level']), 1)
    ))
    # Reducer
    weekday_reduce = weekday_map.reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
    weekday_congestion = weekday_reduce.mapValues(lambda v: round(v[0] / v[1], 2)).collect()

    # -------------------------------------------------------------
    # PASS 3: Environmental Impact Trend (MapReduce)
    # -------------------------------------------------------------
    # Mapper: Key = Month (int, 1-12), Value = (Environmental Impact, 1)
    env_map = valid_rdd.map(lambda r: (
        datetime.strptime(r['Date'], "%Y-%m-%d").month if len(r['Date']) <= 10
        else datetime.strptime(r['Date'], "%Y-%m-%d %H:%M:%S").month if ":" in r['Date']
        else 1,
        (float(r['Environmental Impact']), 1)
    ))
    # Reducer
    env_reduce = env_map.reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
    env_trend = env_reduce.mapValues(lambda v: round(v[0] / v[1], 2)).collect()

    # -------------------------------------------------------------
    # PASS 4: Traffic Volume Trend (MapReduce)
    # -------------------------------------------------------------
    # Mapper: Key = Hour (int), Value = (Traffic Volume, 1)
    volume_map = valid_rdd.map(lambda r: (
        datetime.strptime(r['Date'], "%Y-%m-%d").hour if len(r['Date']) <= 10
        else datetime.strptime(r['Date'], "%Y-%m-%d %H:%M:%S").hour if ":" in r['Date']
        else 0,
        (float(r['Traffic Volume']), 1)
    ))
    # Reducer
    volume_reduce = volume_map.reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
    volume_trend = volume_reduce.mapValues(lambda v: round(v[0] / v[1], 2)).collect()

    # Convert MapReduce output lists to sorted JSON-friendly formats
    analytics = {
        "hourly_congestion": [{"Hour": k, "avg_congestion": v} for k, v in sorted(hourly_congestion)],
        "weekday_congestion": [{"Weekday": k, "avg_congestion": v} for k, v in sorted(weekday_congestion)],
        "top_roads": [],  # Optional, can list top roads
        "env_trend": [{"Month": k, "avg_env": v} for k, v in sorted(env_trend)],
        "volume_trend": [{"Hour": k, "avg_volume": v} for k, v in sorted(volume_volume_trend := volume_trend)]
    }
    
    # Save the output results to disk
    output_path = "data/spark_analytics.json"
    with open(output_path, "w") as f:
        json.dump(analytics, f, indent=4)
        
    print(f"MapReduce completed. Analytical results saved to {output_path}")
    spark.stop()

if __name__ == "__main__":
    run_map_reduce()
