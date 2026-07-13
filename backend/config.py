import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
TOMTOM_API_KEY = "z19b98L5pwvJnldFok8ki6fPkjvCAqpH"

MODEL_PATH = str(BACKEND_DIR / "model" / "congestion_model.pkl")
YOLO_MODEL_PATH = str(BACKEND_DIR / "yolo" / "best.pt")
AREA_FEATURES_PATH = str(BACKEND_DIR / "data" / "area_features.json")
ANALYTICS_JSON_PATH = str(BACKEND_DIR / "data" / "spark_analytics.json")
STREAM_INPUT_DIR = str(BACKEND_DIR / "data" / "stream_input")
CSV_PATH = str(BACKEND_DIR / "data" / "bengaluru_traffic.csv")

ALLOWED_ORIGINS = ["*"]

AREA_BBOXES = {
    "Whitefield": "12.95,77.73,12.99,77.77",
    "Indiranagar": "12.96,77.62,12.99,77.66",
    "Koramangala": "12.91,77.60,12.95,77.64",
    "M.G. Road": "12.96,77.59,12.98,77.62",
    "Electronic City": "12.82,77.63,12.86,77.67",
    "Jayanagar": "12.91,77.57,12.95,77.60",
    "Hebbal": "12.98,77.58,13.01,77.61",
    "Yeshwanthpur": "13.01,77.54,13.04,77.57"
}

AREA_COORDS = {
    "Whitefield": "12.9698,77.7500",
    "Indiranagar": "12.9784,77.6408",
    "Koramangala": "12.9279,77.6271",
    "M.G. Road": "12.9719,77.6067",
    "Electronic City": "12.8399,77.6570",
    "Jayanagar": "12.9308,77.5838",
    "Hebbal": "12.9980,77.5950",
    "Yeshwanthpur": "13.0262,77.5504"
}
