# 🚦 Bengaluru Traffic AI: Digital Twin, XAI & Big Data Traffic Management

An end-to-end, high-performance, explainable AI-powered traffic forecasting, strategy simulation, and intelligence system designed for Bengaluru's complex urban infrastructure. The platform combines machine learning, computer vision, big data processing, and graph theory to empower urban planners and traffic authorities.

---

## 🏗️ System Architecture

The following diagram illustrates how the system's components interact:

```mermaid
graph TD
    subgraph Frontend [Presentation Layer - Streamlit]
        UI[Interactive Dashboard & Plots]
    end

    subgraph Backend [Core Logic Layer - FastAPI]
        API[FastAPI Server]
        XGB[XGBoost Forecasting]
        SHAP_E[SHAP Explainers]
        YOLO_E[YOLOv12 Vehicle Detector]
        Route[OSMnx Route Planner]
        Sim[What-If Strategy Engine]
    end

    subgraph Data [Data & Analytics Layer]
        CSV[(Traffic Logs CSV)]
        Spark[PySpark ETL Pipeline]
        Parquet[(Processed Parquet Data)]
        Graph[(OSMnx Road GraphML)]
        Model[(XGBoost & YOLO Weights)]
    end

    %% Flow links
    CSV --> Spark
    Spark --> Parquet
    Parquet --> API
    
    Graph --> Route
    Model --> XGB
    Model --> YOLO_E
    
    API --> UI
    UI --> API
    
    XGB --> SHAP_E
    SHAP_E --> API
    YOLO_E --> API
    Route --> API
    Sim --> API
```

---

## 🌟 Key Features

1. **XGBoost Congestion Forecasting Engine**: Predicts real-time road congestion levels using key variables such as traffic volume, road capacity utilization, average speed, incident count, and meteorological data.
2. **SHAP (Explainable AI)**: Utilizes `shap.TreeExplainer` on the XGBoost model to yield feature attribution explanations. Planners can visualize which exact factors (e.g. volume spike, capacity bottleneck, or rainfall) caused the prediction via waterfall and feature importance charts.
3. **Digital Twin Strategy Simulator**: Simulates urban planning options (green light timings, heavy truck restrictions, bus priority lanes, and traffic diversion percentages) and calculates expected emission/congestion/speed benefits.
4. **YOLOv12 Vehicle Intelligence**: Supports uploading traffic camera images to detect, classify, and count vehicles (Cars, Bikes, Autos, Buses, Trucks) and calculate traffic density metrics.
5. **OSMnx Route Planner & Diversion Impact Analyzer**: Resolves shortest travel-time routing over Bengaluru's actual road graph, proposing diversion recommendations and simulating traffic displacement.
6. **Big Data Analytics Pipeline**: Runs Spark ETL processing on traffic records to aggregate trends by hour, weekday, and month.

---

## 📂 Project Structure

```
bengaluru_traffic_ai/
├── backend/
│   ├── api.py                    # FastAPI server & endpoints
│   ├── config.py                 # Absolute path configurations & API keys
│   ├── requirements.txt          # Python dependencies
│   ├── route_planner.py          # OSMnx & NetworkX route calculation
│   ├── spark_etl.py              # Initial PySpark ETL (CSV -> Parquet)
│   ├── spark_analytics.py        # Spark analytics aggregator (Parquet -> JSON)
│   ├── model/
│   │   ├── train_model.py        # XGBoost training script
│   │   └── congestion_model.pkl  # Trained model checkpoint
│   ├── explainers/
│   │   └── shap_engine.py        # SHAP attribution generation
│   ├── simulator/
│   │   └── strategy_engine.py    # Rule-based traffic strategy simulation
│   ├── detection/
│   │   └── yolo_detector.py      # YOLO vehicle detection module
│   ├── data/
│   │   ├── bengaluru_traffic.csv  # Raw dataset
│   │   ├── area_features.json    # Static area feature lookup database
│   │   └── bengaluru.graphml      # Saved OSMnx road graph
│   └── yolo/
│       └── best.pt               # Trained YOLOv12-S weights
└── frontend/
    ├── app.py                    # Streamlit digital twin dashboard
    └── assets/
        └── style.css             # Dashboard theme stylesheet
```

---

## 🛠️ Installation & Setup

### Prerequisites
- **Python**: v3.9 or higher
- **Java**: JRE 8/11 (Required for PySpark execution)
- **Git**: Installed for remote updates

### Step 1: Install Dependencies
Navigate to the backend directory and install the required modules:
```bash
cd backend
pip install -r requirements.txt
```

### Step 2: Download Bengaluru Road Graph
Ensure you have internet access, then download the road network layout for route planning:
```python
import osmnx as ox
G = ox.graph_from_place("Bengaluru, Karnataka, India", network_type="drive")
ox.save_graphml(G, "backend/data/bengaluru.graphml")
```

### Step 3: Run the Big Data ETL Pipeline
Run Spark ETL to process raw CSV records into parquet files and aggregate statistical insights:
```bash
# Process raw logs
python backend/spark_etl.py

# Generate analytics aggregates
python backend/spark_analytics.py
```

### Step 4: Model Training
To retrain the XGBoost predictive model, execute:
```bash
cd backend/model
python train_model.py
```

### Step 5: Start the FastAPI Backend
Initialize the backend server. It defaults to listening on port `8000`:
```bash
cd backend
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

### Step 6: Launch the Streamlit Dashboard
Open a new shell and start the frontend dashboard:
```bash
cd frontend
streamlit run app.py
```

---

## 📡 API Reference

### 1. Predict Congestion
* **Endpoint**: `POST /predict`
* **Request Payload**:
```json
{
  "area": "Whitefield",
  "road": "ITPL Main Road",
  "date": "2026-06-15",
  "time": "18:30",
  "weather": "Rain"
}
```
* **Response**:
```json
{
  "congestion": 84.0
}
```

### 2. Digital Twin Strategy Simulation
* **Endpoint**: `POST /simulate`
* **Request Payload**:
```json
{
  "context": {
    "area": "Whitefield",
    "road": "ITPL Main Road",
    "date": "2026-06-15",
    "time": "18:30",
    "weather": "Rain"
  },
  "signal_green_time": 90,
  "diversion_percent": 15.0,
  "truck_restriction": true,
  "event_day": false,
  "rain_intensity": "No Rain",
  "bus_priority_lane": true
}
```
* **Response**:
```json
{
  "current_congestion": 84.0,
  "simulated_congestion": 58.0,
  "improvement": 26.0,
  "current_speed": 18.0,
  "simulated_speed": 31.0,
  "current_emissions": 92.0,
  "simulated_emissions": 70.0
}
```

### 3. Generate SHAP Explanations
* **Endpoint**: `POST /explain`
* **Request Payload**: `PredictRequest`
* **Response**:
```json
{
  "waterfall": "<base64_encoded_png_bytes>",
  "bar": "<base64_encoded_png_bytes>",
  "prediction": 84.0
}
```

### 4. Route Planning & Diversion Analysis
* **Endpoint**: `POST /route_plan`
* **Request Payload**:
```json
{
  "origin": "Whitefield",
  "destination": "MG Road"
}
```
* **Response**:
```json
{
  "fastest": { "distance_km": 16.0, "time_min": 52.0 },
  "shortest": { "distance_km": 19.0, "time_min": 34.0 },
  "diversion_suggestion": "Divert 20% traffic through Route B",
  "congestion_impact": "84% → 72%"
}
```

---

## 🛠️ Technology Stack Detail

- **FastAPI**: Asynchronous high-performance web frame serving API requests.
- **XGBoost**: Extreme Gradient Boosting algorithm used to build the congestion forecasting regression model.
- **SHAP (SHapley Additive exPlanations)**: Game-theoretic approach to explain individual predictions by attributing impacts to features.
- **YOLOv12-S**: Fast and accurate vehicle detection model from `ultralytics` for extracting metadata from image streams.
- **OSMnx / NetworkX**: Python libraries to download, model, analyze, and visualize street networks from OpenStreetMap.
- **PySpark**: Core data analytics engine used to handle batch extract-transform-load computations.
- **Streamlit & Plotly**: Rich visual dashboard offering real-time user-controlled simulations and data graphs.
