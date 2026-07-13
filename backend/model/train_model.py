import pandas as pd
import xgboost as xgb
import joblib
from sklearn.model_selection import train_test_split

df = pd.read_parquet("C:\\Users\\Yashas H D\\Desktop\\PYTHON\\BDT\\bengaluru_traffic_ai\\backend\\data\\processed_traffic.parquet")

features = [
    "Traffic Volume", "Average Speed", "Travel Time Index",
    "Road Capacity Utilization", "Incident Reports", "Environmental Impact",
    "Hour", "Day", "Month"
]

X = df[features]
y = df["Congestion Level"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = xgb.XGBRegressor(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.8,
    random_state=42
)
model.fit(X_train, y_train)

joblib.dump(model, "C:\\Users\\Yashas H D\\Desktop\\PYTHON\\BDT\\bengaluru_traffic_ai\\backend\\model\\congestion_model.pkl")
print("Model saved.")
