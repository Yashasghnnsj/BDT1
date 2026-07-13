"""
auto_analysis.py
Runs congestion prediction → scenario classification → strategy recommendation
→ SHAP explanation automatically for each monitored area.
Started as a daemon thread by api.py on startup.
Avoids circular imports by importing heavy modules lazily inside the thread.
Updates LIVE_STATE (from live_state.py) with full enriched alert dicts.
"""
import threading
import time
import traceback
from typing import Dict, Any

# Populated by api.py after model/shap/strategy modules are loaded
_deps: Dict[str, Any] = {}
_stop_event = threading.Event()

MONITORED = [
    {"area": "Whitefield",    "road": "ITPL Road",          "date": "2024-01-15", "time": "08:30", "weather": "Clear"},
    {"area": "Koramangala",   "road": "Sony World Junction", "date": "2024-01-15", "time": "08:30", "weather": "Clear"},
    {"area": "Indiranagar",   "road": "100 Feet Road",       "date": "2024-01-15", "time": "08:30", "weather": "Clear"},
    {"area": "MG Road",       "road": "Trinity Circle",      "date": "2024-01-15", "time": "08:30", "weather": "Clear"},
    {"area": "Hebbal",        "road": "Hebbal Flyover",      "date": "2024-01-15", "time": "08:30", "weather": "Clear"},
]

CONGESTION_ALERT_THRESHOLD = 70.0


def register_deps(build_features_fn, predict_fn, recommend_fn,
                  shap_fn, classify_fn, live_state_module):
    """
    Called once from api.py after all modules are loaded.
    Passes function references to avoid import-time circular dependencies.
    """
    _deps["build_features"] = build_features_fn
    _deps["predict"] = predict_fn
    _deps["recommend"] = recommend_fn
    _deps["shap"] = shap_fn
    _deps["classify"] = classify_fn
    _deps["live_state"] = live_state_module


def _run():
    """Main daemon loop — runs every 15 seconds."""
    import datetime
    while not _stop_event.is_set():
        if not _deps:
            time.sleep(2)
            continue
        try:
            _analyze_all()
        except Exception:
            traceback.print_exc()
        time.sleep(15)


def _analyze_all():
    build_features = _deps["build_features"]
    predict_fn     = _deps["predict"]
    recommend_fn   = _deps["recommend"]
    shap_fn        = _deps["shap"]
    classify_fn    = _deps["classify"]
    ls             = _deps["live_state"]

    import datetime, pandas as pd
    now = pd.Timestamp.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M")

    overview_congestions = []
    overview_speeds = []
    overview_incidents = []
    new_alerts = []

    for loc in MONITORED:
        try:
            # Use current date/time for realism
            req_dict = {**loc, "date": date_str, "time": time_str}

            feats_array, feats_dict = build_features(req_dict)
            congestion = float(predict_fn(feats_array))

            overview_congestions.append(congestion)
            overview_speeds.append(feats_dict.get("Average Speed", 0))
            overview_incidents.append(feats_dict.get("Incident Reports", 0))

            if congestion >= CONGESTION_ALERT_THRESHOLD:
                # Inject predicted congestion into features for classifier
                feats_dict["Congestion Level"] = congestion

                scenario_result = classify_fn(
                    feats_dict,
                    area_baseline_volume=feats_dict.get("Traffic Volume", 800)
                )

                alert = {
                    "area":        loc["area"],
                    "road":        loc["road"],
                    "congestion":  round(congestion, 1),
                    "speed":       round(feats_dict.get("Average Speed", 0), 1),
                    "incidents":   int(feats_dict.get("Incident Reports", 0)),
                    "utilization": round(feats_dict.get("Road Capacity Utilization", 0), 1),
                    "scenario":    scenario_result.scenario,
                    "reasoning":   scenario_result.reasoning,
                    "drivers":     scenario_result.drivers,
                    "timestamp":   now.isoformat(),
                    "features":    feats_dict,   # stored for /live_snapshot
                }

                # Strategy recommendation (top 3)
                try:
                    recs = recommend_fn(req_dict, feats_array)
                    alert["strategies"] = recs
                except Exception as e:
                    alert["strategies"] = []
                    print(f"[auto_analysis] recommend error {loc['area']}: {e}")

                # SHAP explanation (base64 PNG) — skip if slow
                try:
                    shap_result = shap_fn(feats_array, feats_dict)
                    alert["shap_bar"] = shap_result.get("bar", "")
                except Exception as e:
                    alert["shap_bar"] = ""
                    print(f"[auto_analysis] SHAP error {loc['area']}: {e}")

                new_alerts.append(alert)

        except Exception as e:
            print(f"[auto_analysis] error processing {loc['area']}: {e}")

    # Update LIVE_STATE thread-safely via live_state module
    ls.update_state(
        overview={
            "avg_congestion": round(sum(overview_congestions) / max(len(overview_congestions), 1), 1),
            "avg_speed":      round(sum(overview_speeds) / max(len(overview_speeds), 1), 1),
            "incidents":      int(sum(overview_incidents)),
        },
        alerts=new_alerts,
    )


def start(build_features_fn, predict_fn, recommend_fn,
          shap_fn, classify_fn, live_state_module):
    register_deps(build_features_fn, predict_fn, recommend_fn,
                  shap_fn, classify_fn, live_state_module)
    t = threading.Thread(target=_run, daemon=True, name="auto-analysis")
    t.start()
    print("[auto_analysis] daemon started")
