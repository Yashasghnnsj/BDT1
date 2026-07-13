import threading
import time
import traceback
from typing import Dict, Any, Optional

_deps: Dict[str, Any] = {}
_stop_event = threading.Event()

MONITORED = [
    {"area": "Whitefield",    "road": "ITPL Main Road"},
    {"area": "Koramangala",   "road": "Sony World Junction"},
    {"area": "Indiranagar",   "road": "100 Feet Road"},
    {"area": "M.G. Road",     "road": "Trinity Circle"},
    {"area": "Hebbal",        "road": "Hebbal Flyover"},
]

CONGESTION_ALERT_THRESHOLD = 70.0

def register_deps(build_features_fn, predict_fn, recommend_fn,
                  shap_fn, classify_fn, live_state_module):
    _deps["build_features"] = build_features_fn
    _deps["predict"] = predict_fn
    _deps["recommend"] = recommend_fn
    _deps["shap"] = shap_fn
    _deps["classify"] = classify_fn
    _deps["live_state"] = live_state_module

def _run():
    import pandas as pd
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

    import pandas as pd
    now = pd.Timestamp.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M")

    overview_congestions = []
    overview_speeds = []
    overview_incidents = []
    new_alerts = []

    for loc in MONITORED:
        try:
            req_dict = {"area": loc["area"], "road": loc["road"],
                        "date": date_str, "time": time_str, "weather": "Clear"}

            feats_array, feats_dict = build_features(req_dict)
            congestion = float(predict_fn(feats_array))

            overview_congestions.append(congestion)
            overview_speeds.append(feats_dict.get("Average Speed", 0))
            overview_incidents.append(feats_dict.get("Incident Reports", 0))

            if congestion >= CONGESTION_ALERT_THRESHOLD:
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
                    "features":    feats_dict,
                }

                try:
                    recs = recommend_fn(req_dict, feats_array)
                    alert["strategies"] = recs
                except Exception as e:
                    alert["strategies"] = []
                    print(f"[auto_analysis] recommend error {loc['area']}: {e}")

                try:
                    shap_result = shap_fn(feats_array, feats_dict)
                    if isinstance(shap_result, tuple):
                        _, bar_b64 = shap_result
                        alert["shap_bar"] = bar_b64
                    elif isinstance(shap_result, dict):
                        alert["shap_bar"] = shap_result.get("bar", "")
                    else:
                        alert["shap_bar"] = ""
                except Exception as e:
                    alert["shap_bar"] = ""
                    print(f"[auto_analysis] SHAP error {loc['area']}: {e}")

                new_alerts.append(alert)
        except Exception as e:
            print(f"[auto_analysis] error processing {loc['area']}: {e}")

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
