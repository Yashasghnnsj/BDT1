"""
live_state.py
Thread-safe LIVE_STATE store. Written to by auto_analysis.py daemon,
read by GET /live_state endpoint in api.py.
"""
import threading
from typing import Dict, Any, List

_state_lock = threading.Lock()

LIVE_STATE: Dict[str, Any] = {
    "overview": {
        "avg_congestion": 0.0,
        "avg_speed":      0.0,
        "incidents":      0,
    },
    # Each alert dict schema:
    # { area, road, congestion, speed, incidents, utilization,
    #   scenario, reasoning, drivers, timestamp,
    #   features (dict), strategies (list), shap_bar (base64 str) }
    "alerts": [],
}


def update_state(overview: Dict, alerts: List[Dict]):
    """Called by auto_analysis._analyze_all() every cycle."""
    with _state_lock:
        LIVE_STATE["overview"] = overview
        LIVE_STATE["alerts"]   = alerts


def get_state() -> Dict:
    with _state_lock:
        return dict(LIVE_STATE)


def get_alert_features(area: str, road: str) -> Dict:
    """Used by /live_snapshot endpoint to retrieve stored feature dict."""
    with _state_lock:
        for alert in reversed(LIVE_STATE["alerts"]):
            if alert["area"] == area and alert["road"] == road:
                return {
                    "features":   alert.get("features", {}),
                    "congestion": alert.get("congestion", 0),
                    "scenario":   alert.get("scenario", ""),
                    "reasoning":  alert.get("reasoning", ""),
                    "strategies": alert.get("strategies", []),
                }
    return {}
