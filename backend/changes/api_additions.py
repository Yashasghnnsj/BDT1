"""
api_additions.py
PASTE THESE INTO YOUR EXISTING api.py — do not run this file standalone.
Sections are clearly marked.
"""

# ── SECTION A: imports to add at the top of api.py ────────────────────────────
from simulator.scenario_classifier import classify_scenario
from vehicle_composition import VehicleComposition
import live_state
import auto_analysis

# ── SECTION B: on_startup event — add to your existing @app.on_event("startup")
@app.on_event("startup")
async def startup():
    # ... your existing model load, live_data.start(), etc. ...

    # Start auto-analysis daemon (Fix 2)
    # Pass function references — no circular import since we're inside api.py
    auto_analysis.start(
        build_features_fn  = _build_features_for_auto,   # see Section C
        predict_fn         = lambda arr: float(model.predict(arr)[0]),
        recommend_fn       = _recommend_for_auto,          # see Section C
        shap_fn            = _shap_for_auto,               # see Section C
        classify_fn        = classify_scenario,
        live_state_module  = live_state,
    )


# ── SECTION C: thin wrappers for auto_analysis (avoids passing raw api internals)

def _build_features_for_auto(req_dict: dict):
    """Returns (np_array, feature_dict) from a plain dict request."""
    from pydantic import BaseModel
    # Re-use your existing PredictRequest + build_features
    req = PredictRequest(**req_dict)
    arr, feat_dict = build_features(req)   # modify build_features to return dict too
    return arr, feat_dict


def _recommend_for_auto(req_dict: dict, base_array) -> list:
    req = PredictRequest(**req_dict)
    return strategy_engine.recommend_strategy(base_array[0], model, req)


def _shap_for_auto(feats_array, feats_dict: dict) -> dict:
    try:
        return shap_engine.generate_explanation(model, feats_array)
    except Exception:
        return {}


# ── SECTION D: new endpoints ───────────────────────────────────────────────────

# Fix 3 — POST /classify  (predict first, then classify with real congestion)
@app.post("/classify")
def classify_traffic(request: PredictRequest):
    feats_array, feats_dict = build_features(request)          # needs dict return
    congestion = float(model.predict(feats_array)[0])
    feats_dict["Congestion Level"] = congestion                # inject real prediction

    area_baseline = area_features.get(request.area, {}).get("Traffic Volume", 800)
    result = classify_scenario(feats_dict, area_baseline_volume=area_baseline)

    return {
        "scenario":   result.scenario,
        "confidence": result.confidence,
        "drivers":    result.drivers,
        "reasoning":  result.reasoning,
        "congestion": round(congestion, 1),
    }


# Fix 6 — GET /live_snapshot
@app.get("/live_snapshot")
def live_snapshot(area: str, road: str):
    """Returns stored feature dict from latest alert for area+road."""
    data = live_state.get_alert_features(area, road)
    if not data:
        return {"error": "No live snapshot available for this location"}
    return data


# Fix 6 — GET /live_state  (update to return enriched schema)
@app.get("/live_state")
def get_live_state():
    return live_state.get_state()


# ── SECTION E: update /detect to return scenario + reasoning (Fix 1) ──────────
# Inside your existing detect_endpoint(), AFTER you have counts_dict + density_score:

def _enrich_detect_with_scenario(counts_dict: dict, density_score: float,
                                  area: str = None) -> dict:
    """
    Call this inside detect_endpoint() to get scenario label from YOLO counts.
    Uses live cache for speed/util if area provided, else sensible defaults.
    """
    # Pull live data if area known; fall back to neutral defaults
    live = {}
    if area:
        try:
            from live_data import get_live_data
            live = get_live_data(area) or {}
        except Exception:
            pass

    comp = VehicleComposition.from_dict(counts_dict)
    feats = {
        "Traffic Volume":          comp.total,
        "Average Speed":           live.get("Average Speed", 20),
        "Travel Time Index":       live.get("Travel Time Index", 1.5),
        "Road Capacity Utilization": live.get("Road Capacity Utilization", 60),
        "Incident Reports":        live.get("Incident Reports", 0),
        "Environmental Impact":    30,
        "Congestion Level":        float(density_score),
        "Weather":                 "Clear",
    }
    result = classify_scenario(feats, vehicle_counts=counts_dict)
    return {
        "scenario":  result.scenario,
        "reasoning": result.reasoning,
        "drivers":   result.drivers,
    }

# Usage in detect_endpoint() — add these lines before return:
# scenario_info = _enrich_detect_with_scenario(counts_dict, density_score, area=req.area)
# return { ...existing fields..., **scenario_info }


# ── SECTION F: build_features must return (array, dict) not just array ─────────
# Modify your existing build_features() last line from:
#     return np.array([[...]])
# to:
#     arr = np.array([[volume, speed, tti, util, incidents, env, hour, day, month]])
#     feat_dict = {
#         "Traffic Volume": volume, "Average Speed": speed,
#         "Travel Time Index": tti, "Road Capacity Utilization": util,
#         "Incident Reports": incidents, "Environmental Impact": env,
#         "Hour": hour, "Day": day, "Month": month,
#         "Weather": weather_cat,
#     }
#     return arr, feat_dict
#
# Then update ALL existing callers of build_features():
#   feats_array, _ = build_features(req)     # when dict not needed
#   feats_array, feats_dict = build_features(req)  # when both needed
