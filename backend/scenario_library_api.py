"""
scenario_library_api.py
PASTE THESE ENDPOINTS into api.py.
Also paste the startup line into your @app.on_event("startup").

These endpoints serve the pre-generated scenario library so the
frontend never needs to re-simulate — it just selects and displays.
"""

# ── IMPORTS (add to top of api.py) ────────────────────────────────────────────
from scenario_library import load_library, find_nearest, LIBRARY_PATH

# In-memory cache — loaded once at startup
_SCENARIO_LIBRARY: dict = {}


# ── STARTUP (add inside your existing @app.on_event("startup")) ───────────────
# global _SCENARIO_LIBRARY
# _SCENARIO_LIBRARY = load_library(LIBRARY_PATH)
# print(f"[api] scenario library loaded: {len(_SCENARIO_LIBRARY.get('scenarios',[]))} records")


# ── ENDPOINTS ─────────────────────────────────────────────────────────────────

@app.get("/scenario_library/summary")
def scenario_library_summary():
    """
    Returns per-category stats: count, avg_congestion, weather mix.
    Used by the simulator dropdown to show how many records exist per category.
    """
    return _SCENARIO_LIBRARY.get("summary", {})


@app.get("/scenario_library/{scenario_name}")
def scenario_library_get(scenario_name: str, limit: int = 20):
    """
    Returns up to `limit` pre-computed records for a given scenario category.
    scenario_name should be URL-encoded, e.g. 'Moderate%20Congestion'
    Each record contains: features, congestion, drivers, reasoning, strategies (pre-computed top-3).
    Frontend displays this directly — no simulation step needed.
    """
    all_records = _SCENARIO_LIBRARY.get("scenarios", [])
    matched = [r for r in all_records if r["scenario"] == scenario_name]
    return {
        "scenario": scenario_name,
        "count":    len(matched),
        "records":  matched[:limit],
    }


@app.get("/scenario_library")
def scenario_library_all():
    """Returns all records. Used for initial load on simulator page."""
    return _SCENARIO_LIBRARY


class LiveMatchRequest(BaseModel):
    area:                    str
    road:                    str
    date:                    str = "2024-01-15"
    time:                    str = "08:30"
    weather:                 str = "Clear"


@app.post("/scenario_library/match_live")
def match_live_to_library(req: LiveMatchRequest):
    """
    Takes a live/real-time feature snapshot, finds the nearest pre-computed
    scenario record by L2 distance on feature space.
    Called by auto_analysis when real-time data arrives — no re-simulation.
    Returns the matched record with its pre-computed strategies and reasoning.
    """
    feats_array, feats_dict = build_features(req)
    congestion = float(model.predict(feats_array)[0])
    feats_dict["Congestion Level"] = congestion

    all_records = _SCENARIO_LIBRARY.get("scenarios", [])
    matched = find_nearest(feats_dict, all_records)

    if not matched:
        return {"error": "Scenario library is empty. Run scenario_library.py first."}

    return {
        "live_congestion":  round(congestion, 1),
        "live_features":    feats_dict,
        "matched_scenario": matched["scenario"],
        "matched_record":   matched,
        "distance_note":    "Nearest pre-computed scenario by feature similarity",
    }


@app.post("/scenario_library/reload")
def reload_library():
    """Hot-reload the library from disk without restarting the server."""
    global _SCENARIO_LIBRARY
    _SCENARIO_LIBRARY = load_library(LIBRARY_PATH)
    count = len(_SCENARIO_LIBRARY.get("scenarios", []))
    return {"status": "reloaded", "records": count}
