import requests
import time
import threading
import config

LIVE_CACHE = {}
_cache_lock = threading.Lock()
_last_poll = 0
CACHE_TTL = 120

def _fetch_flow(area):
    point = config.AREA_COORDS.get(area)
    if not point:
        return None, None, None
    url = f"https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json?key={config.TOMTOM_API_KEY}&point={point}"
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            fsd = data.get("flowSegmentData", {})
            speed = fsd.get("currentSpeed")
            ffs = fsd.get("freeFlowSpeed", speed or 50)
            tti = round(ffs / max(speed, 1), 2) if speed else 1.0
            util = max(0, min(100, round((1 - speed / max(ffs, 1)) * 100))) if speed else 50
            return speed, tti, util
    except:
        pass
    return None, None, None

def _fetch_incidents(area):
    bbox = config.AREA_BBOXES.get(area)
    if not bbox:
        return 0
    url = f"https://api.tomtom.com/traffic/services/5/incidentDetails?key={config.TOMTOM_API_KEY}&bbox={bbox}&language=en-GB"
    try:
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            return len(data.get("incidents", []))
    except:
        pass
    return 0

def poll_tomtom():
    global _last_poll
    while True:
        new_cache = {}
        for area in config.AREA_COORDS:
            speed, tti, util = _fetch_flow(area)
            incidents = _fetch_incidents(area)
            new_cache[area] = {
                "Average Speed": speed or 25,
                "Travel Time Index": tti or 1.8,
                "Road Capacity Utilization": util or 75,
                "Incident Reports": incidents,
                "timestamp": time.time()
            }
        with _cache_lock:
            LIVE_CACHE.clear()
            LIVE_CACHE.update(new_cache)
            _last_poll = time.time()
        time.sleep(120)

def start_background_poller():
    thread = threading.Thread(target=poll_tomtom, daemon=True)
    thread.start()

def get_live_data(area):
    with _cache_lock:
        entry = LIVE_CACHE.get(area)
        if entry and (time.time() - entry["timestamp"]) < CACHE_TTL:
            return entry
    return None
