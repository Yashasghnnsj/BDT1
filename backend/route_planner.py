import math
import requests
import config

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OSRM_URL      = "http://router.project-osrm.org/route/v1/driving/{coords}"

# Hardcoded fallback coordinates for known Bengaluru locations.
# Used when geocoding fails OR returns a non-India result.
BENGALURU_COORDS = {
    "whitefield":       (12.9698, 77.7500),
    "koramangala":      (12.9279, 77.6271),
    "indiranagar":      (12.9784, 77.6408),
    "mg road":          (12.9719, 77.6067),
    "m.g. road":        (12.9719, 77.6067),
    "hebbal":           (12.9980, 77.5950),
    "electronic city":  (12.8399, 77.6570),
    "jayanagar":        (12.9308, 77.5838),
    "yeshwanthpur":     (13.0262, 77.5504),
    "silk board":       (12.9172, 77.6233),
    "marathahalli":     (12.9591, 77.6974),
    "btm layout":       (12.9166, 77.6101),
    "hsr layout":       (12.9116, 77.6389),
    "jp nagar":         (12.9063, 77.5857),
    "rajajinagar":      (12.9922, 77.5560),
    "malleswaram":      (13.0035, 77.5673),
    "yelahanka":        (13.1007, 77.5963),
    "bannerghatta":     (12.8636, 77.5975),
    "sarjapur":         (12.9102, 77.6870),
    "itpl":             (12.9698, 77.7500),
    "bellandur":        (12.9260, 77.6762),
}


def _is_india(lat, lon):
    """Rough bounding box check — rejects geocode results outside India."""
    return 6.0 <= lat <= 37.0 and 68.0 <= lon <= 97.5


def geocode(query):
    """
    Uses OpenStreetMap Nominatim (free, no API key).
    Appends ', Bengaluru, India' to improve accuracy and validates India bounds.
    Falls back to BENGALURU_COORDS lookup on failure or out-of-India result.
    """
    key = query.strip().lower()
    # Check hardcoded table first for known areas
    if key in BENGALURU_COORDS:
        return BENGALURU_COORDS[key]

    enriched = query.strip()
    if "bengaluru" not in enriched.lower() and "bangalore" not in enriched.lower():
        enriched = enriched + ", Bengaluru, India"

    try:
        resp = requests.get(
            NOMINATIM_URL,
            params={"q": enriched, "format": "json", "limit": 1},
            headers={"User-Agent": "BengaluruTrafficAI/1.0"},
            timeout=10,
        )
        if resp.status_code == 200 and resp.json():
            r = resp.json()[0]
            lat, lon = float(r["lat"]), float(r["lon"])
            if _is_india(lat, lon):
                return lat, lon
    except Exception:
        pass

    # Partial match against known areas
    for known_key, coords in BENGALURU_COORDS.items():
        if known_key in key or key in known_key:
            return coords

    # Default to Bengaluru city center
    return (12.9716, 77.5946)


def _fetch_osrm(olat, olon, dlat, dlon, route_type="driving"):
    """Fetch a real road-following route from the public OSRM demo server."""
    coords = f"{olon},{olat};{dlon},{dlat}"   # OSRM uses lon,lat order
    try:
        resp = requests.get(
            OSRM_URL.format(coords=coords),
            params={"overview": "full", "geometries": "geojson", "steps": "false"},
            timeout=15,
        )
        if resp.status_code == 200:
            data = resp.json()
            routes = data.get("routes", [])
            if not routes:
                return None
            route = routes[0]
            coords_list = route["geometry"]["coordinates"]
            points = [[lat, lon] for lon, lat in coords_list]   # flip to lat,lon for folium
            return {
                "distance_km": round(route["distance"] / 1000, 2),
                "time_min":    round(route["duration"] / 60, 1),
                "delay_min":   0,   # OSRM does not provide live traffic delay
                "points":      points,
            }
    except Exception:
        pass
    return None


def _straight_line_km(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlon/2)**2
    return round(R * 2 * math.asin(math.sqrt(a)), 2)


def plan_route(origin_text, dest_text):
    olat, olon = geocode(origin_text)
    dlat, dlon = geocode(dest_text)

    # OSRM returns a single optimal route; use it for both "fastest" and "shortest"
    route = _fetch_osrm(olat, olon, dlat, dlon)
    osrm_ok = route is not None

    sl_km = _straight_line_km(olat, olon, dlat, dlon)
    fallback_time = round((sl_km / 25) * 60, 1)   # assume 25 km/h avg in Bengaluru
    fallback = {"distance_km": sl_km, "time_min": fallback_time,
                "delay_min": 0, "points": [], "is_fallback": True}

    return {
        "fastest":       route or fallback,
        "shortest":      route or fallback,
        "origin_coords": [olat, olon],
        "dest_coords":   [dlat, dlon],
        "tomtom_live":   osrm_ok,   # kept key name for frontend compatibility
    }


def diversion_impact(road_name, diversion_pct):
    current_util = 85
    new_util = max(10, current_util * (1 - diversion_pct / 100))
    return {
        "current_utilization": current_util,
        "new_utilization":     round(new_util, 1),
        "reduction":           round(current_util - new_util, 1),
    }
