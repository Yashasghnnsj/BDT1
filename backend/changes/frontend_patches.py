"""
frontend_patches.py
PASTE THESE BLOCKS into the relevant sections of frontend/app.py.
Each block is labelled with the page it belongs to.
"""

# ══════════════════════════════════════════════════════
# FIX 4 — Vehicle Intelligence page (CCTV mode toggle)
# Replaces your existing st.file_uploader block
# ══════════════════════════════════════════════════════

def page_vehicle_intelligence():
    st.title("🚦 Vehicle Intelligence")

    mode = st.radio(
        "Data Source Mode",
        ["📁 Upload Image (Manual)", "🎥 CCTV Stream (Simulated)"],
        horizontal=True,
        help="In production, CCTV Stream mode ingests frames from live traffic cameras automatically."
    )

    if mode == "📁 Upload Image (Manual)":
        uploaded_file = st.file_uploader("Upload a traffic image", type=["jpg","jpeg","png"])
        if uploaded_file:
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "image/jpeg")}
            resp = requests.post(f"{API_URL}/detect", files=files).json()
            _render_detection_result(resp)

    else:
        st.info(
            "**Production mode:** CCTV frames would be ingested automatically "
            "from live cameras at monitored junctions (Whitefield, Koramangala, etc.) "
            "and sent to the YOLO detector every 30 seconds.\n\n"
            "**Demo mode:** Using a pre-captured sample frame from the replay stream."
        )
        col1, col2 = st.columns([1, 3])
        with col1:
            area = st.selectbox("Junction", ["Whitefield", "Koramangala", "Indiranagar", "MG Road", "Hebbal"])
        with col2:
            st.write("")  # spacer

        if st.button("🎬 Simulate CCTV Frame"):
            # Load a sample image from your assets folder
            sample_path = "frontend/assets/sample_traffic.jpg"
            import os
            if os.path.exists(sample_path):
                with open(sample_path, "rb") as f:
                    files = {"file": ("sample.jpg", f.read(), "image/jpeg")}
                resp = requests.post(f"{API_URL}/detect", files=files).json()
                st.caption(f"📍 Junction: {area}  |  🕐 {pd.Timestamp.now().strftime('%H:%M:%S')}")
                _render_detection_result(resp)
            else:
                st.warning("Sample image not found at frontend/assets/sample_traffic.jpg — "
                           "add any traffic image there to enable demo mode.")


def _render_detection_result(resp: dict):
    """Shared renderer for both manual and CCTV modes."""
    col1, col2 = st.columns(2)
    with col1:
        if "image" in resp:
            import base64
            st.image(base64.b64decode(resp["image"]), caption="Annotated Frame")

    with col2:
        counts = resp.get("counts", {})
        for vtype, count in counts.items():
            st.metric(vtype, count)
        st.metric("Density Score", f"{resp.get('density_score', 0):.0f}/100")
        st.metric("Severity", resp.get("severity", "—"))

    # Show scenario classification from YOLO (Fix 1 result)
    if "scenario" in resp:
        st.info(f"**Detected Scenario:** {resp['scenario']}")
        st.caption(resp.get("reasoning", ""))


# ══════════════════════════════════════════════════════
# FIX 6A — Overview page: alert cards with "Load in Simulator" button
# Add this inside your existing Overview page alert rendering loop
# ══════════════════════════════════════════════════════

def render_alerts(alerts: list):
    if not alerts:
        st.success("No active congestion alerts.")
        return

    st.subheader("🚨 Active Alerts")
    for alert in alerts:
        color = "🔴" if alert["congestion"] > 85 else "🟠"
        with st.expander(f"{color} {alert['area']} — {alert['road']}  |  {alert['congestion']:.0f}%"):
            col1, col2, col3 = st.columns(3)
            col1.metric("Congestion", f"{alert['congestion']:.1f}%")
            col2.metric("Speed",      f"{alert['speed']:.1f} km/h")
            col3.metric("Incidents",  alert["incidents"])

            st.info(f"**Scenario:** {alert.get('scenario','—')}")
            st.caption(alert.get("reasoning", ""))

            # Top recommendation if available
            strategies = alert.get("strategies", [])
            if strategies:
                best = strategies[0]
                st.success(
                    f"**Recommended:** {best.get('strategy','—')}  "
                    f"→ reduces congestion by **{best.get('improvement',0):.1f}%**"
                )

            # Fix 6 — Load this alert's live state into simulator
            btn_key = f"sim_{alert['area']}_{alert['road']}".replace(" ","_")
            if st.button("📊 Open in Simulator", key=btn_key):
                st.session_state["sim_area"]   = alert["area"]
                st.session_state["sim_road"]   = alert["road"]
                st.session_state["sim_live"]   = True
                # Store features directly so simulator doesn't need another API call
                st.session_state["sim_feats"]  = alert.get("features", {})
                st.session_state["sim_congestion"] = alert["congestion"]
                # Navigate: works for both sidebar-nav and multipage
                st.session_state["active_page"] = "Digital Twin Simulator"
                st.rerun()


# ══════════════════════════════════════════════════════
# FIX 6B — Digital Twin Simulator page: detect live session and pre-fill sliders
# Add this block at the TOP of your simulator page render function,
# BEFORE the area/road selectboxes
# ══════════════════════════════════════════════════════

def page_simulator():
    st.title("🧪 Digital Twin Simulator")

    # Check for live session launched from Overview alert
    live_loaded = False
    if st.session_state.get("sim_live"):
        feats = st.session_state.get("sim_feats", {})
        if feats:
            st.success(
                f"📡 Loaded live state from **{st.session_state['sim_area']}** "
                f"— {st.session_state['sim_road']} "
                f"(congestion {st.session_state.get('sim_congestion',0):.0f}%)"
            )
            # Pre-fill session_state values that sliders will read
            st.session_state["_vol"]  = feats.get("Traffic Volume", 800)
            st.session_state["_spd"]  = feats.get("Average Speed", 25)
            st.session_state["_util"] = feats.get("Road Capacity Utilization", 60)
            live_loaded = True
        st.session_state["sim_live"] = False   # consume flag

    # Area / road selectors (default to live values if loaded)
    default_area = st.session_state.get("sim_area", "Koramangala")
    default_road = st.session_state.get("sim_road", "Sony World Junction")

    area = st.selectbox("Area", AREAS, index=AREAS.index(default_area) if default_area in AREAS else 0)
    road = st.selectbox("Road", ROADS.get(area, []), index=0)

    # Scenario selector (populated from /scenario_distribution)
    scenario_counts = requests.get(f"{API_URL}/scenario_distribution").json() if not live_loaded else {}
    active_scenarios = [s for s, c in scenario_counts.items() if c > 0] or list(scenario_counts.keys())
    if active_scenarios:
        selected_scenario = st.selectbox("Or load a scenario archetype", ["— use live state —"] + active_scenarios)
        if selected_scenario != "— use live state —":
            if st.button("Load Archetype"):
                arch = requests.post(f"{API_URL}/scenario_archetype", json=selected_scenario).json()
                st.session_state["_vol"]  = arch.get("archetype", {}).get("Traffic Volume", 800)
                st.session_state["_util"] = arch.get("archetype", {}).get("Road Capacity Utilization", 60)

    # Sliders (read pre-filled session_state or show defaults)
    st.subheader("Adjust Strategy Parameters")
    green_time      = st.slider("Signal Green Time (s)", 30, 120, 60)
    diversion_pct   = st.slider("Diversion %", 0, 50, 0)
    truck_restrict  = st.checkbox("Truck Restriction")
    bus_priority    = st.checkbox("Bus Priority Lane")
    rain_intensity  = st.selectbox("Rain Intensity", ["No Rain","Light Rain","Moderate Rain","Heavy Rain"])
    event_day       = st.checkbox("Event Day")

    if st.button("▶ Run Simulation"):
        payload = {
            "context": {"area": area, "road": road,
                        "date": "2024-01-15", "time": "08:30", "weather": "Clear"},
            "signal_green_time": green_time,
            "diversion_percent": diversion_pct,
            "truck_restriction": truck_restrict,
            "bus_priority_lane": bus_priority,
            "rain_intensity":    rain_intensity,
            "event_day":         event_day,
        }
        result = requests.post(f"{API_URL}/simulate", json=payload).json()
        col1, col2, col3 = st.columns(3)
        col1.metric("Current Congestion", f"{result['current_congestion']:.1f}%")
        col2.metric("After Strategy",     f"{result['simulated_congestion']:.1f}%")
        col3.metric("Improvement",        f"{result['improvement']:.1f}%",
                    delta=f"-{result['improvement']:.1f}%")


# ══════════════════════════════════════════════════════
# FIX 5 — Big Data Analytics page: show source breakdown
# Add this block inside your existing Big Data Analytics page render
# ══════════════════════════════════════════════════════

def render_source_breakdown(analytics: dict):
    breakdown = analytics.get("source_breakdown", {})
    if not breakdown:
        return
    real    = breakdown.get("real", 0)
    synth   = breakdown.get("synthetic", 0)
    anomaly = breakdown.get("anomaly_counts", {})
    total   = real + synth

    st.caption(
        f"📊 **Data window ({analytics.get('window_hours',2)}h):** "
        f"{total} rows — {real} replay + {synth} synthetic"
        + (f" ({', '.join(f'{v} {k}' for k,v in anomaly.items())} anomalies injected)" if anomaly else "")
    )
