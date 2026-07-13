"""
simulator_page.py
Complete Digital Twin Simulator page for app.py.

Flow:
  1. Load scenario library summary → populate category selector
  2. User selects scenario category → fetch pre-computed records
  3. User picks a specific record (by area/hour/weather) → display analysis
  4. Real-time match: if launched from Overview alert → auto-match to nearest
     pre-computed record and display without any re-simulation

NO re-simulation on click. Everything is pre-computed in scenario_library.json.
"""

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
from urllib.parse import quote

API_URL = "http://localhost:8000"
SCENARIO_COLORS = {
    "Free Flow":                              "#00C853",
    "Moderate Congestion":                    "#FFD600",
    "Severe Congestion - Volume Driven":      "#FF6D00",
    "Severe Congestion - Weather Driven":     "#2979FF",
    "Severe Congestion - Incident Driven":    "#D50000",
    "Event / Anomaly Spike":                  "#AA00FF",
}


def render_congestion_gauge(value: float, title: str = "Congestion"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title},
        gauge={
            "axis": {"range": [0, 100]},
            "bar":  {"color": "#E53935" if value > 70 else "#FFB300" if value > 40 else "#43A047"},
            "steps": [
                {"range": [0, 40],  "color": "#E8F5E9"},
                {"range": [40, 70], "color": "#FFF8E1"},
                {"range": [70, 100],"color": "#FFEBEE"},
            ],
        },
    ))
    fig.update_layout(height=250, margin=dict(t=40, b=0, l=20, r=20))
    return fig


def render_strategy_cards(strategies: list):
    if not strategies:
        st.warning("No strategies available for this scenario.")
        return
    for i, s in enumerate(strategies):
        badge = "🥇 BEST" if i == 0 else f"#{i+1}"
        improvement = s.get("improvement", 0)
        color = "#1B5E20" if i == 0 else "#37474F"
        st.markdown(
            f"""<div style="border:1px solid {color};border-radius:8px;
                padding:12px;margin-bottom:8px;background:#1E1E1E">
            <span style="color:#00E5FF;font-weight:bold">{badge}</span>
            &nbsp;&nbsp;<span style="color:white;font-size:15px">{s['strategy']}</span>
            <br><span style="color:#B0BEC5">Predicted congestion: </span>
            <span style="color:white">{s['congestion']:.1f}%</span>
            &nbsp;&nbsp;
            <span style="color:#00E5FF">▼ {improvement:.1f}% improvement</span>
            </div>""",
            unsafe_allow_html=True
        )


def render_feature_table(features: dict):
    display_keys = [
        "Traffic Volume", "Average Speed", "Travel Time Index",
        "Road Capacity Utilization", "Incident Reports", "Environmental Impact",
        "Hour", "Day", "Month", "Weather",
    ]
    rows = {k: features.get(k, "—") for k in display_keys if k in features}
    df = pd.DataFrame(rows.items(), columns=["Feature", "Value"])
    st.dataframe(df, use_container_width=True, hide_index=True)


def render_record(record: dict, label: str = ""):
    """Renders a single pre-computed scenario record — the core display block."""
    scenario  = record.get("scenario", "—")
    color     = SCENARIO_COLORS.get(scenario, "#888")

    st.markdown(
        f'<div style="border-left:4px solid {color};padding-left:12px;margin-bottom:8px">'
        f'<span style="color:{color};font-size:18px;font-weight:bold">{scenario}</span>'
        f'{"  —  " + label if label else ""}</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Congestion",   f"{record.get('congestion', 0):.1f}%")
    col2.metric("Area",         record.get("area", "—"))
    col3.metric("Hour",         f"{record.get('hour', '—')}:00")
    col4.metric("Weather",      record.get("weather", "—"))

    st.plotly_chart(
        render_congestion_gauge(record.get("congestion", 0), "Current Congestion"),
        use_container_width=True
    )

    st.markdown(f"**Why this scenario?**  {record.get('reasoning', '—')}")
    if record.get("drivers"):
        st.caption("Contributing factors: " + " · ".join(record["drivers"]))

    st.subheader("📋 Traffic Features")
    render_feature_table(record.get("features", {}))

    st.subheader("💡 Recommended Strategies")
    render_strategy_cards(record.get("strategies", []))


def page_simulator():
    st.title("🧪 Digital Twin Simulator")
    st.caption(
        "Scenarios are pre-generated using Monte Carlo simulation and pre-analyzed. "
        "Select a scenario to explore — no re-simulation needed."
    )

    # ── Mode detection ─────────────────────────────────────────────────────────
    live_mode = st.session_state.get("sim_live", False)
    if live_mode:
        st.session_state["sim_live"] = False   # consume flag
        _handle_live_mode()
        return

    # ── Load library summary ───────────────────────────────────────────────────
    try:
        summary = requests.get(f"{API_URL}/scenario_library/summary", timeout=5).json()
    except Exception:
        st.error("Could not connect to API. Make sure uvicorn is running.")
        st.info("Also run: `python scenario_library.py` to generate the library first.")
        return

    if not summary:
        st.warning("Scenario library is empty.")
        st.code("cd backend && python scenario_library.py --samples 20")
        return

    # ── Scenario category selector ─────────────────────────────────────────────
    st.subheader("1️⃣  Select a Traffic Scenario")

    scenario_options = list(summary.keys())
    cols = st.columns(3)
    for i, sc in enumerate(scenario_options):
        stats = summary[sc]
        color = SCENARIO_COLORS.get(sc, "#888")
        with cols[i % 3]:
            st.markdown(
                f'<div style="border:1px solid {color};border-radius:6px;'
                f'padding:10px;margin-bottom:8px;cursor:pointer">'
                f'<span style="color:{color};font-weight:bold">{sc}</span><br>'
                f'<span style="color:#90CAF9">{stats["count"]} scenarios</span> · '
                f'<span style="color:#EF9A9A">avg {stats["avg_congestion"]}% congestion</span>'
                f'</div>',
                unsafe_allow_html=True
            )

    selected_scenario = st.selectbox(
        "Choose scenario category",
        scenario_options,
        format_func=lambda s: f"{s}  ({summary[s]['count']} scenarios, avg {summary[s]['avg_congestion']}%)"
    )

    # ── Fetch records for selected scenario ────────────────────────────────────
    try:
        resp = requests.get(
            f"{API_URL}/scenario_library/{quote(selected_scenario)}",
            timeout=5
        ).json()
        records = resp.get("records", [])
    except Exception as e:
        st.error(f"Failed to fetch scenarios: {e}")
        return

    if not records:
        st.warning(f"No records found for '{selected_scenario}'.")
        return

    # ── Record picker ──────────────────────────────────────────────────────────
    st.subheader("2️⃣  Pick a Specific Instance")

    # Build display labels for the dropdown
    def record_label(r):
        return (
            f"{r['area']}  |  {r['hour']:02d}:00  |  "
            f"{r['weather']}  |  {r['congestion']:.0f}% congestion"
        )

    col_left, col_right = st.columns([2, 1])
    with col_left:
        selected_idx = st.selectbox(
            "Select scenario instance",
            range(len(records)),
            format_func=lambda i: record_label(records[i])
        )
    with col_right:
        st.metric("Total instances", len(records))
        if records[selected_idx].get("is_synthetic"):
            st.caption("🔬 Synthetic (Monte Carlo)")
            if records[selected_idx].get("anomaly_type"):
                st.caption(f"⚠️ Anomaly: {records[selected_idx]['anomaly_type']}")

    selected_record = records[selected_idx]

    st.divider()

    # ── Render pre-computed analysis ───────────────────────────────────────────
    st.subheader("3️⃣  Analysis")
    render_record(selected_record)

    # ── Compare across instances ───────────────────────────────────────────────
    if len(records) > 1:
        with st.expander("📊 Compare all instances in this scenario"):
            df_compare = pd.DataFrame([{
                "Instance":    record_label(r),
                "Congestion":  r["congestion"],
                "Area":        r["area"],
                "Hour":        r["hour"],
                "Weather":     r["weather"],
                "Best Strategy": r["strategies"][0]["strategy"] if r.get("strategies") else "—",
                "Best Improvement": r["strategies"][0]["improvement"] if r.get("strategies") else 0,
            } for r in records])
            st.dataframe(df_compare, use_container_width=True, hide_index=True)

            fig = go.Figure(go.Bar(
                x=df_compare["Instance"].apply(lambda x: x[:40] + "..."),
                y=df_compare["Congestion"],
                marker_color=[
                    SCENARIO_COLORS.get(selected_scenario, "#888")
                ] * len(df_compare)
            ))
            fig.update_layout(
                title="Congestion across instances",
                xaxis_title="Instance", yaxis_title="Congestion %",
                height=300, paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
                font_color="white"
            )
            st.plotly_chart(fig, use_container_width=True)


def _handle_live_mode():
    """
    Called when the simulator is launched from an Overview alert.
    Matches the live feature state to the nearest pre-computed scenario record.
    """
    area        = st.session_state.get("sim_area", "")
    road        = st.session_state.get("sim_road", "")
    live_feats  = st.session_state.get("sim_feats", {})
    live_cong   = st.session_state.get("sim_congestion", 0)

    st.info(f"📡 **Live mode** — matching real-time state from **{area} / {road}** "
            f"(congestion {live_cong:.0f}%) to nearest pre-computed scenario.")

    try:
        resp = requests.post(
            f"{API_URL}/scenario_library/match_live",
            json={"area": area, "road": road,
                  "date": "2024-01-15", "time": "08:30", "weather": "Clear"},
            timeout=10
        ).json()
    except Exception as e:
        st.error(f"Match failed: {e}")
        return

    if "error" in resp:
        st.error(resp["error"])
        return

    matched = resp.get("matched_record", {})
    live_congestion = resp.get("live_congestion", live_cong)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**🔴 Live State**")
        st.metric("Live Congestion", f"{live_congestion:.1f}%")
        render_feature_table(resp.get("live_features", live_feats))

    with col2:
        st.markdown("**📁 Matched Scenario**")
        st.caption(resp.get("distance_note", ""))
        render_record(matched)

    if st.button("🔄 Browse all scenarios"):
        st.session_state["sim_live"] = False
        st.rerun()
