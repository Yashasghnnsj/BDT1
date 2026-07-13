import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, date
import base64
from io import BytesIO
from PIL import Image
import folium
from streamlit_folium import st_folium

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Bengaluru Traffic AI", layout="wide")
if "nav_to" not in st.session_state:
    st.session_state["nav_to"] = None

def load_css():
    with open("assets/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
load_css()

st.sidebar.markdown("""
<div style="text-align:center;">
    <h2 style="color:#00E5FF;">\U0001F6A6 Bengaluru Traffic AI</h2>
    <p style="color:#aaa;">Digital Twin Platform</p>
</div>
""", unsafe_allow_html=True)

nav_to = st.session_state.pop("nav_to", None)
menu = st.sidebar.radio("Menu", [
    "\U0001F3E0 Overview",
    "\U0001F4CA Big Data Analytics",
    "\U0001F697 Vehicle Intelligence",
    "\U0001F4C8 Congestion Prediction",
    "\U0001F4A1 Explainability",
    "\U0001F9E0 AI Recommendations",
    "\U0001F3AF Digital Twin Simulator",
    "\U0001F5FA Route Planner",
    "\U0001F327 Weather Impact",
    "\U0001F4CB Scenario Comparison"
], index=0 if not nav_to else ["\U0001F3E0 Overview","\U0001F4CA Big Data Analytics","\U0001F697 Vehicle Intelligence","\U0001F4C8 Congestion Prediction","\U0001F4A1 Explainability","\U0001F9E0 AI Recommendations","\U0001F3AF Digital Twin Simulator","\U0001F5FA Route Planner","\U0001F327 Weather Impact","\U0001F4CB Scenario Comparison"].index(nav_to))

def call_api(endpoint, data=None, files=None):
    try:
        if files:
            resp = requests.post(f"{API_URL}/{endpoint}", files=files)
        else:
            resp = requests.post(f"{API_URL}/{endpoint}", json=data)
        if resp.status_code == 200:
            return resp.json()
        st.error(resp.text)
        return None
    except Exception as e:
        st.error(f"Error: {e}")
        return None

if menu == "\U0001F3E0 Overview":
    st.title("Bengaluru Traffic Digital Twin Platform")

    try:
        live = requests.get(f"{API_URL}/live_state", timeout=3).json()
        ov = live.get("overview", {})
        alerts = live.get("alerts", [])
        congest_val = ov.get("avg_congestion", 74)
        speed_val = ov.get("avg_speed", 28)
        inc_val = ov.get("incidents", 15)
    except:
        congest_val, speed_val, inc_val = 74, 28, 15
        alerts = []
    
    def cong_color(v):
        if v > 70: return "#FF1744"
        if v > 50: return "#FF9100"
        if v > 30: return "#FFC107"
        return "#00C853"
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="kpi-card"><h4>City Congestion Index</h4><h2 style="color:{cong_color(congest_val)};">{congest_val}%</h2></div>', unsafe_allow_html=True)
    with col2:
        spd_color = "#00C853" if speed_val > 30 else ("#FFC107" if speed_val > 15 else "#FF1744")
        st.markdown(f'<div class="kpi-card"><h4>Average Speed</h4><h2 style="color:{spd_color};">{speed_val} km/h</h2></div>', unsafe_allow_html=True)
    with col3:
        inc_color = "#00C853" if inc_val < 3 else ("#FFC107" if inc_val < 8 else "#FF1744")
        st.markdown(f'<div class="kpi-card"><h4>Active Incidents</h4><h2 style="color:{inc_color};">{inc_val}</h2></div>', unsafe_allow_html=True)
    with col4:
        st.markdown('<div class="kpi-card"><h4>Environmental Impact</h4><h2 style="color:#00C853;">68%</h2></div>', unsafe_allow_html=True)
    
    if alerts:
        acols = st.columns(min(len(alerts), 4))
        for i, a in enumerate(alerts):
            c = "#FF1744" if a.get("congestion", 0) > 70 else "#FF9100"
            with acols[i % 4]:
                scenario = a.get("scenario", "")
                st.markdown(f"""
                <div style="border:1px solid {c};border-radius:8px;padding:10px;margin-bottom:8px;">
                    <h4 style="color:{c};margin:0;">{a['area']}</h4>
                    <p style="margin:4px 0;">Congestion: <b>{a['congestion']}%</b></p>
                    <p style="margin:4px 0;font-size:12px;">{scenario}</p>
                </div>
                """, unsafe_allow_html=True)
                if st.button(f"Open in Simulator", key=f"alert_{i}"):
                    st.session_state["sim_area"] = a["area"]
                    st.session_state["sim_road"] = a.get("road", "")
                    st.session_state["sim_congestion"] = a.get("congestion", 0)
                    st.session_state["sim_features"] = a.get("features", {})
                    st.session_state["sim_live"] = True
                    st.session_state["nav_to"] = "\U0001F3AF Digital Twin Simulator"
                shap_b64 = a.get("shap_bar", "")
                if shap_b64:
                    import base64
                    st.image(base64.b64decode(shap_b64), caption="SHAP Feature Importance", use_container_width=True)
        
    main_col, side_col = st.columns([3, 1])
    
    with main_col:
        st.markdown("### Bengaluru Congestion Map")
        st.markdown("""
        **Map Legend:** &nbsp;&nbsp;
        <span style="color:#00C853;">🟢 Green (Low)</span> &nbsp;&nbsp;|&nbsp;&nbsp; 
        <span style="color:#FFC107;">🟡 Yellow (Moderate)</span> &nbsp;&nbsp;|&nbsp;&nbsp; 
        <span style="color:#FF9100;">🟠 Orange (High)</span> &nbsp;&nbsp;|&nbsp;&nbsp; 
        <span style="color:#FF1744;">🔴 Red (Severe)</span>
        """, unsafe_allow_html=True)
        
        AREA_COORDS_MAP = {
            "Whitefield":      [12.9698, 77.7500],
            "Koramangala":     [12.9279, 77.6271],
            "Indiranagar":     [12.9784, 77.6408],
            "M.G. Road":       [12.9719, 77.6067],
            "Hebbal":          [12.9980, 77.5950],
            "Electronic City": [12.8399, 77.6570],
            "Jayanagar":       [12.9308, 77.5838],
            "Yeshwanthpur":    [13.0262, 77.5504],
        }

        m = folium.Map(location=[12.9716, 77.5946], zoom_start=11, tiles="OpenStreetMap", attr="OSM")

        # Always show all 8 monitored areas as grey dots (baseline)
        for area, coords in AREA_COORDS_MAP.items():
            folium.CircleMarker(
                location=coords, radius=8,
                color="#607D8B", fill=True, fill_color="#607D8B", fill_opacity=0.4,
                popup=f"<b>{area}</b><br>No active alert"
            ).add_to(m)

        # Overlay alert dots on top with congestion-based color
        for a in alerts:
            cong = a.get("congestion", 0)
            if cong >= 80:
                dot_color = "#FF1744"   # red - severe
            elif cong >= 60:
                dot_color = "#FF9100"   # orange - high
            elif cong >= 40:
                dot_color = "#FFD600"   # yellow - moderate
            else:
                dot_color = "#00C853"   # green - low

            coords = AREA_COORDS_MAP.get(a["area"])
            if not coords:
                continue  # skip if area not in map

            folium.CircleMarker(
                location=coords,
                radius=14,
                color=dot_color,
                fill=True,
                fill_color=dot_color,
                fill_opacity=0.85,
                popup=folium.Popup(
                    f"<b>{a['area']}</b><br>"
                    f"Road: {a.get('road','—')}<br>"
                    f"Congestion: <b>{cong:.0f}%</b><br>"
                    f"Speed: {a.get('speed','—')} km/h<br>"
                    f"Incidents: {a.get('incidents', 0)}<br>"
                    f"Scenario: {a.get('scenario','—')}",
                    max_width=220
                )
            ).add_to(m)

        st_folium(m, width=900, height=350, key="overview_map")
        
        areas = ["Indiranagar", "Koramangala", "Whitefield", "MG Road", "Electronic City", "Jayanagar", "BTM Layout", "Marathahalli"]
        hours = list(range(6, 23))
        heatmap_data = [
            [30,35,40,55,75,90,85,75,65,55,50,55,65,80,90,92,85],
            [25,30,35,50,70,85,80,70,60,50,45,50,60,75,85,88,80],
            [20,25,30,45,65,80,75,65,55,45,40,45,55,70,80,85,78],
            [35,40,45,60,80,95,90,80,70,60,55,60,70,85,95,98,90],
            [28,33,38,52,72,87,82,72,62,52,47,52,62,77,87,90,82],
            [22,27,32,48,68,82,78,68,58,48,43,48,58,72,82,86,78],
            [18,23,28,42,62,78,72,62,52,42,38,42,52,68,78,82,74],
            [40,45,50,65,85,98,95,85,75,65,60,65,75,88,98,100,95]
        ]
        fig_heat = go.Figure(data=go.Heatmap(z=heatmap_data, x=hours, y=areas, colorscale="Reds"))
        fig_heat.update_layout(template="plotly_dark", height=350, xaxis_title="Hour", yaxis_title="Area")
        st.plotly_chart(fig_heat, width='stretch')
        
    with side_col:
        st.markdown("### Top Congested Areas")
        congested = [(a['area'], a['congestion']) for a in sorted(alerts, key=lambda x: x['congestion'], reverse=True)]
        if congested:
            for i, (nm, val) in enumerate(congested, 1):
                c = "🔴" if val > 70 else "🟠"
                st.markdown(f"{i}. **{nm}** {c} ({val}%)")
        else:
            st.markdown("""
            1. **Silk Board** 🔴
            2. **Whitefield** 🔴
            3. **Marathahalli** 🟠
            4. **Electronic City** 🟠
            5. **KR Puram** 🟠
            """)
        
    st.markdown("### Traffic Trend")
    df = pd.DataFrame({"Hour": range(24), "Congestion": [30,25,20,18,20,35,55,75,90,85,80,78,76,80,85,90,92,95,90,80,70,60,50,40]})
    fig = px.line(df, x="Hour", y="Congestion", markers=True, template="plotly_dark")
    st.plotly_chart(fig, width='stretch')

elif menu == "\U0001F4CA Big Data Analytics":
    st.title("Big Data Analytics")
    try:
        analytics = requests.get(f"{API_URL}/bigdata_analytics", timeout=5).json()
    except:
        analytics = {}
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Weekday Congestion Patterns")
        week = pd.DataFrame(analytics.get("weekday_congestion", []))
        if not week.empty:
            day_labels = {1:"Mon",2:"Tue",3:"Wed",4:"Thu",5:"Fri",6:"Sat",7:"Sun"}
            week["day_name"] = week["day"].map(day_labels)
            fig = px.bar(week, x="day_name", y="avg_congestion", template="plotly_dark",
                         color="avg_congestion", color_continuous_scale=["#00C853","#FFC107","#FF1744"])
            st.plotly_chart(fig, width='stretch')
    with c2:
        st.subheader("Area Congestion Comparison")
        area_data = pd.DataFrame(analytics.get("area_congestion", []))
        if not area_data.empty:
            fig = px.bar(area_data, x="area", y="avg_congestion", template="plotly_dark",
                         color="avg_congestion", color_continuous_scale=["#00C853","#FFC107","#FF1744"])
            st.plotly_chart(fig, width='stretch')
    st.subheader("Top 10 Congested Roads")
    top = pd.DataFrame(analytics.get("top_roads", []))
    if not top.empty:
        top["label"] = top["Area"] + " - " + top["Road"]
        fig = px.bar(top.head(10), x="label", y="avg_congestion", template="plotly_dark",
                     color_discrete_sequence=["#FF1744"])
        st.plotly_chart(fig, width='stretch')
    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Weather Impact on Congestion")
        weather_data = pd.DataFrame(analytics.get("weather_impact", []))
        if not weather_data.empty:
            color_map = {"Clear": "#00C853", "Overcast": "#FFC107", "Fog": "#FF9100", "Rain": "#FF1744", "Windy": "#7C4DFF"}
            fig = px.bar(weather_data, x="weather", y="avg_congestion", color="weather",
                         color_discrete_map=color_map, text="avg_congestion", template="plotly_dark")
            fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            st.plotly_chart(fig, width='stretch')
    with c4:
        st.subheader("Environmental Impact Trend")
        env = pd.DataFrame(analytics.get("env_trend", []))
        if not env.empty:
            fig = px.line(env, x="month", y="avg_env", markers=True, template="plotly_dark")
            st.plotly_chart(fig, width='stretch')
    sb = analytics.get("source_breakdown", {})
    if sb:
        st.subheader("Data Source Breakdown")
        sb1, sb2 = st.columns(2)
        with sb1:
            st.metric("CSV Replay Rows", sb.get("replay", 0))
        with sb2:
            st.metric("Synthetic Generated Rows", sb.get("synthetic", 0))
        total_src = sb.get("replay", 0) + sb.get("synthetic", 0)
        if total_src > 0:
            fig_src = go.Figure(data=[go.Pie(labels=["Replay (CSV)", "Synthetic (Monte Carlo)"],
                                              values=[sb["replay"], sb["synthetic"]],
                                              marker_colors=["#00E5FF", "#FF9100"])])
            fig_src.update_layout(template="plotly_dark", height=250)
            st.plotly_chart(fig_src, width='stretch')

    st.markdown("---")
    st.subheader("🧪 Stress Test Generator")
    col_s1, col_s2, col_s3 = st.columns(3)
    n_syn = col_s1.number_input("Samples", min_value=10, max_value=200, value=50)
    anom_rate = col_s2.slider("Anomaly Rate", 0.0, 1.0, 0.2)
    syn_hour = col_s3.number_input("Hour (0-23)", min_value=0, max_value=23, value=pd.Timestamp.now().hour)
    if st.button("⚡ Inject Synthetic Scenarios"):
        result = requests.post(f"{API_URL}/generate_synthetic",
            json={"n_samples": int(n_syn), "anomaly_rate": anom_rate, "hour": int(syn_hour)}).json()
        st.success(f"Injected {result['generated']} rows → {result['file']}")
        if result.get("anomaly_counts"):
            st.json(result["anomaly_counts"])

elif menu == "\U0001F697 Vehicle Intelligence":
    st.title("Vehicle Detection & Density (YOLO)")
    st.caption("YOLO-based vehicle detection and scenario classification from traffic images.")
    mode = st.radio("Input Mode", ["Upload Image", "CCTV Stream (Simulated)"], horizontal=True, label_visibility="collapsed")

    if mode == "Upload Image":
        uploaded = st.file_uploader("Upload Traffic Image", type=["jpg","jpeg","png"])
        if uploaded:
            col1, col2 = st.columns(2)
            with col1:
                st.image(uploaded, caption="Original Frame", use_column_width=True)
            if st.button("🔍 Analyze with YOLO"):
                with st.spinner("Running YOLOv12 object detection..."):
                    res = call_api("detect", files={"file": uploaded.getvalue()})
                    if res:
                        with col2:
                            img_bytes = bytes.fromhex(res["image"])
                            st.image(Image.open(BytesIO(img_bytes)), caption="Detected Vehicles", use_column_width=True)
                        st.markdown("---")
                        st.subheader("Vehicle Count")
                        vcols = st.columns(5)
                        icons = {"Car": "🚗", "Bike": "🏍️", "Auto": "🛺", "Bus": "🚌", "Truck": "🚛"}
                        for i, (k, v) in enumerate(res["counts"].items()):
                            with vcols[i]:
                                st.metric(f"{icons.get(k,'')} {k}", v)
                        st.markdown("---")
                        sc_col1, sc_col2, sc_col3 = st.columns(3)
                        with sc_col1:
                            st.metric("Density Score", f"{res['density_score']}/100")
                        with sc_col2:
                            severity = res['severity']
                            color = "#FF1744" if "Severe" in severity else ("#FF9100" if "High" in severity else ("#FFC107" if "Moderate" in severity else "#00C853"))
                            st.markdown(f'<div class="kpi-card"><h4>Classification</h4><h2 style="color:{color};">{severity}</h2></div>', unsafe_allow_html=True)
                        with sc_col3:
                            if st.button("🔁 Apply to Digital Twin"):
                                st.session_state["yolo_density"] = res["density_score"]
                                st.success("Density applied! Go to Digital Twin Simulator.")
                        if res.get("scenario"):
                            st.info(f"**Scenario:** {res['scenario']} — {res.get('reasoning', '')}")
                        st.markdown("> **Interpretation:** High density score indicates severe traffic congestion.")
    else:
        st.info("CCTV live stream integration requires a video source URL or RTSP feed. Configure in production.")
        junction = st.selectbox("Select Junction", ["Sony World Junction", "Silk Board", "Marathahalli Bridge"])
        if st.button("Simulate CCTV Detection"):
            rand = __import__("random")
            demo = {"Car": rand.randint(5, 25), "Bike": rand.randint(3, 18), "Auto": rand.randint(1, 8), "Bus": rand.randint(0, 4), "Truck": rand.randint(0, 3)}
            total = sum(demo.values())
            density = min(100, total * 4)
            severity = "Severe Congestion" if density > 70 else ("High Congestion" if density > 50 else "Moderate Congestion")
            st.success("CCTV simulation complete (demo mode)")
            vc = st.columns(5)
            icons = {"Car": "🚗", "Bike": "🏍️", "Auto": "🛺", "Bus": "🚌", "Truck": "🚛"}
            for i, (k, v) in enumerate(demo.items()):
                with vc[i]:
                    st.metric(f"{icons.get(k,'')} {k}", v)
            st.metric("Density Score", f"{density}/100")
            st.markdown(f'<div class="kpi-card"><h4>Classification</h4><h2 style="color:#FF1744;">{severity}</h2></div>', unsafe_allow_html=True)

elif menu == "\U0001F4C8 Congestion Prediction":
    st.title("Congestion Prediction")
    col1, col2 = st.columns(2)
    with col1:
        AREA_ROADS = {
            "Koramangala": ["Sony World Junction", "Sarjapur Road"],
            "M.G. Road": ["Trinity Circle", "Anil Kumble Circle"],
            "Indiranagar": ["100 Feet Road", "CMH Road"],
            "Whitefield": ["ITPL Main Road", "Marathahalli Bridge"],
            "Electronic City": ["Silk Board Junction", "Hosur Road"],
            "Jayanagar": ["Jayanagar 4th Block", "South End Circle"],
            "Hebbal": ["Hebbal Flyover", "Ballari Road"],
            "Yeshwanthpur": ["Yeshwanthpur Circle", "Tumkur Road"]
        }
        area = st.selectbox("Area", list(AREA_ROADS.keys()))
        road = st.selectbox("Road", AREA_ROADS[area])
        d = st.date_input("Date", date.today())
        t = st.time_input("Time", datetime.now().time())
        weather = st.selectbox("Weather", ["Clear", "Overcast", "Fog", "Rain", "Windy"])
        if st.button("Predict"):
            res = call_api("predict", {"area": area, "road": road, "date": str(d), "time": t.strftime("%H:%M"), "weather": weather})
            if res:
                st.session_state.prediction = res["congestion"]
                st.session_state.pred_area = area
                st.session_state.pred_road = road
                classify_res = call_api("classify", {"area": area, "road": road, "date": str(d), "time": t.strftime("%H:%M"), "weather": weather})
                if classify_res:
                    st.session_state.pred_scenario = classify_res.get("scenario", "")
                    st.session_state.pred_reasoning = classify_res.get("reasoning", "")
                    st.session_state.pred_drivers = classify_res.get("drivers", [])
    with col2:
        if "prediction" in st.session_state:
            val = st.session_state.prediction
            fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=val,
                delta={"reference": 50},
                title={"text": "Congestion Level (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#FF1744"},
                    "steps": [
                        {"range": [0, 30], "color": "#00C853"},
                        {"range": [30, 60], "color": "#FFC107"},
                        {"range": [60, 80], "color": "#FF9100"},
                        {"range": [80, 100], "color": "#FF1744"}
                    ]
                }
            ))
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig)
            if "pred_scenario" in st.session_state and st.session_state.pred_scenario:
                sc = st.session_state.pred_scenario
                st.info(f"**Scenario:** {sc}")
                st.caption(st.session_state.get("pred_reasoning", ""))
                drivers = st.session_state.get("pred_drivers", [])
                if drivers:
                    st.caption("Factors: " + " · ".join(drivers))
        else:
            st.info("Select an area and road, then click Predict")

elif menu == "\U0001F4A1 Explainability":
    st.title("Explainability (SHAP) -- Why Is It Congested?")
    st.caption("XAI reveals which factors are driving congestion -- helping planners target the right intervention.")
    col1, col2 = st.columns(2)
    with col1:
        AREA_ROADS_EXP = {
            "Koramangala": ["Sony World Junction", "Sarjapur Road"],
            "M.G. Road": ["Trinity Circle", "Anil Kumble Circle"],
            "Indiranagar": ["100 Feet Road", "CMH Road"],
            "Whitefield": ["ITPL Main Road", "Marathahalli Bridge"],
            "Electronic City": ["Silk Board Junction", "Hosur Road"]
        }
        area = st.selectbox("Area", list(AREA_ROADS_EXP.keys()))
        road = st.selectbox("Road", AREA_ROADS_EXP[area])
        d = st.date_input("Date", date.today())
        t = st.time_input("Time", datetime.now().time())
        weather = st.selectbox("Weather", ["Clear", "Overcast", "Fog", "Rain", "Windy"])
        if st.button("Explain Prediction"):
            res = call_api("explain", {"area": area, "road": road, "date": str(d), "time": t.strftime("%H:%M"), "weather": weather})
            if res:
                st.session_state.exp = res
                st.session_state.exp_area = area
    with col2:
        if "exp" in st.session_state:
            e = st.session_state.exp
            st.subheader("Explanation")
            st.metric("Predicted Congestion", f"{e['prediction']}%")
            st.image(base64.b64decode(e["waterfall"]), caption="Waterfall Chart")
            st.image(base64.b64decode(e["bar"]), caption="Feature Importance")

elif menu == "\U0001F9E0 AI Recommendations":
    st.title("AI Strategy Recommendations")
    st.caption("AI evaluates multiple intervention strategies and ranks them by congestion improvement.")
    col1, col2 = st.columns(2)
    with col1:
        AREA_ROADS_REC = {
            "Koramangala": ["Sony World Junction", "Sarjapur Road"],
            "M.G. Road": ["Trinity Circle", "Anil Kumble Circle"],
            "Indiranagar": ["100 Feet Road", "CMH Road"],
            "Whitefield": ["ITPL Main Road", "Marathahalli Bridge"],
            "Electronic City": ["Silk Board Junction", "Hosur Road"]
        }
        area = st.selectbox("Area", list(AREA_ROADS_REC.keys()))
        road = st.selectbox("Road", AREA_ROADS_REC[area])
        d = st.date_input("Date", date.today())
        t = st.time_input("Time", datetime.now().time())
        weather = st.selectbox("Weather", ["Clear", "Overcast", "Fog", "Rain", "Windy"])
        if st.button("Generate Recommendations"):
            res = call_api("recommend", {"context": {"area": area, "road": road, "date": str(d), "time": t.strftime("%H:%M"), "weather": weather}})
            if res:
                st.session_state.recs = res["recommendations"]
                st.session_state.rec_area = area
    with col2:
        if "recs" in st.session_state:
            recs = st.session_state.recs
            for i, rec in enumerate(recs):
                is_best = i == 0
                border = "border: 2px solid #00C853; border-radius: 8px; padding: 12px; margin-bottom: 10px;" if is_best else "border: 1px solid #333; border-radius: 8px; padding: 12px; margin-bottom: 10px;"
                badge = "<span style='background:#00C853;color:#000;padding:2px 8px;border-radius:4px;font-size:12px;'>⭐ BEST STRATEGY</span> " if is_best else f"<span style='color:#aaa;font-size:12px;'>Recommendation {i+1}</span> "
                color = "#00C853" if is_best else "#FFC107"
                st.markdown(f"""
                <div style="{border}">
                    {badge}<br/>
                    <b>{rec['strategy']}</b><br/>
                    Congestion: <span style="color:{color};"><b>{rec['congestion']}%</b></span> &nbsp;&nbsp; 
                    Improvement: <span style="color:{color};"><b>-{rec['improvement']}%</b></span>
                </div>
                """, unsafe_allow_html=True)
            best = recs[0]
            st.markdown("---")
            st.success(f"\U0001F3C6 **Deploy:** {best['strategy']} → Expected Congestion: **{best['congestion']}%** (↓ {best['improvement']}% improvement)")

elif menu == "\U0001F3AF Digital Twin Simulator":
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



    def _handle_live_mode():
        """
        Called when the simulator is launched from an Overview alert.
        Matches the live feature state to the nearest pre-computed scenario record.
        """
        area        = st.session_state.get("sim_area", "")
        road        = st.session_state.get("sim_road", "")
        live_feats  = st.session_state.get("sim_features", {})
        live_cong   = st.session_state.get("sim_congestion", 0)

        st.info(f"📡 **Live mode** — matching real-time state from **{area} / {road}** "
                f"(congestion {live_cong:.0f}%) to nearest pre-computed scenario.")

        try:
            from datetime import datetime as _dt
            _now = _dt.now()
            resp = requests.post(
                f"{API_URL}/scenario_library/match_live",
                json={"area": area, "road": road,
                      "date": _now.strftime("%Y-%m-%d"),
                      "time": _now.strftime("%H:%M"),
                      "weather": "Clear"},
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


    st.title(" Digital Twin Simulator")
    st.caption(
        "Scenarios are pre-generated using Monte Carlo simulation and pre-analyzed. "
        "Select a scenario to explore — no re-simulation needed."
    )

    # ── Mode detection ─────────────────────────────────────────────────────────
    live_mode = st.session_state.get("sim_live", False)
    if live_mode:
        st.session_state["sim_live"] = False   # consume flag
        _handle_live_mode()
    else:
        # ── Load library summary ───────────────────────────────────────────────────
        try:
            summary = requests.get(f"{API_URL}/scenario_library/summary", timeout=5).json()
        except Exception:
            st.error("Could not connect to API. Make sure uvicorn is running.")
            st.info("Also run: `python scenario_library.py` to generate the library first.")
            summary = None

        if summary is not None:
            if not summary:
                st.warning("Scenario library is empty.")
                st.code("cd backend && python scenario_library.py --samples 20")
            else:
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
                    records = []

                if not records:
                    st.warning(f"No records found for '{selected_scenario}'.")
                else:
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


elif menu == "\U0001F5FA Route Planner":
    st.title("Route Planning & Diversion Analysis")
    st.caption("Find optimal routes and estimate the impact of traffic diversion strategies.")
    rp_c1, rp_c2 = st.columns(2)
    with rp_c1:
        origin = st.text_input("Source", "Whitefield",
            help="Type any Bengaluru area or junction name")
    with rp_c2:
        dest = st.text_input("Destination", "MG Road",
            help="Type any Bengaluru area or junction name")

    if st.button("🗺 Find Routes"):
        with st.spinner("Fetching route..."):
            result = call_api("route_plan", {"origin": origin, "destination": dest})
        if result:
            st.session_state["route_result"]  = result
            st.session_state["route_origin"]  = origin
            st.session_state["route_dest"]    = dest
        else:
            st.error("Route API failed. Check that the backend is running.")

    routes       = st.session_state.get("route_result")
    origin_label = st.session_state.get("route_origin", origin)
    dest_label   = st.session_state.get("route_dest",   dest)

    if routes:
        # Warn if TomTom live routing was unavailable
        if not routes.get("tomtom_live", True):
            st.warning(
                "⚠️ TomTom routing API unavailable (check API key or quota). "
                "Distances are estimated from straight-line coordinates. "
                "Map shows a straight line between the two locations."
            )

        rc1, rc2 = st.columns(2)
        fastest  = routes.get("fastest",  {})
        shortest = routes.get("shortest", {})

        def _route_label(r):
            suffix = " *(estimated)*" if r.get("is_fallback") else ""
            return (
                f"📍 **Distance:** {r.get('distance_km', 0)} km{suffix}  \n"
                f"⏱ **Travel Time:** {r.get('time_min', 0)} min{suffix}  \n"
                f"⚠️ **Delay:** {r.get('delay_min', 0)} min"
            )

        with rc1:
            st.markdown("#### 🚗 Fastest Route")
            st.markdown(_route_label(fastest))
        with rc2:
            st.markdown("#### 📏 Shortest Route")
            st.markdown(_route_label(shortest))

        if "origin_coords" in routes and routes["origin_coords"]:
            omap = folium.Map(
                location=routes["origin_coords"], zoom_start=12,
                tiles="OpenStreetMap", attr="OSM"
            )
            folium.Marker(
                location=routes["origin_coords"],
                popup=f"📍 {origin_label}",
                icon=folium.Icon(color="green")
            ).add_to(omap)
            folium.Marker(
                location=routes["dest_coords"],
                popup=f"🏁 {dest_label}",
                icon=folium.Icon(color="red")
            ).add_to(omap)

            fastest_pts = fastest.get("points", [])
            if fastest_pts and len(fastest_pts) > 1:
                folium.PolyLine(
                    fastest_pts, color="#00E5FF", weight=4,
                    tooltip="Fastest Route"
                ).add_to(omap)
            else:
                # Straight line fallback - shown as dashed
                folium.PolyLine(
                    [routes["origin_coords"], routes["dest_coords"]],
                    color="#00E5FF", weight=3, dash_array="8",
                    tooltip="Straight-line estimate (TomTom routing unavailable)"
                ).add_to(omap)

            st_folium(omap, width=900, height=380, key="route_map")
    st.markdown("---")
    st.subheader("Diversion Impact Simulator")
    road_sel = st.selectbox("Road", ["ITPL Main Road", "100 Feet Road", "Sony World Junction", "Trinity Circle", "Silk Board Junction"])
    div_pct = st.slider("Diversion Percentage", 0, 50, 20)
    if st.button("Estimate Impact"):
        result = call_api("diversion_impact", {"road": road_sel, "diversion_pct": div_pct})
        if result:
            st.session_state["diversion_result"] = result

    impact = st.session_state.get("diversion_result")
    if impact:
        di_c1, di_c2, di_c3 = st.columns(3)
        with di_c1:
            st.metric("Current Utilization", f"{impact['current_utilization']}%")
        with di_c2:
            st.metric("After Diversion", f"{round(impact['new_utilization'], 1)}%", delta=f"-{round(impact['reduction'], 1)}%")
        with di_c3:
            st.metric("Traffic Diverted", f"{div_pct}%")

elif menu == "\U0001F327 Weather Impact":
    st.title("Weather Impact Analysis")
    st.caption("Simulate how different weather conditions affect congestion levels — useful for planning future scenarios.")
    wi_c1, wi_c2 = st.columns(2)
    with wi_c1:
        AREA_ROADS_WI = {
            "Koramangala": ["Sony World Junction", "Sarjapur Road"],
            "M.G. Road": ["Trinity Circle", "Anil Kumble Circle"],
            "Indiranagar": ["100 Feet Road", "CMH Road"],
            "Whitefield": ["ITPL Main Road", "Marathahalli Bridge"],
            "Electronic City": ["Silk Board Junction", "Hosur Road"]
        }
        area = st.selectbox("Area", list(AREA_ROADS_WI.keys()))
        road = st.selectbox("Road", AREA_ROADS_WI[area])
        d = st.date_input("Date", date.today())
        t = st.time_input("Time", datetime.now().time())
        if st.button("Analyze Weather Effects"):
            data = {"area": area, "road": road, "date": str(d), "time": t.strftime("%H:%M")}
            res = call_api("weather_impact", data)
            if res:
                st.session_state.weather_res = res
    with wi_c2:
        if "weather_res" in st.session_state:
            res = st.session_state.weather_res
            df = pd.DataFrame(res["scenarios"])
            st.subheader("Congestion by Weather Condition")
            st.table(df.rename(columns={"weather": "Weather", "congestion": "Congestion (%)"}))
    if "weather_res" in st.session_state:
        res = st.session_state.weather_res
        df = pd.DataFrame(res["scenarios"])
        fig = px.bar(df, x="weather", y="congestion", color="weather",
                     color_discrete_map={"Clear": "#00C853", "Overcast": "#78909C", "Fog": "#FF9100", "Rain": "#FF1744", "Windy": "#7C4DFF"},
                     text="congestion")
        fig.update_traces(texttemplate='%{text}%', textposition='outside')
        fig.update_layout(template="plotly_dark", showlegend=False, xaxis_title="Weather Condition", yaxis_title="Congestion (%)")
        st.plotly_chart(fig, width='stretch')
        st.info("📋 Use this analysis to proactively deploy strategies before heavy rain events to minimize impact.")

elif menu == "\U0001F4CB Scenario Comparison":
    st.title("Scenario Comparison")
    st.caption("Compare three traffic strategies side-by-side: Signal Optimization (A), Diversion (B), and Combined (C).")
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Current Conditions")
        AREA_ROADS_SC = {
            "Koramangala": ["Sony World Junction", "Sarjapur Road"],
            "M.G. Road": ["Trinity Circle", "Anil Kumble Circle"],
            "Indiranagar": ["100 Feet Road", "CMH Road"],
            "Whitefield": ["ITPL Main Road", "Marathahalli Bridge"],
            "Electronic City": ["Silk Board Junction", "Hosur Road"]
        }
        area = st.selectbox("Area", list(AREA_ROADS_SC.keys()))
        road = st.selectbox("Road", AREA_ROADS_SC[area])
        d = st.date_input("Date", date.today())
        t = st.time_input("Time", datetime.now().time())
        weather = st.selectbox("Weather", ["Clear", "Rain"])
        st.subheader("Apply Strategy")
        signal = st.slider("Green Time", 30, 120, 90)
        diversion = st.slider("Diversion %", 0, 50, 15)
        truck = st.checkbox("Truck Restriction", True)
        event = st.checkbox("Event Day")
        rain_int = st.selectbox("Rain Intensity", ["No Rain", "Light Rain", "Moderate Rain", "Heavy Rain"])
        bus = st.checkbox("Bus Priority Lane", True)
        if st.button("Compare Scenarios"):
            req = {
                "context": {"area": area, "road": road, "date": str(d), "time": t.strftime("%H:%M"), "weather": weather},
                "strategy": {
                    "signal_green_time": signal, "diversion_percent": diversion,
                    "truck_restriction": truck, "event_day": event, "rain_intensity": rain_int,
                    "bus_priority_lane": bus
                }
            }
            res = call_api("scenario_compare", req)
            if res:
                st.session_state.comp = res
    with col2:
        if "comp" in st.session_state:
            comp = st.session_state.comp
            st.subheader("Side-by-Side Comparison")
            st.markdown("""
            | Metric | Current | A: Signal Opt | B: Diversion | C: Combined |
            |--------|---------|--------------|------------|-------------|
            | **Congestion (%)** | {cc} | {ac} | {bc} | {oc} |
            | **Speed (km/h)** | {cs} | {as_} | {bs} | {os} |
            | **Emissions** | {ce} | {ae} | {be} | {oe} |
            """.format(
                cc=comp["current"]["congestion"], ac=comp["a"]["congestion"], bc=comp["b"]["congestion"], oc=comp["c"]["congestion"],
                cs=comp["current"]["speed"], as_=comp["a"]["speed"], bs=comp["b"]["speed"], os=comp["c"]["speed"],
                ce=comp["current"]["emissions"], ae=comp["a"]["emissions"], be=comp["b"]["emissions"], oe=comp["c"]["emissions"]
            ))
            best_scenario = "C: Combined Strategy"
            st.success(f"✅ **Best Option: {best_scenario}** — Achieves maximum congestion reduction with minimum tradeoffs.")
            # Bar chart comparison
            sc_df = pd.DataFrame({
                "Scenario": ["Current", "A: Signal", "B: Diversion", "C: Combined"],
                "Congestion": [comp["current"]["congestion"], comp["a"]["congestion"], comp["b"]["congestion"], comp["c"]["congestion"]]
            })
            fig_sc = px.bar(sc_df, x="Scenario", y="Congestion", color="Congestion",
                            color_continuous_scale=["green", "yellow", "orange", "red"],
                            text="Congestion", template="plotly_dark")
            fig_sc.update_traces(texttemplate='%{text}%', textposition='outside')
            fig_sc.update_layout(showlegend=False)
            st.plotly_chart(fig_sc, width='stretch')
