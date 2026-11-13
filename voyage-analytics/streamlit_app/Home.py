import os

import requests
import streamlit as st

import ui

ui.setup("Voyage AI | Home", "✈️")

API_URL = os.environ.get("FLIGHT_API_URL", "http://flight-api:5001")

ui.hero(
    "✈️ Welcome to Voyage AI",
    "Discover stays. Explore destinations. Travel smarter.",
    "One travel intelligence platform with three machine learning modules: flight price "
    "prediction, hotel recommendation and user gender classification.",
)

st.divider()
st.subheader("🧭 Modules")
c1, c2, c3 = st.columns(3)
with c1:
    with st.container(border=True):
        st.markdown("### 💸 Flight Price Prediction")
        st.write("Random Forest model served by a Flask REST API running in its own Docker container.")
with c2:
    with st.container(border=True):
        st.markdown("### 🏨 Hotel Recommendation")
        st.write("Filters by destination, stay length and budget, then ranks hotels by cosine similarity.")
with c3:
    with st.container(border=True):
        st.markdown("### 👤 Gender Classification")
        st.write("Logistic Regression pipeline that fills in missing gender values in the user data.")

st.divider()
st.subheader("🛰️ System Status")
try:
    r = requests.get(f"{API_URL}/health", timeout=3)
    if r.ok:
        st.success(f"Flight API is reachable at {API_URL}")
    else:
        st.warning(f"Flight API responded with status {r.status_code}")
except requests.RequestException:
    st.error(f"Flight API is not reachable at {API_URL}. The flight page will not work until it is up.")

st.caption("Use the sidebar to open each module.")
ui.footer("Smart Travel Intelligence Platform")
