import os
from datetime import date

import joblib
import pandas as pd
import requests
import streamlit as st

import ui

ui.setup("Voyage AI | Flight Price", "💸")

API_URL = os.environ.get("FLIGHT_API_URL", "http://flight-api:5001")


@st.cache_data
def load_options():
    routes = pd.read_csv("data/routes.csv")
    meta = joblib.load("data/flight_meta.pkl")
    return routes, meta


routes, meta = load_options()

ui.hero(
    "💸 Flight Price Prediction",
    "Know the fare before you fly.",
    "Choose your route, flight class and agency. Your trip details are sent to the Flask "
    "prediction API, which returns the estimated price from the trained Random Forest model.",
)

st.divider()
st.subheader("📊 Dashboard Overview")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Routes", len(routes))
m2.metric("Cities", routes["from"].nunique())
m3.metric("Flight Classes", len(meta["flightTypes"]))
m4.metric("Agencies", len(meta["agencies"]))

with st.expander("📁 View Route Dataset"):
    st.dataframe(routes.rename(columns={"from": "From", "to": "To", "distance": "Distance", "time": "Time (hrs)"}),
                 use_container_width=True)

st.divider()
st.header("🔎 Find Your Fare")
st.caption("Tell us about your trip and we will estimate the price.")

with st.container(border=True):
    st.subheader("🌍 Plan Your Trip")
    c1, c2 = st.columns(2)
    origin = c1.selectbox("📍 From", sorted(routes["from"].unique()))
    destinations = sorted(routes.loc[routes["from"] == origin, "to"].unique())
    destination = c2.selectbox("🛬 To", destinations)

    route = routes[(routes["from"] == origin) & (routes["to"] == destination)].iloc[0]

    c3, c4, c5 = st.columns(3)
    flight_type = c3.selectbox("💺 Flight type", meta["flightTypes"])
    agency = c4.selectbox("🏢 Agency", meta["agencies"])
    travel_date = c5.date_input("📅 Travel date", value=date(2022, 6, 15))

    go = st.button("✨ Predict Price", use_container_width=True)

if go:
    distance = float(route["distance"])
    time_h = float(route["time"])
    payload = {
        "from": origin,
        "to": destination,
        "flightType": flight_type,
        "time": time_h,
        "distance": distance,
        "agency": agency,
        "date": travel_date.strftime("%Y-%m-%d"),
    }
    st.divider()
    st.header("✈️ Estimated Fare")
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        body = resp.json()
        if resp.ok:
            st.success("Price predicted successfully!")
            with st.container(border=True):
                st.subheader(f"✈️ {origin} → {destination}")
                st.caption(f"🏢 {agency} | 💺 {flight_type} | 📅 {travel_date.strftime('%d %b %Y')}")
                st.divider()
                a, b, c = st.columns(3)
                a.metric("💰 Predicted Price", f"{body['predicted_price']:,.2f}")
                b.metric("📏 Distance", f"{distance:,.0f}")
                c.metric("⏱️ Flight Time (hrs)", f"{time_h:g}")
                st.caption("Price is in dataset price units. Distance and time come from the route data.")
        else:
            st.error(body.get("error", "The API returned an error."))
    except requests.RequestException as exc:
        st.error(f"Could not reach the Flight API at {API_URL}: {exc}")
    with st.expander("🔧 Request sent to the API"):
        st.json(payload)

ui.footer("Smart Flight Price Prediction System")
