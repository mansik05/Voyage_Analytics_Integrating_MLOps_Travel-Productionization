
import streamlit as st

st.set_page_config(
    page_title="Hotel Recommendation | Voyage AI",
    page_icon="🏨",
    layout="wide"
)

st.title("🏨 Hotel Recommendation")
st.write("Find hotels suited to your travel preferences")

st.divider()

st.subheader("Discover your stay")

destination = st.text_input(
    "Where would you like to stay?",
    placeholder="e.g. Dubai"
)

budget = st.selectbox(
    "Select your budget per night",
    ["Any budget", "Budget", "Mid-range", "Luxury"]
)

if st.button("Find Hotels"):
    if destination.strip():
        st.success(
            f"Your preferences: {destination} | Budget: {budget}"
        )
        st.info("Hotel recommendations will be connected later.")
    else:
        st.warning("Please enter a destination first.")
