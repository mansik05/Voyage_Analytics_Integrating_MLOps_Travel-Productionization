
import streamlit as st

st.set_page_config(
    page_title="Gender Classification | Voyage AI",
    page_icon="👤",
    layout="wide"
)

st.title("👤 Gender Classification")
st.write("Machine learning classification module")

st.divider()

st.subheader("About this module")
st.write(
    "This module will provide a user interface for "
    "the gender classification model developed by our team."
)

st.info("The trained model will be integrated here later.")
