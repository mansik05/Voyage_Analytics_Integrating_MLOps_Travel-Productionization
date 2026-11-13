import joblib
import pandas as pd
import streamlit as st

import ui

ui.setup("Voyage AI | Gender Classifier", "👤")


@st.cache_resource
def load_model():
    return joblib.load("models/gender_predictor.joblib"), joblib.load("data/gender_meta.pkl")


model, meta = load_model()

ui.hero(
    "👤 Gender Classification",
    "Complete your user data intelligently.",
    "A Logistic Regression pipeline that predicts gender from a user's first name, company and "
    "age. In the Voyage AI pipeline it is used to fill in missing gender values.",
)

st.divider()
st.subheader("📊 Dashboard Overview")
m1, m2, m3 = st.columns(3)
m1.metric("Model", "Logistic Regression")
m2.metric("Hold-out Accuracy", f"{meta['accuracy'] * 100:.1f}%")
m3.metric("Companies", len(meta["companies"]))

st.divider()
st.header("🔎 Predict Gender")
st.caption("Enter a user's details and the model will estimate the label.")

with st.container(border=True):
    st.subheader("🧾 User Details")
    c1, c2, c3 = st.columns(3)
    name = c1.text_input("🪪 Full name", value="Roy Braun")
    company = c2.selectbox("🏢 Company", meta["companies"])
    age = c3.number_input("🎂 Age", min_value=18, max_value=100, value=30)
    go = st.button("✨ Predict", use_container_width=True)

if go:
    first = name.strip().split()[0].lower() if name.strip() else ""
    st.divider()
    if not first:
        st.warning("Please enter a name.")
    else:
        row = pd.DataFrame([{"first_name": first, "company": company, "age": age}])
        p_male = float(model.predict_proba(row)[0][1])
        label = "male" if p_male >= 0.5 else "female"
        conf = max(p_male, 1 - p_male)
        st.header("🤖 Prediction")
        st.success("Prediction completed!")
        with st.container(border=True):
            st.subheader(f"👤 {name.strip()}")
            st.caption(f"🏢 {company} | 🎂 {age} years")
            st.divider()
            a, b, c = st.columns(3)
            a.metric("🏷️ Predicted Label", label)
            b.metric("📈 Confidence", f"{conf * 100:.1f}%")
            c.metric("♂️ Probability (male)", f"{p_male * 100:.1f}%")

st.info(
    "This is a statistical guess based on first names, built for filling gaps in data. "
    "It should not be used to make decisions about real people."
)

ui.footer("Smart User Data Completion System")
