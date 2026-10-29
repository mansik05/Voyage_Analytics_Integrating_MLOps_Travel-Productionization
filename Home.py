
import streamlit as st

st.set_page_config(
    page_title="Voyage AI | Travel Intelligence",
    page_icon="✈️",
    layout="wide"
)

# ---------- CUSTOM STYLING ----------
st.markdown("""
<style>
    .stApp {
        background-color: #F4F7FC;
    }

    [data-testid="stSidebar"] {
        background-color: #10233F;
    }

    [data-testid="stSidebar"] * {
        color: white;
    }

    .hero {
        background: linear-gradient(120deg, #10233F, #176B87);
        padding: 42px 35px;
        border-radius: 18px;
        color: white;
        margin-bottom: 28px;
    }

    .hero h1 {
        color: white;
        font-size: 38px;
        margin-bottom: 12px;
    }

    .hero p {
        color: #E5F3FF;
        font-size: 17px;
    }

    .module-card {
        background: white;
        padding: 24px;
        border-radius: 16px;
        border: 1px solid #E0E8F2;
        min-height: 220px;
        box-shadow: 0 4px 14px rgba(16, 35, 63, 0.06);
    }

    .module-icon {
        font-size: 34px;
    }

    .module-card h3 {
        color: #10233F;
        font-size: 20px;
    }

    .module-card p {
        color: #52647A;
        font-size: 14px;
    }

    .section-title {
        color: #10233F;
        font-size: 25px;
        font-weight: 700;
        margin-bottom: 6px;
    }
</style>
""", unsafe_allow_html=True)


# ---------- SIDEBAR ----------
with st.sidebar:
    st.title("✈️ Voyage AI")
    st.caption("TRAVEL INTELLIGENCE")
    st.divider()

    st.write("Your AI-powered travel companion.")

    st.divider()
    st.caption("PROJECT MODULES")
    st.write("👤 Gender Classification")
    st.write("✈️ Flight Price Prediction")
    st.write("🏨 Hotel Recommendation")


# ---------- HERO BANNER ----------
st.markdown("""
<div class="hero">
    <h1>Travel in Ease, with Peace</h1>
    <p>
        Smarter travel decisions through machine learning,
        predictive analytics, and personalized recommendations.
    </p>
</div>
""", unsafe_allow_html=True)


# ---------- INTRODUCTION ----------
st.markdown(
    '<div class="section-title">Discover Our AI Modules</div>',
    unsafe_allow_html=True
)

st.write(
    "Choose a module below to explore the capabilities "
    "of our Travel Intelligence Platform."
)

st.write("")


# ---------- MODULE CARDS ----------
col1, col2, col3 = st.columns(3, gap="medium")

with col1:
    st.markdown("""
    <div class="module-card">
        <div class="module-icon">👤</div>
        <h3>Gender Classification</h3>
        <p>
            Explore a machine learning classification model
            with prediction and experiment tracking.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Explore Classification →", key="gender", use_container_width=True):
        st.switch_page("pages/1_Gender_Classification.py")


with col2:
    st.markdown("""
    <div class="module-card">
        <div class="module-icon">✈️</div>
        <h3>Flight Price Prediction</h3>
        <p>
            Estimate flight fares from travel details using
            a machine learning prediction model.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Predict Flight Prices →", key="flight", use_container_width=True):
        st.switch_page("pages/2_Flight_Price_Prediction.py")


with col3:
    st.markdown("""
    <div class="module-card">
        <div class="module-icon">🏨</div>
        <h3>Hotel Recommendation</h3>
        <p>
            Explore hotel suggestions based on destination
            and your preferred nightly budget.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Find Hotels →", key="hotel", use_container_width=True):
        st.switch_page("pages/3_Hotel_Recommendation.py")


# ---------- FOOTER ----------
st.divider()

st.caption(
    "Voyage AI | Travel Intelligence Platform | "
    "Machine Learning & MLOps Project"
)
