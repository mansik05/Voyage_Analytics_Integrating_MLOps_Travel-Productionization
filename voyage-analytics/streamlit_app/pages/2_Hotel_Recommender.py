
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Voyage AI | Hotel Finder",
    page_icon="🏨",
    layout="wide"
)

# --------------------------------------------------
# 2. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F5F7FB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

h1 {
    color: #153B50 !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #20566B !important;
    font-weight: 700 !important;
}

.stButton > button {
    background-color: #167D8D;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 0.6rem 1.2rem;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background-color: #105C6A;
    color: white;
    border: none;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: white;
    border-radius: 14px;
    border: 1px solid #DCE5EC;
    padding: 10px;
}

[data-testid="stDataFrame"] {
    border-radius: 10px;
}

.stAlert {
    border-radius: 10px;
}

hr {
    border-color: #DCE5EC;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. LOAD DATA AND MODEL
# --------------------------------------------------

@st.cache_data
def load_hotel_data():

    df = joblib.load("data/hotel_data.pkl")

    df["total"] = pd.to_numeric(df["total"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["days"] = pd.to_numeric(df["days"], errors="coerce")

    df["place"] = df["place"].astype(str).str.strip()
    df["name"] = df["name"].astype(str).str.strip()

    return df.reset_index(drop=True)


@st.cache_resource
def load_model():

    tfidf = joblib.load("models/tfidf_vectorizer.pkl")
    scaler = joblib.load("models/scaler.pkl")
    combined_features = joblib.load("models/combined_features.pkl")
    similarity_matrix = np.load("models/similarity_matrix.npy")
    metadata = joblib.load("models/feature_metadata.pkl")

    return (
        tfidf,
        scaler,
        combined_features,
        similarity_matrix,
        metadata
    )


hotel_df = load_hotel_data()

tfidf, scaler, combined_features, similarity_matrix, metadata = load_model()


# Validate dataset and model
if len(hotel_df) != similarity_matrix.shape[0]:

    st.error(
        "Dataset and similarity matrix do not match. "
        "Please check your saved model files."
    )

    st.stop()


# --------------------------------------------------
# 4. HERO BANNER
# --------------------------------------------------

with st.container(border=True):

    st.title("✈️ Welcome to Voyage AI")

    st.subheader(
        "Discover stays. Explore destinations. Travel smarter."
    )

    st.write(
        "Your intelligent travel companion for finding hotels "
        "that match your destination, duration and budget."
    )

st.success(
    "Hotel dataset and recommendation model loaded successfully!"
)


# --------------------------------------------------
# 5. DASHBOARD OVERVIEW
# --------------------------------------------------

st.divider()

st.subheader("📊 Dashboard Overview")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Total Hotels",
        len(hotel_df)
    )

with col2:

    st.metric(
        "Destinations",
        hotel_df["place"].nunique()
    )

with col3:

    avg_cost = hotel_df["total"].mean()

    st.metric(
        "Average Package Cost",
        f"₹{avg_cost:,.0f}" if pd.notna(avg_cost) else "N/A"
    )


# --------------------------------------------------
# 6. DATASET PREVIEW
# --------------------------------------------------

with st.expander("📁 View Hotel Dataset"):

    st.dataframe(
        hotel_df,
        use_container_width=True
    )

    st.subheader("Hotels Available Per Destination")

    hotel_summary = (
        hotel_df.groupby(["place", "days"])
        .agg(
            Total_Hotels=("name", "count"),
            Minimum_Cost=("total", "min"),
            Maximum_Cost=("total", "max")
        )
        .reset_index()
    )

    st.dataframe(
        hotel_summary,
        use_container_width=True
    )


# --------------------------------------------------
# 7. HOTEL SEARCH SECTION
# --------------------------------------------------

st.divider()

st.header("🔎 Find Your Perfect Hotel")

st.caption(
    "Tell us about your trip. We'll find hotel options "
    "that match your travel preferences."
)

with st.container(border=True):

    st.subheader("🌍 Plan Your Stay")

    col1, col2, col3 = st.columns(3)

    with col1:

        places = sorted(
            hotel_df["place"].dropna().unique().tolist()
        )

        selected_place = st.selectbox(
            "📍 Destination",
            places
        )

    with col2:

        days_options = sorted(
            hotel_df["days"].dropna().unique().tolist()
        )

        selected_days = st.selectbox(
            "📅 Duration of Stay",
            days_options
        )

    with col3:

        valid_totals = hotel_df["total"].dropna()

        default_budget = (
            int(np.ceil(valid_totals.max() / 500) * 500)
            if not valid_totals.empty
            else 5000
        )

        max_budget = st.number_input(
            "💰 Maximum Budget (₹)",
            min_value=0,
            value=default_budget,
            step=500
        )


# --------------------------------------------------
# 8. REFERENCE HOTEL SELECTION
# --------------------------------------------------

reference_mask = (
    (hotel_df["place"] == selected_place)
    & (hotel_df["days"] == selected_days)
)

reference_candidates = np.where(reference_mask)[0].tolist()

search_button = False
selected_hotel_idx = None

if reference_candidates:

    selected_hotel_idx = st.selectbox(
        "Choose a hotel you like for similar recommendations",

        options=reference_candidates,

        format_func=lambda idx: str(
            hotel_df.iloc[idx]["name"]
        )
    )

    search_button = st.button(
        "✨ Find Hotels",
        type="primary",
        use_container_width=True
    )

else:

    st.warning(
        "No reference hotels available for this destination "
        "and duration. Please change your selection."
    )


# --------------------------------------------------
# 9. HOTEL RECOMMENDATION ENGINE
# --------------------------------------------------

if search_button and selected_hotel_idx is not None:

    # Find hotels with the same destination and duration
    exact_matches = hotel_df[
        (hotel_df["place"] == selected_place)
        & (hotel_df["days"] == selected_days)
        & (hotel_df["total"].notna())
        & (hotel_df["total"] <= max_budget)
    ]

    # Exclude the selected reference hotel
    recommended_candidates = [
        idx for idx in exact_matches.index
        if idx != selected_hotel_idx
    ]

    matching_hotels = exact_matches

    search_type = "Same destination and duration"

    # Fallback: same destination with flexible duration
    if not recommended_candidates:

        matching_hotels = hotel_df[
            (hotel_df["place"] == selected_place)
            & (hotel_df["total"].notna())
            & (hotel_df["total"] <= max_budget)
        ]

        recommended_candidates = [
            idx for idx in matching_hotels.index
            if idx != selected_hotel_idx
        ]

        search_type = "Same destination, flexible duration"


    # --------------------------------------------------
    # 10. SEARCH INFORMATION
    # --------------------------------------------------

    st.divider()

    st.subheader("📌 Search Information")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Matching Hotels",
        len(matching_hotels)
    )

    col2.metric(
        "Within Budget",
        len(matching_hotels)
    )

    col3.metric(
        "Available Recommendations",
        len(recommended_candidates)
    )


    # --------------------------------------------------
    # 11. DISPLAY RECOMMENDATIONS
    # --------------------------------------------------

    if not recommended_candidates:

        st.warning(
            "No alternative hotels found within your budget "
            "for this destination."
        )

    else:

        scores = similarity_matrix[selected_hotel_idx]

        # Rank by duration difference first,
        # then by cosine similarity
        ranked_positions = sorted(
            recommended_candidates,

            key=lambda idx: (
                abs(
                    float(hotel_df.iloc[idx]["days"])
                    - float(selected_days)
                ),
                -float(scores[idx])
            )
        )

        # Select top 5 recommendations
        top_positions = ranked_positions[:5]

        st.divider()

        st.header("🏨 Recommended Hotels")

        st.info(
            f"Search type: {search_type}"
        )

        st.success(
            f"Found {len(top_positions)} hotel recommendations!"
        )


        # --------------------------------------------------
        # 12. HOTEL RECOMMENDATION CARDS
        # --------------------------------------------------

        for rank, idx in enumerate(top_positions, start=1):

            hotel = hotel_df.iloc[idx]

            score = float(scores[idx]) * 100

            duration_difference = abs(
                float(hotel["days"]) - float(selected_days)
            )

            with st.container(border=True):

                st.subheader(
                    f"🏨 {rank}. {hotel['name']}"
                )

                st.caption(
                    f"📍 {hotel['place']} | "
                    f"🗓️ {hotel['days']:g} Days"
                )

                st.divider()

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.metric(
                        "💰 Hotel Price",
                        f"₹{hotel['price']:,.0f}"
                        if pd.notna(hotel["price"])
                        else "N/A"
                    )

                with col2:

                    st.metric(
                        "💳 Total Package Cost",
                        f"₹{hotel['total']:,.0f}"
                    )

                with col3:

                    st.metric(
                        "🤖 Cosine Similarity",
                        f"{score:.2f}"
                    )

                st.caption(
                    f"Duration difference from your selection: "
                    f"{duration_difference:g} day(s)"
                )


# --------------------------------------------------
# 13. FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="
        text-align: center;
        color: #64748B;
        padding: 10px;
    ">
        ✈️ <b>Voyage AI</b> | Smart Hotel Recommendation System
    </div>
    """,
    unsafe_allow_html=True
)
