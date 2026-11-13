"""Rebuilds the Streamlit app's model assets from source_data/.

Run from the project root:  python scripts/build_assets.py
The flight model is trained separately (flight/prepare_flights.py + train_model.py in the
flight repo); its two .pkl files are already placed in flight_api/.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "source_data"
APP = ROOT / "streamlit_app"
(APP / "models").mkdir(exist_ok=True)
(APP / "data").mkdir(exist_ok=True)

# ---------------- Flight: route lookup for the UI dropdowns ----------------
if (SRC / "flights.csv").exists():
    flights = pd.read_csv(SRC / "flights.csv")
    routes = (
        flights.groupby(["from", "to"], as_index=False)
        .agg(distance=("distance", "first"), time=("time", "first"))
    )
    routes.to_csv(APP / "data" / "routes.csv", index=False)
    meta = {
        "flightTypes": sorted(flights["flightType"].unique().tolist()),
        "agencies": sorted(flights["agency"].unique().tolist()),
    }
    joblib.dump(meta, APP / "data" / "flight_meta.pkl")
    print("routes:", len(routes))

else:
    print("flights.csv not found - keeping existing routes.csv / flight_meta.pkl")

# ---------------- Hotel: same pipeline as Final_02_ML_HotelManagement ----------------
df = pd.read_csv(SRC / "hotels.csv")
hotel_df = df[["name", "place", "days", "price", "total"]].copy()
for c in ["days", "price", "total"]:
    hotel_df[c] = pd.to_numeric(hotel_df[c], errors="coerce")
hotel_df = hotel_df.dropna().drop_duplicates().reset_index(drop=True)
hotel_df["price_per_day"] = hotel_df["price"] / hotel_df["days"]
hotel_df["total_cost_per_day"] = hotel_df["total"] / hotel_df["days"]

text = hotel_df["name"].fillna("") + " " + hotel_df["place"].fillna("")
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(text)

num = ["days", "price", "price_per_day", "total_cost_per_day"]
scaler = StandardScaler()
scaled = scaler.fit_transform(hotel_df[num])
combined = hstack([tfidf_matrix, csr_matrix(scaled)])
sim = cosine_similarity(combined)

joblib.dump(hotel_df, APP / "data" / "hotel_data.pkl")
joblib.dump(tfidf, APP / "models" / "tfidf_vectorizer.pkl")
joblib.dump(scaler, APP / "models" / "scaler.pkl")
np.save(APP / "models" / "similarity_matrix.npy", sim)
joblib.dump(combined, APP / "models" / "combined_features.pkl")
joblib.dump({"numeric_features": num, "text_columns": ["name", "place"]},
            APP / "models" / "feature_metadata.pkl")
print("hotels:", hotel_df.shape, "similarity:", sim.shape)

# ---------------- Gender: same pipeline as gender_classification.ipynb ----------------
u = pd.read_csv(SRC / "users.csv")
u["first_name"] = u["name"].astype(str).str.strip().str.split().str[0].str.lower()
labeled = u[u["gender"].isin(["female", "male"])]
X = labeled[["first_name", "company", "age"]]
y = labeled["gender"].map({"female": 0, "male": 1})
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

pre = ColumnTransformer([
    ("name_tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)), "first_name"),
    ("company_ohe", OneHotEncoder(handle_unknown="ignore"), ["company"]),
    ("age_scaler", StandardScaler(), ["age"]),
])
pipe = Pipeline([("preprocessor", pre), ("classifier", LogisticRegression(max_iter=1000, random_state=42))])
pipe.fit(Xtr, ytr)
acc = accuracy_score(yte, pipe.predict(Xte))
print(f"gender holdout accuracy: {acc:.4f}")
joblib.dump(pipe, APP / "models" / "gender_predictor.joblib")
joblib.dump({"companies": sorted(u["company"].unique().tolist()), "accuracy": float(acc)},
            APP / "data" / "gender_meta.pkl")
