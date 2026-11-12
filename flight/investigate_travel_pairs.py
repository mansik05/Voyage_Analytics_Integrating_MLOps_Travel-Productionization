
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "flights.csv"

df = pd.read_csv(DATA_PATH)

print("\n========== TRAVEL PAIR INVESTIGATION ==========")

# 1. Check how many rows each travelCode has
print("\n--- Records per travelCode ---")

travel_counts = df["travelCode"].value_counts()

print(travel_counts.value_counts().sort_index())

# 2. Check whether each travelCode belongs to one user
print("\n--- Users per travelCode ---")

users_per_travel = df.groupby("travelCode")["userCode"].nunique()

print(users_per_travel.value_counts().sort_index())

# 3. Examine paired records
print("\n--- Sample paired travel records ---")

sample_codes = travel_counts[travel_counts == 2].index[:5]

columns = [
    "travelCode",
    "userCode",
    "from",
    "to",
    "flightType",
    "price",
    "time",
    "distance",
    "agency",
    "date"
]

for code in sample_codes:
    print(f"\nTravel code: {code}")

    pair = df[df["travelCode"] == code][columns]

    print(pair.to_string(index=False))

# 4. Check whether the two records have the same user
print("\n--- Paired record consistency ---")

pair_summary = df.groupby("travelCode").agg(
    record_count=("travelCode", "size"),
    unique_users=("userCode", "nunique"),
    unique_origins=("from", "nunique"),
    unique_destinations=("to", "nunique"),
    unique_prices=("price", "nunique"),
    unique_dates=("date", "nunique")
)

print(pair_summary.head(10))

# 5. Check date range
print("\n--- Dataset date range ---")

dates = pd.to_datetime(
    df["date"],
    format="%m/%d/%Y",
    errors="coerce"
)

print("Earliest date:", dates.min())
print("Latest date:", dates.max())

print("\n========== INVESTIGATION COMPLETED ==========")
