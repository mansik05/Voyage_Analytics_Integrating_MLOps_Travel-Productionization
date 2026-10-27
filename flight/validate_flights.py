
from pathlib import Path
import pandas as pd

# Locate the dataset from the project root
csv_path = Path("data/flights.csv")

if not csv_path.exists():
    raise FileNotFoundError(
        f"Dataset not found: {csv_path.resolve()}"
    )

df = pd.read_csv(csv_path)

print("\n--- Numeric column summary ---")
print(df[["price", "time", "distance"]].describe())

print("\n--- Flight type distribution ---")
print(df["flightType"].value_counts(dropna=False))

print("\n--- Agency distribution ---")
print(df["agency"].value_counts(dropna=False))

print("\n--- Most common origins ---")
print(df["from"].value_counts().head(10))

print("\n--- Most common destinations ---")
print(df["to"].value_counts().head(10))

print("\n--- Date parsing check ---")
parsed_dates = pd.to_datetime(
    df["date"], format="%m/%d/%Y", errors="coerce"
)
print("Dates parsed successfully:", parsed_dates.notna().sum())
print("Dates that failed parsing:", parsed_dates.isna().sum())

print("\n--- Invalid numeric values ---")
for column in ["price", "time", "distance"]:
    print(f"{column}:")
    print("  Negative values:", (df[column] < 0).sum())
    print("  Zero values:", (df[column] == 0).sum())

print("\n--- Validation complete ---")
