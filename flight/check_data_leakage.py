
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# 1. Load original dataset
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "flights.csv"

df = pd.read_csv(DATA_PATH)

print("\n========== DATA LEAKAGE INVESTIGATION ==========")

print("\nDataset shape:", df.shape)


# --------------------------------------------------
# 2. Investigate travelCode
# --------------------------------------------------

print("\n--- travelCode investigation ---")

print("Total travel records:", len(df))
print("Unique travelCode values:", df["travelCode"].nunique())
print("Duplicate travelCode values:", df["travelCode"].duplicated().sum())


# --------------------------------------------------
# 3. Investigate userCode
# --------------------------------------------------

print("\n--- userCode investigation ---")

print("Unique users:", df["userCode"].nunique())

user_counts = df["userCode"].value_counts()

print("Users with multiple records:", (user_counts > 1).sum())
print("Maximum records per user:", user_counts.max())

print("\nTop 10 users by number of records:")
print(user_counts.head(10))


# --------------------------------------------------
# 4. Reproduce the original random split
# --------------------------------------------------

X = df.drop(columns=["price"])
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n--- Random split investigation ---")

train_users = set(X_train["userCode"])
test_users = set(X_test["userCode"])

common_users = train_users.intersection(test_users)

print("Unique users in training:", len(train_users))
print("Unique users in testing:", len(test_users))
print("Users appearing in BOTH sets:", len(common_users))


# --------------------------------------------------
# 5. Check travelCode overlap
# --------------------------------------------------

train_travel = set(X_train["travelCode"])
test_travel = set(X_test["travelCode"])

common_travel = train_travel.intersection(test_travel)

print("\n--- travelCode overlap ---")

print("Travel codes in both sets:", len(common_travel))


# --------------------------------------------------
# 6. Investigate repeated records
# --------------------------------------------------

print("\n--- Repeated user records ---")

print(
    "Percentage of records belonging to users "
    "with multiple flights:",
    round(
        df["userCode"].map(user_counts).gt(1).mean() * 100,
        2
    ),
    "%"
)


print("\n========== INVESTIGATION COMPLETED ==========")
