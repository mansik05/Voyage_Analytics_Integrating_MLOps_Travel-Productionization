
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "flights.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

print("\nLoading flight dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)


# --------------------------------------------------
# 3. Basic data cleaning
# --------------------------------------------------

print("\nCleaning dataset...")

# Remove exact duplicate records
df = df.drop_duplicates().copy()

# Convert date column into datetime
df["date"] = pd.to_datetime(
    df["date"],
    format="%m/%d/%Y",
    errors="coerce"
)

# Remove rows with invalid dates
df = df.dropna(subset=["date"])

# Remove rows where target price is missing
df = df.dropna(subset=["price"])

# Remove records with invalid target values
df = df[df["price"] > 0].copy()


# --------------------------------------------------
# 4. Feature engineering
# --------------------------------------------------

print("\nCreating date features...")

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day

# Target variable
target = "price"

# Features used for prediction
features = [
    "from",
    "to",
    "flightType",
    "time",
    "distance",
    "agency",
    "year",
    "month",
    "day"
]

X = df[features].copy()
y = df[target].copy()

print("Feature columns:", features)
print("Target column:", target)


# --------------------------------------------------
# 5. Identify categorical and numerical features
# --------------------------------------------------

categorical_features = [
    "from",
    "to",
    "flightType",
    "agency"
]

numerical_features = [
    "time",
    "distance",
    "year",
    "month",
    "day"
]


# --------------------------------------------------
# 6. Group-based training and testing split
# --------------------------------------------------

print("\nSplitting dataset using travelCode groups...")

# Keep both records of the same journey together
groups = df["travelCode"]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_indices].copy()
X_test = X.iloc[test_indices].copy()

y_train = y.iloc[train_indices].copy()
y_test = y.iloc[test_indices].copy()

train_groups = groups.iloc[train_indices]
test_groups = groups.iloc[test_indices]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Unique training journeys:", train_groups.nunique())
print("Unique testing journeys:", test_groups.nunique())

# Verify that no journey appears in both datasets
overlapping_groups = (
    set(train_groups).intersection(set(test_groups))
)

print("Overlapping travel codes:", len(overlapping_groups))

assert len(overlapping_groups) == 0, (
    "Data leakage detected: travelCode groups overlap!"
)

print("Group-based split verified successfully!")


# --------------------------------------------------
# 7. Build preprocessing pipelines
# --------------------------------------------------

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", categorical_pipeline, categorical_features),
        ("numerical", numerical_pipeline, numerical_features)
    ]
)


# --------------------------------------------------
# 8. Fit preprocessing on training data only
# --------------------------------------------------

print("\nFitting preprocessing pipeline...")

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)


# --------------------------------------------------
# 9. Save processed datasets
# --------------------------------------------------

print("\nSaving processed datasets...")

# Convert sparse matrices to dense arrays for CSV output
if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()

if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

X_train_df = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

X_test_df = pd.DataFrame(
    X_test_processed,
    columns=feature_names
)

# Add target column
X_train_df[target] = y_train.reset_index(drop=True)
X_test_df[target] = y_test.reset_index(drop=True)

X_train_df.to_csv(
    PROCESSED_DIR / "train.csv",
    index=False
)

X_test_df.to_csv(
    PROCESSED_DIR / "test.csv",
    index=False
)


# --------------------------------------------------
# 10. Save preprocessing pipeline
# --------------------------------------------------

import joblib

joblib.dump(
    preprocessor,
    PROCESSED_DIR / "preprocessor.pkl"
)


# --------------------------------------------------
# 11. Display final results
# --------------------------------------------------

print("\n" + "=" * 50)
print("FLIGHT DATA PREPARATION COMPLETED")
print("=" * 50)

print("Original dataset shape:", df.shape)
print("Training dataset shape:", X_train_df.shape)
print("Testing dataset shape:", X_test_df.shape)

print("\nProcessed files saved in:", PROCESSED_DIR)

print("\nGenerated files:")
print("- train.csv")
print("- test.csv")
print("- preprocessor.pkl")

print("\nTarget variable:", target)
print("Target mean:", round(y.mean(), 2))
print("Target median:", round(y.median(), 2))

print("\nData preparation completed successfully!")
