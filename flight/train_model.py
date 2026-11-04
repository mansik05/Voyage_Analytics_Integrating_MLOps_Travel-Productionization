
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor


# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

TRAIN_PATH = PROCESSED_DIR / "train.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "price"


# --------------------------------------------------
# 2. Load prepared datasets
# --------------------------------------------------

print("\nLoading prepared flight datasets...")

if not TRAIN_PATH.exists() or not TEST_PATH.exists():
    raise FileNotFoundError(
        "Training or testing dataset not found. "
        "Run flight/prepare_flights.py first."
    )

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing feature columns do not match.")

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# --------------------------------------------------
# 3. Define regression models
# --------------------------------------------------

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        objective="reg:squarederror"
    )
}


# --------------------------------------------------
# 4. Configure MLflow
# --------------------------------------------------

mlflow.set_tracking_uri(
    f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)

mlflow.set_experiment("Flight Price Prediction")

results = []
trained_models = {}


# --------------------------------------------------
# 5. Train and evaluate models
# --------------------------------------------------

print("\nStarting model training...")

for model_name, model in models.items():

    print("\n" + "=" * 55)
    print(f"Training: {model_name}")
    print("=" * 55)

    with mlflow.start_run(run_name=model_name):

        # Train model
        model.fit(X_train, y_train)

        # Generate predictions
        predictions = model.predict(X_test)

        # Calculate evaluation metrics
        mae = mean_absolute_error(y_test, predictions)

        rmse = mean_squared_error(
            y_test,
            predictions
        ) ** 0.5

        r2 = r2_score(y_test, predictions)

        # Log parameters and metrics
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("training_samples", len(X_train))
        mlflow.log_param("testing_samples", len(X_test))

        mlflow.log_metrics({
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        # Store results
        results.append({
            "Model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        trained_models[model_name] = model

        print(f"MAE  : {mae:.4f}")
        print(f"RMSE : {rmse:.4f}")
        print(f"R2   : {r2:.4f}")


# --------------------------------------------------
# 6. Compare models
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSE",
    ascending=True
).reset_index(drop=True)

print("\n" + "=" * 65)
print("FLIGHT PRICE PREDICTION - MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))


# --------------------------------------------------
# 7. Select and save best model
# --------------------------------------------------

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

MODEL_PATH = MODEL_DIR / "flight_price_model.pkl"

joblib.dump(best_model, MODEL_PATH)

# Save the matching preprocessing pipeline path
PREPROCESSOR_PATH = PROCESSED_DIR / "preprocessor.pkl"

if not PREPROCESSOR_PATH.exists():
    raise FileNotFoundError(
        "Preprocessor not found. Run prepare_flights.py first."
    )

print("\n" + "=" * 65)
print("BEST MODEL SELECTED")
print("=" * 65)

print("Model:", best_model_name)
print("RMSE:", round(results_df.iloc[0]["RMSE"], 4))
print("MAE:", round(results_df.iloc[0]["MAE"], 4))
print("R2:", round(results_df.iloc[0]["R2"], 4))

print("\nBest model saved at:", MODEL_PATH)
print("Preprocessor available at:", PREPROCESSOR_PATH)


# --------------------------------------------------
# 7.1 Log and register the best model in MLflow
# --------------------------------------------------

print("\nRegistering the best model in MLflow...")

# The training data is already preprocessed, so the registered
# estimator expects the same preprocessed feature columns.
input_example = X_train.head(5)
predictions_example = best_model.predict(input_example)

signature = infer_signature(
    input_example,
    predictions_example
)

with mlflow.start_run(run_name="Best Model - Registration"):

    mlflow.log_param("selected_model", best_model_name)

    mlflow.log_metrics({
        "MAE": float(results_df.iloc[0]["MAE"]),
        "RMSE": float(results_df.iloc[0]["RMSE"]),
        "R2": float(results_df.iloc[0]["R2"])
    })

    mlflow.sklearn.log_model(
    sk_model=best_model,
    name="flight_price_model",
    registered_model_name="FlightPricePredictionModel",
    signature=signature,
    input_example=input_example,
    skops_trusted_types=["sklearn.tree._tree.Tree"]
)

print("Best model successfully registered in MLflow!")

print("\nMLflow experiment tracking completed.")
print("Run: mlflow ui --backend-store-uri sqlite:///mlflow.db")
print("Then open http://127.0.0.1:5000")

print("\nModel training completed successfully!")



# --------------------------------------------------
# 8. Unseen-user validation
# --------------------------------------------------

print("\n" + "=" * 65)
print("UNSEEN-USER VALIDATION")
print("=" * 65)

# Load original dataset
df_validation = pd.read_csv(
    PROJECT_ROOT / "data" / "flights.csv"
)

# Convert date column
df_validation["date"] = pd.to_datetime(
    df_validation["date"],
    format="%m/%d/%Y",
    errors="coerce"
)

# Remove invalid records
df_validation = df_validation.dropna(
    subset=["date", "price", "userCode"]
).copy()

df_validation = df_validation[
    df_validation["price"] > 0
].copy()

# Extract date features
df_validation["year"] = df_validation["date"].dt.year
df_validation["month"] = df_validation["date"].dt.month
df_validation["day"] = df_validation["date"].dt.day

# Select prediction features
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

X_user = df_validation[features]
y_user = df_validation["price"]

# Use userCode only for grouping, not as a model feature
user_groups = df_validation["userCode"]

# Split by user
user_splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    user_splitter.split(
        X_user,
        y_user,
        groups=user_groups
    )
)

X_user_train = X_user.iloc[train_idx]
X_user_test = X_user.iloc[test_idx]

y_user_train = y_user.iloc[train_idx]
y_user_test = y_user.iloc[test_idx]

train_users = set(user_groups.iloc[train_idx])
test_users = set(user_groups.iloc[test_idx])

print("\nTraining records:", len(X_user_train))
print("Testing records:", len(X_user_test))

print("Training users:", len(train_users))
print("Testing users:", len(test_users))

print(
    "Overlapping users:",
    len(train_users.intersection(test_users))
)

assert len(train_users.intersection(test_users)) == 0


# --------------------------------------------------
# 9. Preprocess unseen-user validation data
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

user_preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        ),
        (
            "numerical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numerical_features
        )
    ]
)

# Fit only on training users
X_user_train_processed = user_preprocessor.fit_transform(
    X_user_train
)

X_user_test_processed = user_preprocessor.transform(
    X_user_test
)


# --------------------------------------------------
# 10. Train and evaluate models on unseen users
# --------------------------------------------------

validation_models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        objective="reg:squarederror"
    )
}

validation_results = []

for name, model in validation_models.items():

    print(f"\nEvaluating {name} on unseen users...")

    model.fit(
        X_user_train_processed,
        y_user_train
    )

    predictions = model.predict(
        X_user_test_processed
    )

    mae = mean_absolute_error(
        y_user_test,
        predictions
    )

    rmse = mean_squared_error(
        y_user_test,
        predictions
    ) ** 0.5

    r2 = r2_score(
        y_user_test,
        predictions
    )

    validation_results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

# Display results
validation_df = pd.DataFrame(validation_results)

validation_df = validation_df.sort_values(
    "RMSE"
).reset_index(drop=True)

print("\n" + "=" * 65)
print("UNSEEN-USER VALIDATION RESULTS")
print("=" * 65)

print(validation_df.to_string(index=False))

print("\nUnseen-user validation completed!")


# --------------------------------------------------
# 11. Future-date validation
# --------------------------------------------------

print("\n" + "=" * 65)
print("FUTURE-DATE VALIDATION")
print("=" * 65)

# Load original dataset
df_time = pd.read_csv(
    PROJECT_ROOT / "data" / "flights.csv"
)

df_time["date"] = pd.to_datetime(
    df_time["date"],
    format="%m/%d/%Y",
    errors="coerce"
)

df_time = df_time.dropna(
    subset=["date", "price", "travelCode"]
).copy()

df_time = df_time[df_time["price"] > 0].copy()

# Extract date features
df_time["year"] = df_time["date"].dt.year
df_time["month"] = df_time["date"].dt.month
df_time["day"] = df_time["date"].dt.day

features = [
    "from", "to", "flightType",
    "time", "distance", "agency",
    "year", "month", "day"
]

# Calculate journey date boundaries
journey_dates = df_time.groupby("travelCode")["date"].agg(
    journey_start="min",
    journey_end="max"
)

# Use the 80th percentile of journey end dates
cutoff_date = journey_dates["journey_end"].quantile(0.80)

# Keep complete journeys on either side of the cutoff
train_codes = journey_dates[
    journey_dates["journey_end"] <= cutoff_date
].index

test_codes = journey_dates[
    journey_dates["journey_start"] > cutoff_date
].index

train_time = df_time[
    df_time["travelCode"].isin(train_codes)
].copy()

test_time = df_time[
    df_time["travelCode"].isin(test_codes)
].copy()

print("\nDate cutoff:", cutoff_date)
print("Training date range:",
      train_time["date"].min(),
      "to",
      train_time["date"].max())

print("Testing date range:",
      test_time["date"].min(),
      "to",
      test_time["date"].max())

print("\nTraining records:", len(train_time))
print("Testing records:", len(test_time))

# Prepare features and target
X_time_train = train_time[features]
y_time_train = train_time["price"]

X_time_test = test_time[features]
y_time_test = test_time["price"]

# Verify journey separation
train_codes_actual = set(train_time["travelCode"])
test_codes_actual = set(test_time["travelCode"])

assert not train_codes_actual.intersection(test_codes_actual)

assert train_time["date"].max() < test_time["date"].min()

print("\nJourney overlap: 0")
print("Chronological separation verified!")


# --------------------------------------------------
# 12. Preprocess future-date data
# --------------------------------------------------

time_preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        ),
        (
            "numerical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numerical_features
        )
    ]
)

X_time_train_processed = time_preprocessor.fit_transform(
    X_time_train
)

X_time_test_processed = time_preprocessor.transform(
    X_time_test
)


# --------------------------------------------------
# 13. Train and evaluate on future dates
# --------------------------------------------------

future_results = []

for name, model in validation_models.items():

    print(f"\nFuture-date evaluation: {name}")

    model.fit(
        X_time_train_processed,
        y_time_train
    )

    predictions = model.predict(
        X_time_test_processed
    )

    mae = mean_absolute_error(
        y_time_test,
        predictions
    )

    rmse = mean_squared_error(
        y_time_test,
        predictions
    ) ** 0.5

    r2 = r2_score(
        y_time_test,
        predictions
    )

    future_results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })


# Display future-date results
future_df = pd.DataFrame(future_results)

future_df = future_df.sort_values(
    "RMSE"
).reset_index(drop=True)

print("\n" + "=" * 65)
print("FUTURE-DATE VALIDATION RESULTS")
print("=" * 65)

print(future_df.to_string(index=False))

print("\nFuture-date validation completed!")
