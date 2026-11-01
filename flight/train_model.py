
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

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

print("\nMLflow experiment tracking completed.")
print("Run: mlflow ui --backend-store-uri sqlite:///mlflow.db")
print("Then open http://127.0.0.1:5000")

print("\nModel training completed successfully!")
