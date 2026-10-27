
from pathlib import Path
import pandas as pd

# Find the dataset in common project locations
possible_paths = [
    Path("data/flights.csv"),
    Path("flights.csv"),
    Path("flight/flights.csv"),
]

csv_path = next((path for path in possible_paths if path.exists()), None)

if csv_path is None:
    print("Could not find flights.csv.")
    print("Please check where you saved the dataset.")
else:
    df = pd.read_csv(csv_path)

    print("\nDataset location:", csv_path)
    print("Dataset shape:", df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values per column:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())
