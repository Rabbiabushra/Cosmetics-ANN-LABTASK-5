"""Download the cosmetics CSV if needed, train an ANN regressor, and save it."""
from pathlib import Path
import urllib.request
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
MODEL_DIR = BASE / "models"
CSV_PATH = DATA_DIR / "cosmetics.csv"
MODEL_PATH = MODEL_DIR / "ann_rank_model.joblib"

# Public mirror of the cosmetics.csv file used in the well-known Cosmetics dataset.
# The dataset attribution and original Kaggle link are documented in README.md.
DATA_URL = ("https://raw.githubusercontent.com/veeralakrishna/"
            "DataCamp-Project-Solutions-Python/master/Comparing%20Cosmetics%20by%20Ingredients/datasets/cosmetics.csv")

FEATURES = ["Label", "Price", "Combination", "Dry", "Normal", "Oily", "Sensitive"]
TARGET = "Rank"

def get_data():
    DATA_DIR.mkdir(exist_ok=True)
    if not CSV_PATH.exists():
        print("Downloading cosmetics.csv ...")
        try:
            urllib.request.urlretrieve(DATA_URL, CSV_PATH)
        except Exception as exc:
            raise RuntimeError(
                "Could not download cosmetics.csv. Download it from the Kaggle dataset "
                "and save it as data/cosmetics.csv, then run this script again."
            ) from exc
    df = pd.read_csv(CSV_PATH)
    # Standardize column names and validate expected source schema.
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}. "
                         "Please use the cosmetics.csv file from the specified dataset.")
    return df

def train():
    df = get_data()
    for col in ["Price", TARGET, "Combination", "Dry", "Normal", "Oily", "Sensitive"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Label"] = df["Label"].fillna("Other").astype(str).str.strip()
    df = df.dropna(subset=["Price", TARGET])
    df = df[(df["Price"] >= 0) & (df[TARGET].between(0, 5))]
    for col in ["Combination", "Dry", "Normal", "Oily", "Sensitive"]:
        df[col] = df[col].fillna(0).clip(0, 1)
    if len(df) < 30:
        raise ValueError("Not enough valid rows to train. Check data/cosmetics.csv.")

    X = df[FEATURES].copy()
    y = df[TARGET].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    prep = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore"), ["Label"]),
        ("numeric", StandardScaler(), ["Price", "Combination", "Dry", "Normal", "Oily", "Sensitive"])
    ])
    ann = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                       solver="adam", alpha=0.001, learning_rate_init=0.001,
                       max_iter=700, early_stopping=True, random_state=42)
    pipeline = Pipeline([("preprocessor", prep), ("ann", ann)])
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    print(f"Rows used: {len(df)}")
    print(f"Test MAE:  {mean_absolute_error(y_test, pred):.3f}")
    print(f"Test RMSE: {mean_squared_error(y_test, pred) ** 0.5:.3f}")
    print(f"Test R²:   {r2_score(y_test, pred):.3f}")
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved trained ANN pipeline to {MODEL_PATH}")

if __name__ == "__main__":
    train()
