"""Train a model to predict the existing Cluster labels in segmented_customers.csv."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "segmented_customers.csv"
MODEL_PATH = BASE_DIR / "customer_cluster_model.pkl"
FEATURES = [
    "Gender", "AnnualIncome", "SpendingScore", "LoyaltyScore",
    "PurchaseFrequency", "Region", "ProductCategory",
]


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    required = FEATURES + ["Cluster"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df[required].apply(pd.to_numeric, errors="coerce").dropna()
    X = df[FEATURES]
    y = df["Cluster"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    evaluation_model = RandomForestClassifier(
        n_estimators=120, max_depth=14, min_samples_leaf=3, random_state=42, class_weight="balanced", n_jobs=-1
    )
    evaluation_model.fit(X_train, y_train)
    predictions = evaluation_model.predict(X_test)
    print(f"Holdout accuracy against the CSV's existing Cluster labels: {accuracy_score(y_test, predictions):.4f}")
    print(classification_report(y_test, predictions, zero_division=0))

    # Refit on all available labeled records for the deployed prediction model.
    final_model = RandomForestClassifier(
        n_estimators=120, max_depth=14, min_samples_leaf=3, random_state=42, class_weight="balanced", n_jobs=-1
    )
    final_model.fit(X, y)
    bundle = {
        "model": final_model,
        "features": FEATURES,
        "target": "Cluster",
        "target_labels": sorted(int(value) for value in y.unique()),
    }
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Training rows: {len(df):,}; cluster labels: {bundle['target_labels']}")


if __name__ == "__main__":
    main()
