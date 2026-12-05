"""Score a customer with the trained churn model.

Usage:
    python predict.py example_customer.json

The JSON file must contain the raw customer attributes (same columns as the
original dataset, without `customerID` and `Churn`).
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).parent / "models" / "churn_model.joblib"

# Must stay identical to the cleaning step in churn_prediction.ipynb
SERVICE_COLUMNS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    data = raw.copy()
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce").fillna(0)
    data[SERVICE_COLUMNS] = data[SERVICE_COLUMNS].replace("No internet service", "No")
    data["MultipleLines"] = data["MultipleLines"].replace("No phone service", "No")
    return data.drop(columns=["customerID"], errors="ignore")


def load_artifact(path: Path = MODEL_PATH) -> dict:
    # Only load model files you created yourself or fully trust: joblib/pickle
    # files can execute code when opened.
    return joblib.load(path)


def predict_churn(customer: dict, artifact: dict | None = None) -> dict:
    """Return the churn probability and the decision for one customer."""
    artifact = artifact or load_artifact()
    raw = pd.DataFrame([customer])

    expected = set(artifact["categories"]) | {"tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"}
    missing = expected - set(raw.columns)
    if missing:
        raise ValueError(f"Missing fields: {sorted(missing)}")

    data = clean(raw)

    # Reject unknown category values instead of silently treating them as the reference category
    for column, allowed in artifact["categories"].items():
        value = data.loc[0, column]
        if value not in allowed:
            raise ValueError(f"Invalid value {value!r} for '{column}'. Allowed: {allowed}")

    encoded = pd.get_dummies(data, dtype=int).reindex(columns=artifact["columns"], fill_value=0)
    probability = float(artifact["model"].predict_proba(encoded)[0, 1])
    return {
        "churn_probability": round(probability, 3),
        "threshold": artifact["threshold"],
        "at_risk": probability >= artifact["threshold"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict churn risk for one customer.")
    parser.add_argument("customer_json", help="Path to a JSON file describing the customer")
    args = parser.parse_args()

    customer = json.loads(Path(args.customer_json).read_text(encoding="utf-8"))
    result = predict_churn(customer)

    print(f"Churn probability : {result['churn_probability']:.1%}")
    print(f"Decision threshold: {result['threshold']}")
    print("Decision          :", "AT RISK - contact the customer" if result["at_risk"] else "Low risk")


if __name__ == "__main__":
    main()
