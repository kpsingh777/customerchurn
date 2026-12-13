import pickle
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

# Load the trained Random Forest model and the feature schema used in training.
with open(BASE_DIR / "model.sav", "rb") as file:
    model = pickle.load(file)

training_data = pd.read_csv(BASE_DIR / "tel_churn.csv")
training_data = training_data.drop(columns=["Unnamed: 0"], errors="ignore")
FEATURE_COLUMNS = training_data.drop(columns=["Churn"]).columns.tolist()

CATEGORICAL_FIELDS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]

def get_customer_input():
    print("\nEnter the customer's information. Use the examples shown in brackets.")
    customer = {
        "SeniorCitizen": int(input("Senior citizen? (0 = No, 1 = Yes): ")),
        "MonthlyCharges": float(input("Monthly charges: ")),
        "TotalCharges": float(input("Total charges: ")),
        "gender": input("Gender (Female/Male): ").strip(),
        "Partner": input("Has partner? (Yes/No): ").strip(),
        "Dependents": input("Has dependents? (Yes/No): ").strip(),
        "PhoneService": input("Phone service? (Yes/No): ").strip(),
        "MultipleLines": input("Multiple lines (Yes/No/No phone service): ").strip(),
        "InternetService": input("Internet service (DSL/Fiber optic/No): ").strip(),
        "OnlineSecurity": input("Online security (Yes/No/No internet service): ").strip(),
        "OnlineBackup": input("Online backup (Yes/No/No internet service): ").strip(),
        "DeviceProtection": input("Device protection (Yes/No/No internet service): ").strip(),
        "TechSupport": input("Tech support (Yes/No/No internet service): ").strip(),
        "StreamingTV": input("Streaming TV (Yes/No/No internet service): ").strip(),
        "StreamingMovies": input("Streaming movies (Yes/No/No internet service): ").strip(),
        "Contract": input("Contract (Month-to-month/One year/Two year): ").strip(),
        "PaperlessBilling": input("Paperless billing? (Yes/No): ").strip(),
        "PaymentMethod": input(
            "Payment method (Electronic check/Mailed check/Bank transfer (automatic)/Credit card (automatic)): "
        ).strip(),
        "tenure": int(input("Tenure in months (0-72): ")),
    }
    return customer


def prepare_customer(customer):
    row = pd.DataFrame([customer])

    # Use the same tenure grouping and one-hot encoding approach as model training.
    labels = [f"{start} - {start + 11}" for start in range(1, 72, 12)]
    row["tenure_group"] = pd.cut(
        row["tenure"],
        bins=[0, 12, 24, 36, 48, 60, 72],
        labels=labels,
        include_lowest=True,
    )
    row = row.drop(columns=["tenure"])
    row = pd.get_dummies(row, columns=CATEGORICAL_FIELDS + ["tenure_group"])

    # Match the exact feature order expected by the saved model.
    return row.reindex(columns=FEATURE_COLUMNS, fill_value=0)


def main():
    customer = get_customer_input()
    model_input = prepare_customer(customer)

    prediction = model.predict(model_input)[0]
    probabilities = model.predict_proba(model_input)[0]

    # The training target uses 0 = No churn and 1 = Churn.
    churn_probability = probabilities[list(model.classes_).index(1)] * 100

    print("\nPrediction:", "Customer is likely to churn." if prediction == 1
          else "Customer is likely to stay.")
    print(f"Estimated churn probability: {churn_probability:.2f}%")


if __name__ == "__main__":
    main()
