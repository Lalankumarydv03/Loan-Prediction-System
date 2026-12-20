
import joblib
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[1]

# Model path
MODEL_PATH = BASE_DIR / "models" / "loan_model.pkl"

# Load saved model artifacts
artifacts = joblib.load(MODEL_PATH)

model = artifacts["model"]
num_imputer = artifacts["num_imputer"]
cat_imputer = artifacts["cat_imputer"]
scaler = artifacts["scaler"]

numerical_features = artifacts["numerical_features"]
categorical_features = artifacts["categorical_features"]
feature_columns = artifacts["feature_columns"]


def predict_loan(input_data):

    # Convert input into DataFrame
    input_df = pd.DataFrame([input_data])

    # Handle missing numerical values
    input_df[numerical_features] = num_imputer.transform(
        input_df[numerical_features]
    )

    # Handle missing categorical values
    input_df[categorical_features] = cat_imputer.transform(
        input_df[categorical_features]
    )

    # Encode categorical columns
    input_df = pd.get_dummies(
        input_df,
        columns=categorical_features,
        dtype=int
    )

    # Match training columns
    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Apply scaling
    input_scaled = scaler.transform(input_df)

    # Predict loan status
    prediction = model.predict(input_scaled)[0]

    # Get prediction probability
    probability = model.predict_proba(input_scaled)[0]

    if prediction == 1:
        result = "Loan Approved"
    else:
        result = "Loan Rejected"

    return result, probability

if __name__ == "__main__":

    sample_applicant = {
        "Gender": "Male",
        "Married": "Yes",
        "Dependents": "0",
        "Education": "Graduate",
        "Self_Employed": "No",
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 2000,
        "LoanAmount": 150,
        "Loan_Amount_Term": 360,
        "Credit_History": 1,
        "Property_Area": "Urban"
    }

    result, probability = predict_loan(sample_applicant)

    print("\nPrediction:", result)
    print("Rejected Probability:", probability[0])
    print("Approved Probability:", probability[1])

