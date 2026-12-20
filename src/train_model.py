
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ---------------- LOAD DATASET ----------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "loan_data.csv"

df = pd.read_csv(DATA_PATH)

# ---------------- SEPARATE X AND Y ----------------

X = df.drop(
    columns=["Loan_ID", "Loan_Status"]
)

y = df["Loan_Status"].map({
    "N": 0,
    "Y": 1
})

# ---------------- TRAIN TEST SPLIT ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------- HANDLE MISSING VALUES ----------------

numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool", "str"]
).columns.tolist()

# Numerical imputation
num_imputer = SimpleImputer(strategy="median")

X_train[numerical_features] = num_imputer.fit_transform(
    X_train[numerical_features]
)

X_test[numerical_features] = num_imputer.transform(
    X_test[numerical_features]
)

# Categorical imputation
cat_imputer = SimpleImputer(strategy="most_frequent")

X_train[categorical_features] = cat_imputer.fit_transform(
    X_train[categorical_features]
)

X_test[categorical_features] = cat_imputer.transform(
    X_test[categorical_features]
)

# ---------------- ONE HOT ENCODING ----------------

X_train = pd.get_dummies(
    X_train,
    columns=categorical_features,
    dtype=int
)

X_test = pd.get_dummies(
    X_test,
    columns=categorical_features,
    dtype=int
)

# Align test columns with training columns
X_test = X_test.reindex(
    columns=X_train.columns,
    fill_value=0
)

# ---------------- FEATURE SCALING ----------------

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# ---------------- LOGISTIC REGRESSION ----------------

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# ---------------- PREDICTION ----------------

y_pred = model.predict(X_test)

# ---------------- MODEL ACCURACY ----------------

accuracy = accuracy_score(y_test, y_pred)

print("Logistic Regression Model")
print("Accuracy:", accuracy)

print("\nActual Values:")
print(y_test.head().values)

print("\nPredicted Values:")
print(y_pred[:5])
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))