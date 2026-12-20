
import pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer

# ---------------- LOAD DATASET ----------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "loan_data.csv"

df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)

# ---------------- CHECK MISSING VALUES ----------------

print("\nMissing Values Before Handling:")
print(df.isnull().sum())

# ---------------- SEPARATE FEATURES ----------------

numerical_features = df.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = df.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

# Remove Loan_ID because it is an identifier
categorical_features.remove("Loan_ID")

# ---------------- HANDLE NUMERICAL MISSING VALUES ----------------

numerical_imputer = SimpleImputer(strategy="median")

df[numerical_features] = numerical_imputer.fit_transform(
    df[numerical_features]
)

# ---------------- HANDLE CATEGORICAL MISSING VALUES ----------------

categorical_imputer = SimpleImputer(strategy="most_frequent")

df[categorical_features] = categorical_imputer.fit_transform(
    df[categorical_features]
)

# ---------------- CHECK MISSING VALUES AFTER HANDLING ----------------

print("\nMissing Values After Handling:")
print(df.isnull().sum())

# ---------------- CLEANED DATASET PREVIEW ----------------

print("\nCleaned Dataset Preview:")
print(df.head())

print("\nCleaned Dataset Shape:", df.shape)

print("\nMissing Values Successfully Handled!")

# ---------------- STEP 3: ENCODING ----------------

# Separate input features and target
X = df.drop(
    columns=["Loan_ID", "Loan_Status"]
)

y = df["Loan_Status"]

print("\nInput Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

# Identify categorical columns
categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nCategorical Columns:")
print(categorical_columns)

# Apply One-Hot Encoding
X_encoded = pd.get_dummies(
    X,
    columns=categorical_columns,
    dtype=int
)

# Encode target variable
y_encoded = y.map({
    "N": 0,
    "Y": 1
})

print("\nEncoded Input Features:")
print(X_encoded.head())

print("\nEncoded Target:")
print(y_encoded.head())

print("\nOriginal X Shape:", X.shape)
print("Encoded X Shape:", X_encoded.shape)

# ---------------- STEP 4: TRAIN TEST SPLIT ----------------

from sklearn.model_selection import train_test_split

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# Display shapes
print("\nTraining and Testing Data")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
