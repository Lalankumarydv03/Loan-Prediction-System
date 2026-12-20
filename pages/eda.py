
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Loan Dataset EDA",
    page_icon="📊",
    layout="wide"
)

# ---------------- PAGE TITLE ----------------

st.title("📊 Loan Prediction - Exploratory Data Analysis")

st.write(
    "Welcome to the EDA section of the Loan Prediction System."
)

# ---------------- LOAD DATASET ----------------

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "loan_data.csv"

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

try:
    df = load_data(DATA_PATH)
    st.success("Dataset loaded successfully!")

except FileNotFoundError:
    st.error("loan_data.csv file not found. Check your data folder.")
    st.stop()

# ---------------- 1. DATASET PREVIEW ----------------

st.header("1. Dataset Preview")

st.write("First 5 rows of the dataset")

st.dataframe(
    df.head(),
    use_container_width=True
)

# ---------------- 2. DATASET OVERVIEW ----------------

st.header("2. Dataset Overview")

total_rows = df.shape[0]
total_columns = df.shape[1]
total_duplicates = df.duplicated().sum()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Rows", total_rows)

with col2:
    st.metric("Total Columns", total_columns)

with col3:
    st.metric("Duplicate Records", total_duplicates)

st.write("Dataset Shape:", df.shape)

# ---------------- 3. DATASET INFORMATION ----------------

st.header("3. Dataset Information")

tab1, tab2, tab3 = st.tabs(
    ["Data Types", "Statistics", "Dataset Info"]
)

with tab1:
    st.subheader("Column Data Types")

    datatype_df = pd.DataFrame({
        "Column Name": df.columns,
        "Data Type": df.dtypes.astype(str).values
    })

    st.dataframe(datatype_df, use_container_width=True)

with tab2:
    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

with tab3:
    st.subheader("Dataset Structure")

    info_df = pd.DataFrame({
        "Column Name": df.columns,
        "Non-Null Values": df.notna().sum().values,
        "Missing Values": df.isnull().sum().values
    })

    st.dataframe(info_df, use_container_width=True)

# ---------------- 4. MISSING VALUES ANALYSIS ----------------

st.header("4. Missing Values Analysis")

missing_count = df.isnull().sum()

missing_percentage = (
    df.isnull().mean() * 100
).round(2)

missing_df = pd.DataFrame({
    "Column Name": df.columns,
    "Missing Values": missing_count.values,
    "Missing Percentage": missing_percentage.values
})

st.subheader("Missing Values Report")

st.dataframe(
    missing_df,
    use_container_width=True
)

total_missing = int(missing_count.sum())

st.metric(
    label="Total Missing Values",
    value=total_missing
)

if total_missing > 0:
    st.warning(
        "Missing values detected. We will handle them during preprocessing."
    )
else:
    st.success("No missing values found!")

# ---------------- 5. FEATURE ANALYSIS ----------------

st.header("5. Feature Analysis")

# Numerical features
numerical_features = df.select_dtypes(
    include=["number"]
).columns.tolist()

# Categorical features
categorical_features = df.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Numerical Features")
    st.write(numerical_features)

    st.metric(
        "Total Numerical Features",
        len(numerical_features)
    )

with col2:
    st.subheader("Categorical Features")
    st.write(categorical_features)

    st.metric(
        "Total Categorical Features",
        len(categorical_features)
    )

st.info(
    "Note: Loan_ID is an identifier, so we will exclude it from model training."
)

# ---------------- 6. DATA VISUALIZATION ----------------

st.header("6. Data Visualization")

# A. HISTOGRAM

st.subheader("A. Numerical Feature Distribution")

if numerical_features:

    selected_num = st.selectbox(
        "Select Numerical Feature",
        numerical_features,
        key="eda_num_feature"
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(
        data=df,
        x=selected_num,
        kde=True,
        ax=ax
    )

    ax.set_title(f"Distribution of {selected_num}")
    ax.set_xlabel(selected_num)
    ax.set_ylabel("Frequency")

    st.pyplot(fig)
    plt.close(fig)

else:
    st.info("No numerical features available.")

# B. BAR CHART

st.subheader("B. Categorical Feature Distribution")

chart_categories = [
    col for col in categorical_features
    if col != "Loan_ID"
]

if chart_categories:

    selected_cat = st.selectbox(
        "Select Categorical Feature",
        chart_categories,
        key="eda_cat_feature"
    )

    category_counts = (
        df[selected_cat]
        .fillna("Missing")
        .value_counts()
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    category_counts.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(f"Distribution of {selected_cat}")
    ax.set_xlabel(selected_cat)
    ax.set_ylabel("Count")

    plt.xticks(rotation=45)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

else:
    st.info("No categorical features available.")

# C. BOXPLOT

st.subheader("C. Outlier Detection")

if numerical_features:

    selected_box = st.selectbox(
        "Select Feature for Boxplot",
        numerical_features,
        key="eda_box_feature"
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    sns.boxplot(
        data=df,
        x=selected_box,
        ax=ax
    )

    ax.set_title(f"Outlier Detection - {selected_box}")
    ax.set_xlabel(selected_box)

    st.pyplot(fig)
    plt.close(fig)

else:
    st.info("No numerical features available.")

# ---------------- 7. LOAN STATUS ANALYSIS ----------------

st.header("7. Loan Status Analysis")

# Count approved and rejected loans
loan_counts = df["Loan_Status"].value_counts()

# Display metrics
approved = int(loan_counts.get("Y", 0))
rejected = int(loan_counts.get("N", 0))

col1, col2 = st.columns(2)

with col1:
    st.metric("Approved Loans", approved)

with col2:
    st.metric("Rejected Loans", rejected)

# Calculate percentages
total_loans = approved + rejected

if total_loans > 0:

    approved_percentage = (approved / total_loans) * 100
    rejected_percentage = (rejected / total_loans) * 100

    st.write(
        f"Approved Loans: {approved_percentage:.2f}%"
    )

    st.write(
        f"Rejected Loans: {rejected_percentage:.2f}%"
    )

# Display loan status chart
st.subheader("Loan Approval Distribution")

fig, ax = plt.subplots(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Loan_Status",
    hue="Loan_Status",
    legend=False,
    ax=ax
)

ax.set_title("Loan Approval vs Rejection")
ax.set_xlabel("Loan Status")
ax.set_ylabel("Number of Applicants")

st.pyplot(fig)
plt.close(fig)

# ---------------- 8. CORRELATION ANALYSIS ----------------

st.header("8. Correlation Analysis")

st.write(
    "Correlation shows the relationship between numerical features."
)

# Select numerical columns
correlation_data = df.select_dtypes(
    include=["number"]
)

# Calculate correlation matrix
correlation_matrix = correlation_data.corr()

# Display correlation table
st.subheader("Correlation Matrix")

st.dataframe(
    correlation_matrix.round(2),
    use_container_width=True
)

# Display correlation heatmap
st.subheader("Correlation Heatmap")

fig, ax = plt.subplots(figsize=(12, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    ax=ax
)

ax.set_title("Feature Correlation Heatmap")

st.pyplot(fig)
plt.close(fig)
