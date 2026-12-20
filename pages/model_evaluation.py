
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Model Evaluation",
    page_icon="📊",
    layout="wide"
)


# ---------------- PAGE TITLE ----------------

st.title("📊 Model Evaluation Dashboard")

st.subheader("Logistic Regression Performance")


# ---------------- MODEL ACCURACY ----------------

accuracy = 0.9186991869918699

col1, col2 = st.columns(2)

with col1:
    st.metric(
        label="Model Accuracy",
        value=f"{accuracy * 100:.2f}%"
    )

with col2:
    st.metric(
        label="Correct Predictions",
        value="113 / 123"
    )


# ---------------- CONFUSION MATRIX ----------------

st.subheader("Confusion Matrix")

cm = np.array([
    [18, 8],
    [2, 95]
])

fig, ax = plt.subplots(figsize=(7, 5))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Rejected", "Approved"]
)

display.plot(
    cmap="Blues",
    ax=ax,
    values_format="d"
)

ax.set_title("Logistic Regression Confusion Matrix")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

st.pyplot(fig)

plt.close(fig)

from sklearn.metrics import classification_report
import pandas as pd

# Actual and predicted values from Logistic Regression
y_true = np.array([0] * 26 + [1] * 97)

y_pred = np.array(
    [0] * 18 + [1] * 8 +
    [0] * 2 + [1] * 95
)

st.subheader("Classification Report")

report = classification_report(
    y_true,
    y_pred,
    target_names=["Rejected", "Approved"],
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

st.dataframe(
    report_df.round(2),
    use_container_width=True
)

# ---------------- MODEL COMPARISON ----------------

st.divider()

st.header("📊 Model Comparison")

model_names = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest"
]

accuracy_scores = [
    91.87,
    91.06,
    91.06
]

comparison_df = pd.DataFrame({
    "Model": model_names,
    "Accuracy (%)": accuracy_scores
})

st.subheader("Accuracy Comparison")

st.dataframe(
    comparison_df,
    use_container_width=True,
    hide_index=True
)

# Accuracy visualization
fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    model_names,
    accuracy_scores
)

ax.set_title("Model Accuracy Comparison")
ax.set_xlabel("Machine Learning Algorithms")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 100)

plt.xticks(rotation=15)

st.pyplot(fig)
plt.close(fig)

# Best model
best_model = comparison_df.loc[
    comparison_df["Accuracy (%)"].idxmax()
]

st.success(
    f"Best Model: {best_model['Model']} "
    f"({best_model['Accuracy (%)']}% Accuracy)"
)
