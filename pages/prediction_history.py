import streamlit as st
import pandas as pd
import sys
from pathlib import Path

# ---------------- PATH SETUP ----------------

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

sys.path.append(str(SRC_DIR))

from database import get_prediction_history

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Prediction History",
    page_icon="📋",
    layout="wide"
)

st.title("📋 Loan Prediction History")

# ---------------- FETCH HISTORY FROM MYSQL ----------------

try:
    history = get_prediction_history()

    if history:

        df = pd.DataFrame(history)

        st.subheader("Prediction Records")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        # ---------------- METRICS ----------------

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Predictions", len(df))

        with col2:
            approved = (df["prediction"] == "Loan Approved").sum()
            st.metric("Approved Loans", int(approved))

        with col3:
            rejected = (df["prediction"] == "Loan Rejected").sum()
            st.metric("Rejected Loans", int(rejected))

        # ---------------- CSV DOWNLOAD ----------------

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download History CSV",
            data=csv,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

    else:
        st.info("No prediction history available. Make a prediction first.")

except Exception as e:
    st.error(f"Error fetching prediction history: {e}")