
import streamlit as st
import sys
import re
import pandas as pd

from pathlib import Path
from datetime import datetime


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Loan Prediction System",
    page_icon="🏦",
    layout="wide"
)


# ---------------- PROJECT PATH ----------------

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ---------------- DATABASE IMPORT ----------------

try:
    from database import (
        save_prediction,
        save_applicant,
        delete_prediction_history
    )

    DATABASE_AVAILABLE = True
    DATABASE_ERROR = None

except Exception as e:
    save_prediction = None
    save_applicant = None
    delete_prediction_history = None

    DATABASE_AVAILABLE = False
    DATABASE_ERROR = str(e)


# ---------------- MODEL IMPORT ----------------

try:
    from predict import predict_loan

    MODEL_AVAILABLE = True
    MODEL_ERROR = None

except Exception as e:
    predict_loan = None

    MODEL_AVAILABLE = False
    MODEL_ERROR = str(e)


# ---------------- SESSION STATE ----------------

if "application" not in st.session_state:
    st.session_state.application = None

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "prediction_error" not in st.session_state:
    st.session_state.prediction_error = None


# ---------------- RUN PREDICTION FUNCTION ----------------

def run_prediction():

    st.session_state.prediction_error = None
    st.session_state.prediction_result = None

    try:

        # Check applicant registration
        application = st.session_state.application

        if not application or not application.get("applicant_id"):
            st.session_state.prediction_error = (
                "Please submit your Loan Application first. "
                "A valid Applicant ID is required."
            )
            return

        # Check model availability
        if not MODEL_AVAILABLE:
            st.session_state.prediction_error = (
                f"ML Model is not available: {MODEL_ERROR}"
            )
            return

        # Collect model input
        input_data = {
            "Gender": st.session_state.gender,
            "Married": st.session_state.married,
            "Dependents": st.session_state.dependents,
            "Education": st.session_state.education,
            "Self_Employed": st.session_state.self_employed,
            "ApplicantIncome": st.session_state.applicant_income,
            "CoapplicantIncome": st.session_state.coapplicant_income,
            "LoanAmount": st.session_state.loan_amount,
            "Loan_Amount_Term": st.session_state.loan_term,
            "Credit_History": st.session_state.credit_history,
            "Property_Area": st.session_state.property_area
        }

        # Validate loan amount
        if not 1 <= input_data["LoanAmount"] <= 700:
            st.session_state.prediction_error = (
                "Loan Amount must be between 1 and 700 thousand."
            )
            return

        # Run ML prediction
        with st.spinner("Analyzing applicant details..."):

            result, probability = predict_loan(input_data)

        # Validate probability output
        if probability is None or len(probability) < 2:
            raise ValueError(
                "Model did not return valid prediction probabilities."
            )

        rejected_probability = float(probability[0])
        approved_probability = float(probability[1])

        applicant_id = application["applicant_id"]

        # Save prediction in MySQL
        database_saved = False
        database_save_error = None

        if DATABASE_AVAILABLE and save_prediction is not None:

            database_saved = save_prediction(
                input_data,
                result,
                applicant_id
            )

            if not database_saved:
                database_save_error = (
                    "Prediction could not be saved in MySQL."
                )

        else:
            database_save_error = (
                "Database is not available."
            )

        # Store prediction result
        st.session_state.prediction_result = {
            "applicant_id": applicant_id,
            "result": result,
            "rejected_probability": rejected_probability,
            "approved_probability": approved_probability,
            "database_saved": database_saved,
            "database_save_error": database_save_error,
            "input_data": input_data
        }

    except Exception as e:

        st.session_state.prediction_result = None
        st.session_state.prediction_error = str(e)


# ---------------- SIDEBAR NAVIGATION ----------------

st.sidebar.title("🏦 Loan Prediction System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Loan Application",
        "Prediction",
        "About"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Machine Learning Based Loan Approval System"
)


# =====================================================
# HOME PAGE
# =====================================================

if page == "Home":

    st.title("🏦 Loan Prediction System")

    st.subheader(
        "Welcome to the Loan Prediction System"
    )

    st.write(
        """
        This application uses Machine Learning to predict
        whether a loan application is likely to be approved
        or rejected.
        """
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("📝 Loan Application")

    with col2:
        st.info("🤖 ML Prediction")

    with col3:
        st.info("🗄️ MySQL Database")

    st.subheader("How It Works")

    st.write(
        """
        1. Register applicant details.
        2. Enter financial and personal information.
        3. Run the Machine Learning prediction.
        4. View the loan approval result.
        5. Prediction details are saved in MySQL.
        """
    )


# =====================================================
# LOAN APPLICATION PAGE
# =====================================================

elif page == "Loan Application":

    st.title("📝 Loan Application")

    st.write(
        "Enter applicant details to register a new application."
    )

    with st.form("loan_application_form"):

        st.subheader("Personal Information")

        col1, col2 = st.columns(2)

        with col1:
            full_name = st.text_input(
                "Full Name",
                placeholder="Enter full name"
            )

        with col2:
            mobile = st.text_input(
                "Mobile Number",
                max_chars=10,
                placeholder="Enter 10 digit mobile number"
            )

        col3, col4 = st.columns(2)

        with col3:
            email = st.text_input(
                "Email Address",
                placeholder="Enter email address"
            )

        with col4:
            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=23
            )

        city = st.text_input(
            "City",
            placeholder="Enter your city"
        )

        st.divider()

        st.subheader("Financial Information")

        col5, col6 = st.columns(2)

        with col5:
            monthly_income = st.number_input(
                "Monthly Income (₹)",
                min_value=0,
                value=30000,
                step=1000
            )

        with col6:
            application_loan_amount = st.number_input(
                "Loan Amount (₹)",
                min_value=0,
                value=100000,
                step=5000
            )

        submitted = st.form_submit_button(
            "Submit Application",
            type="primary",
            use_container_width=True
        )

    if submitted:

        # Validate name
        if not full_name.strip():
            st.error("Please enter your full name.")

        # Validate mobile number
        elif not re.fullmatch(r"[6-9]\d{9}", mobile.strip()):
            st.error(
                "Please enter a valid 10 digit Indian mobile number."
            )

        # Validate email
        elif not re.fullmatch(
            r"[^@\s]+@[^@\s]+\.[^@\s]+",
            email.strip()
        ):
            st.error("Please enter a valid email address.")

        elif not city.strip():
            st.error("Please enter your city.")

        elif monthly_income <= 0:
            st.error("Monthly income must be greater than zero.")

        elif application_loan_amount <= 0:
            st.error("Loan amount must be greater than zero.")

        elif not DATABASE_AVAILABLE or save_applicant is None:
            st.error(
                f"Database is not available. {DATABASE_ERROR or ''}"
            )

        else:

            applicant_data = {
                "full_name": full_name.strip(),
                "mobile": mobile.strip(),
                "email": email.strip(),
                "age": age,
                "city": city.strip(),
                "monthly_income": monthly_income,
                "loan_amount": application_loan_amount
            }

            with st.spinner("Saving applicant details..."):

                applicant_id = save_applicant(applicant_data)

            if applicant_id:

                st.session_state.application = {
                    "applicant_id": applicant_id,
                    **applicant_data
                }

                # Reset previous prediction
                st.session_state.prediction_result = None
                st.session_state.prediction_error = None

                st.success(
                    "Loan application submitted successfully!"
                )

                st.success(
                    f"Your Applicant ID is: {applicant_id}"
                )

            else:
                st.error(
                    "Unable to save applicant details. "
                    "Please check your database connection."
                )

    # ---------------- APPLICATION SUMMARY ----------------

    if st.session_state.application:

        st.divider()

        st.subheader("Application Summary")

        application = st.session_state.application

        tab1, tab2 = st.tabs(
            ["📋 Applicant Details", "📌 Loan Guidelines"]
        )

        with tab1:

            col1, col2 = st.columns(2)

            with col1:
                st.write(
                    "**Applicant ID:**",
                    application["applicant_id"]
                )

                st.write(
                    "**Full Name:**",
                    application["full_name"]
                )

                st.write(
                    "**Mobile:**",
                    application["mobile"]
                )

                st.write(
                    "**Email:**",
                    application["email"]
                )

            with col2:
                st.write(
                    "**Age:**",
                    application["age"]
                )

                st.write(
                    "**City:**",
                    application["city"]
                )

                st.write(
                    "**Monthly Income:**",
                    f"₹{application['monthly_income']:,}"
                )

                st.write(
                    "**Loan Amount:**",
                    f"₹{application['loan_amount']:,}"
                )

        with tab2:

            st.markdown(
                """
                - Enter accurate applicant information.
                - Provide correct income details.
                - Loan amount should be within the supported range.
                - Prediction is based on the trained ML model.
                - Final loan approval is decided by the bank.
                """
            )


# =====================================================
# PREDICTION PAGE
# =====================================================

elif page == "Prediction":

    st.title("🤖 Loan Prediction System")

    st.write(
        "Enter applicant information to predict loan status."
    )

    # ---------------- APPLICANT STATUS ----------------

    application = st.session_state.application

    if application:

        st.success(
            f"Registered Applicant ID: "
            f"{application['applicant_id']}"
        )

    else:

        st.warning(
            "Please submit your Loan Application first "
            "to get a valid Applicant ID."
        )

    # ---------------- MODEL STATUS ----------------

    if not MODEL_AVAILABLE:

        st.error(
            f"ML Model is not available: {MODEL_ERROR}"
        )

    else:

        st.subheader("Applicant Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.selectbox(
                "Gender",
                ["Male", "Female"],
                key="gender"
            )

            st.selectbox(
                "Married",
                ["Yes", "No"],
                key="married"
            )

            st.selectbox(
                "Dependents",
                ["0", "1", "2", "3+"],
                key="dependents"
            )

            st.selectbox(
                "Education",
                ["Graduate", "Not Graduate"],
                key="education"
            )

        with col2:

            st.selectbox(
                "Self Employed",
                ["No", "Yes"],
                key="self_employed"
            )

            st.number_input(
                "Applicant Income (₹)",
                min_value=0,
                value=5000,
                step=500,
                key="applicant_income"
            )

            st.number_input(
                "Coapplicant Income (₹)",
                min_value=0,
                value=0,
                step=500,
                key="coapplicant_income"
            )

            st.number_input(
                "Loan Amount (Thousands)",
                min_value=1,
                max_value=700,
                value=150,
                step=5,
                key="loan_amount"
            )

        with col3:

            st.number_input(
                "Loan Amount Term (Months)",
                min_value=1,
                max_value=480,
                value=360,
                step=12,
                key="loan_term"
            )

            st.selectbox(
                "Credit History",
                [1.0, 0.0],
                format_func=lambda x: (
                    "Good (1)" if x == 1.0
                    else "Bad (0)"
                ),
                key="credit_history"
            )

            st.selectbox(
                "Property Area",
                ["Urban", "Semiurban", "Rural"],
                key="property_area"
            )

        # ---------------- LOAN GUIDELINES ----------------

        with st.expander("📌 Loan Guidelines"):

            st.markdown(
                """
                - Enter correct income information.
                - Provide accurate loan amount.
                - Credit history is an important prediction feature.
                - Check all details before clicking Predict Loan.
                """
            )

        st.divider()

        # ---------------- PREDICT BUTTON ----------------

        st.button(
            "🔍 Predict Loan",
            type="primary",
            use_container_width=True,
            on_click=run_prediction,
            disabled=not bool(application)
        )

        # ---------------- PREDICTION ERROR ----------------

        if st.session_state.prediction_error:

            st.error(
                st.session_state.prediction_error
            )

        # ---------------- PREDICTION RESULT ----------------

        tab1, tab2 = st.tabs(
            ["📋 Application Summary", "🤖 Prediction Result"]
        )

        with tab1:

            if application:

                st.subheader("Applicant Summary")

                col1, col2 = st.columns(2)

                with col1:

                    st.write(
                        "**Applicant ID:**",
                        application["applicant_id"]
                    )

                    st.write(
                        "**Name:**",
                        application["full_name"]
                    )

                    st.write(
                        "**Mobile:**",
                        application["mobile"]
                    )

                with col2:

                    st.write(
                        "**Email:**",
                        application["email"]
                    )

                    st.write(
                        "**City:**",
                        application["city"]
                    )

                    st.write(
                        "**Monthly Income:**",
                        f"₹{application['monthly_income']:,}"
                    )

            else:

                st.info(
                    "No registered applicant found. "
                    "Please submit the Loan Application first."
                )

        with tab2:

            prediction = st.session_state.prediction_result

            if prediction:

                st.subheader("Prediction Result")

                st.write(
                    f"**Applicant ID:** "
                    f"{prediction['applicant_id']}"
                )

                result = prediction["result"]

                if result == "Loan Approved":

                    st.success("🎉 Loan Approved")

                elif result == "Loan Rejected":

                    st.error("❌ Loan Rejected")

                else:

                    st.info(f"Prediction: {result}")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Approval Probability",
                        f"{prediction['approved_probability'] * 100:.2f}%"
                    )

                with col2:

                    st.metric(
                        "Rejection Probability",
                        f"{prediction['rejected_probability'] * 100:.2f}%"
                    )

                st.progress(
                    max(
                        0.0,
                        min(
                            1.0,
                            prediction["approved_probability"]
                        )
                    )
                )

                st.divider()

                # Database save status
                if prediction["database_saved"]:

                    st.success(
                        "Prediction successfully saved in MySQL."
                    )

                else:

                    st.warning(
                        prediction["database_save_error"]
                    )

            else:

                st.info(
                    "Enter applicant details and click Predict Loan."
                )

    # ---------------- CLEAR PREDICTION HISTORY ----------------

    st.divider()

    st.subheader("Manage Prediction History")

    with st.expander("🗑️ Clear Prediction History"):

        st.warning(
            "This action will permanently delete all prediction "
            "records from the prediction_history table. "
            "Applicant records will not be deleted."
        )

        confirm_delete = st.checkbox(
            "I understand and want to delete all prediction records.",
            key="confirm_delete_history"
        )

        if st.button(
            "Confirm Delete",
            disabled=not confirm_delete,
            type="primary"
        ):

            if not DATABASE_AVAILABLE:

                st.error("Database is not available.")

            elif delete_prediction_history is None:

                st.error("Delete function is unavailable.")

            else:

                status = delete_prediction_history()

                if status:

                    st.success(
                        "Prediction history deleted successfully!"
                    )

                    st.session_state.prediction_result = None
                    st.session_state.prediction_error = None

                else:

                    st.error(
                        "Unable to delete prediction history. "
                        "Please check the database connection."
                    )


# =====================================================
# ABOUT PAGE
# =====================================================

elif page == "About":

    st.title("ℹ️ About Loan Prediction System")

    st.write(
        """
        The Loan Prediction System is a Machine Learning
        based application that predicts whether a loan
        application is likely to be approved or rejected.
        """
    )

    st.divider()

    st.subheader("Technologies Used")

    technologies = [
        "Python",
        "Streamlit",
        "Pandas",
        "Scikit-learn",
        "Machine Learning",
        "MySQL",
        "Joblib"
    ]

    for technology in technologies:

        st.write(f"✅ {technology}")

    st.divider()

    st.subheader("Project Purpose")

    st.write(
        """
        This project demonstrates how Machine Learning
        can be integrated with a web application and
        database to support loan prediction.
        """
    )

    st.caption(
        "Note: This application is for educational purposes. "
        "Its prediction is not an official bank loan approval."
    )

    st.divider()

    st.caption(
        "Loan Prediction System | Developed using Python and Streamlit"
    )
