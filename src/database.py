
import os
import mysql.connector
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Database configuration
DB_CONFIG = {
    "host": os.getenv("DB_HOST"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "database": os.getenv("DB_NAME"),
    "port": int(os.getenv("DB_PORT", 3306))
}


# ---------------- DATABASE CONNECTION ----------------

def get_connection():
    connection = mysql.connector.connect(**DB_CONFIG)
    return connection


# ---------------- SAVE PREDICTION ----------------

def save_prediction(input_data, result, applicant_id):
    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor()

        query = """
            INSERT INTO prediction_history (
                applicant_id,
                applicant_income,
                coapplicant_income,
                loan_amount,
                credit_history,
                prediction,
                prediction_date
            )
            VALUES (%s, %s, %s, %s, %s, %s, NOW())
        """

        values = (
            applicant_id,
            input_data["ApplicantIncome"],
            input_data["CoapplicantIncome"],
            input_data["LoanAmount"],
            input_data["Credit_History"],
            result
        )

        cursor.execute(query, values)
        connection.commit()

        return True

    except Exception as e:
        if connection is not None:
            connection.rollback()

        print("Database save error:", e)
        return False

    finally:
        if cursor is not None:
            cursor.close()

        if connection is not None:
            connection.close()


# ---------------- SAVE APPLICANT ----------------

def save_applicant(applicant_data):

    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor()

        query = """
            INSERT INTO applicants (
                full_name,
                mobile,
                email,
                age,
                city,
                monthly_income,
                loan_amount
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """

        values = (
            applicant_data["full_name"],
            applicant_data["mobile"],
            applicant_data["email"],
            applicant_data["age"],
            applicant_data["city"],
            applicant_data["monthly_income"],
            applicant_data["loan_amount"]
        )

        cursor.execute(query, values)
        connection.commit()

        applicant_id = cursor.lastrowid

        return applicant_id

    except Exception as e:
        if connection is not None:
            connection.rollback()

        print("Applicant save error:", e)
        return False

    finally:
        if cursor is not None:
            cursor.close()

        if connection is not None:
            connection.close()


# ---------------- GET PREDICTION HISTORY ----------------

def get_prediction_history():

    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor(dictionary=True)

        query = """
            SELECT *
            FROM prediction_history
            ORDER BY prediction_date DESC
        """

        cursor.execute(query)

        records = cursor.fetchall()

        return records

    except Exception as e:
        print("Database fetch error:", e)
        return []

    finally:
        if cursor is not None:
            cursor.close()

        if connection is not None:
            connection.close()
# ---------------- DELETE PREDICTION HISTORY ----------------

def delete_prediction_history():

    connection = None
    cursor = None

    try:
        connection = get_connection()
        cursor = connection.cursor()

        query = "DELETE FROM prediction_history"

        cursor.execute(query)
        connection.commit()

        return True

    except Exception as e:
        if connection is not None:
            connection.rollback()

        print("Delete history error:", e)
        return False

    finally:
        if cursor is not None:
            cursor.close()

        if connection is not None:
            connection.close()