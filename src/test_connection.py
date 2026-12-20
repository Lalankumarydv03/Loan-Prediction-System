
from database import get_connection

try:
    connection = get_connection()

    if connection.is_connected():
        print("MySQL connected successfully!")

        print("Database:", connection.database)

    connection.close()

except Exception as e:
    print("MySQL connection failed:", e)
