# 🏦 Loan Prediction System

A Machine Learning-based Loan Prediction System built using **Python, Streamlit, MySQL, and Scikit-learn**. This application predicts whether a loan application is likely to be approved or rejected based on applicant information.

## 🚀 Project Overview

The Loan Prediction System helps analyze applicant details and predict loan approval status using a trained Machine Learning model.

The application provides an interactive interface where users can submit applicant information, get predictions, and store prediction records in a MySQL database.

## ✨ Features

- **Loan Prediction:** Predict loan approval or rejection using a trained ML model.
- **Interactive Dashboard:** User-friendly interface developed with Streamlit.
- **Applicant Management:** Collect and store applicant information.
- **MySQL Integration:** Store applicant and prediction records in a database.
- **Prediction History:** View previously saved prediction records.
- **Data Analysis:** Explore the loan dataset through an EDA dashboard.
- **Model Evaluation:** Evaluate model performance using accuracy, confusion matrix, and classification metrics.
- **Prediction Probability:** Display approval and rejection probabilities.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Web application |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| MySQL | Database management |
| Joblib | Model serialization |
| Git & GitHub | Version control |

## 📂 Project Structure

```text
Loan-Prediction-System/
│
├── app.py
├── data/
│   └── loan_data.csv
│
├── models/
│   └── loan_model.pkl
│
├── pages/
│   ├── eda.py
│   ├── model_evaluation.py
│   └── prediction_history.py
│
├── src/
│   ├── database.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── decision_tree.py
│   ├── random_forest.py
│   ├── save_model.py
│   ├── predict.py
│   └── test_connection.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Lalankumarydv03/Loan-Prediction-System.git
```

### 2. Navigate to the Project Directory

```bash
cd Loan-Prediction-System
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure MySQL Database

- Install and start MySQL.
- Create the required database and tables.
- Configure your database credentials in a `.env` file.

Example `.env` configuration:

```env
DB_HOST=localhost
DB_USER=root
DB_PASSWORD=your_password
DB_NAME=loan_prediction_db
DB_PORT=3306
```

**Important:** Never upload your `.env` file or database passwords to GitHub.

### 7. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🤖 Machine Learning

The project explores multiple classification algorithms, including:

- Logistic Regression
- Decision Tree
- Random Forest

The trained model is saved using Joblib and used to generate predictions.

## 📊 Model Evaluation

Model performance is evaluated using:

- Accuracy Score
- Confusion Matrix
- Precision
- Recall
- F1-Score
- Classification Report

## 🗄️ Database

MySQL is used to manage:

- Applicant information
- Loan prediction results
- Prediction records and timestamps

## 📸 Application Screenshots

Add your application screenshots here:

```markdown
![Home Page](screenshots/home.png)
![Loan Application](screenshots/application.png)
![Prediction Result](screenshots/prediction.png)
```

## 🔗 GitHub Repository

[Loan Prediction System](https://github.com/Lalankumarydv03/Loan-Prediction-System)

## 👨‍💻 Author

**Lalan Kumar**

- GitHub: [Lalankumarydv03](https://github.com/Lalankumarydv03)
- LinkedIn: [Lalan Kumar](https://www.linkedin.com/in/lalan-kumar-046495335/)

---

⭐ If you find this project useful, consider giving it a star!
