CREATE DATABASE loan_prediction_system;
SHOW DATABASES;
USE loan_prediction_system;
CREATE TABLE prediction_history (
    id INT AUTO_INCREMENT PRIMARY KEY,
    applicant_income FLOAT,
    coapplicant_income FLOAT,
    loan_amount FLOAT,
    credit_history FLOAT,
    prediction VARCHAR(50),
    prediction_date DATETIME
);
SHOW TABLES;
DESCRIBE prediction_history;
SELECT * FROM prediction_history
SELECT COUNT(*) AS total_predictions FROM prediction_history

CREATE TABLE applicants (
    applicant_id INT AUTO_INCREMENT PRIMARY KEY,
    full_name VARCHAR(100) NOT NULL,
    mobile VARCHAR(15) NOT NULL,
    email VARCHAR(100),
    age INT,
    city VARCHAR(100),
    monthly_income DECIMAL(12,2),
    loan_amount DECIMAL(12,2),
    registration_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
DESCRIBE applicants;
SELECT * FROM applicants;
ALTER TABLE prediction_history
ADD COLUMN applicant_id INT NULL AFTER id;
ALTER TABLE prediction_history
ADD CONSTRAINT fk_prediction_applicant
FOREIGN KEY (applicant_id)
REFERENCES applicants(applicant_id)
ON DELETE SET NULL
ON UPDATE CASCADE;