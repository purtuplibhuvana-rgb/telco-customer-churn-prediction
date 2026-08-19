# Telco Customer Churn Prediction

A machine learning project that predicts whether a telecommunications customer is likely to churn based on customer demographics, account information, services, contract details, and billing behavior.

## Project Overview

Customer churn is a major business problem for telecommunications companies because retaining existing customers is generally more cost-effective than acquiring new ones.

This project develops an end-to-end machine learning solution to identify customers who are at risk of churning. The project covers the complete workflow from data exploration and preprocessing to model development, evaluation, and deployment through a Streamlit web application.

## Objectives

- Analyze customer characteristics and identify factors associated with churn.
- Clean and preprocess the customer dataset.
- Engineer relevant features for machine learning.
- Train and compare multiple classification models.
- Select and train the final model.
- Build a prediction pipeline for new customer data.
- Deploy the model through an interactive Streamlit application.

## Dataset

The project uses the Telco Customer Churn dataset containing customer demographic, service, contract, and billing information.

- **Rows:** 7,043
- **Original features:** 50
- **Target variable:** `Churn Label`

### Target Distribution

| Churn | Customers |
|---|---:|
| No | 5,174 |
| Yes | 1,869 |

The dataset has a churn rate of approximately **26.54%**, indicating a moderately imbalanced target variable.

## Project Workflow

The project follows an end-to-end machine learning workflow:

1. Business Understanding
2. Exploratory Data Analysis
3. Data Cleaning
4. Feature Engineering
5. Categorical Encoding
6. Train-Test Split
7. Model Training
8. Model Evaluation
9. Model Comparison
10. Final Model Selection
11. Model Serialization
12. Prediction Pipeline Development
13. Streamlit Application Development
14. Deployment

## Data Preprocessing

The preprocessing stage includes:

- Handling missing values
- Removing irrelevant and leakage-prone columns
- Creating meaningful derived features
- Converting categorical variables into numerical representations
- Ensuring consistent feature ordering between training and prediction
- Preparing the final feature set required by the trained model

The same preprocessing logic is applied to new customer data before generating predictions.

## Machine Learning Models

The following classification models were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest

After comparing the models, the final Random Forest model was selected for deployment.

The final model was trained using the selected hyperparameters and saved using `joblib`.

## Final Model

The deployed model is a:

**Random Forest Classifier**

The model and feature information required for prediction are stored as serialized files:

```text
final_churn_model.pkl
feature_columns.pkl
````

## Prediction Pipeline

For a new customer, the application:

```text
Customer Input
      ↓
Data Preparation
      ↓
Feature Engineering
      ↓
Encoding / Transformation
      ↓
Feature Alignment
      ↓
Random Forest Model
      ↓
Churn Prediction
      ↓
Churn Probability
```

The application returns:

* Churn prediction
* Probability of churn

## Streamlit Application

The project includes an interactive Streamlit application where users can enter customer information such as:

* Age
* Tenure
* Gender
* Contract
* Monthly Charges
* Payment Method
* Internet Service
* Customer Services
* Billing Information
* Other relevant customer attributes

The application processes the submitted information and displays the predicted churn outcome and churn probability.

## Project Structure

```text
telco-customer-churn-prediction/
│
├── app.py
├── final_churn_model.pkl
├── feature_columns.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## Technologies Used

### Programming Language

* Python

### Data Analysis

* Pandas
* NumPy

### Data Visualization

* Matplotlib
* Seaborn

### Machine Learning

* Scikit-learn

### Model Serialization

* Joblib

### Deployment

* Streamlit
* Streamlit Community Cloud

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/telco-customer-churn-prediction.git
```

Navigate to the project directory:

```bash
cd telco-customer-churn-prediction
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application Locally

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## Deployment

The application can be deployed using Streamlit Community Cloud by connecting the GitHub repository and selecting `app.py` as the main application file.

## Example Prediction

The application provides an output similar to:

```text
Prediction Result

Customer is likely to churn

Churn Probability: 62.01%
```

The probability represents the model's estimated likelihood that the customer belongs to the churn class.

## Key Learnings

This project provided practical experience with:

* End-to-end machine learning workflows
* Exploratory data analysis
* Data cleaning and feature engineering
* Categorical encoding
* Classification algorithms
* Model evaluation and comparison
* Random Forest modeling
* Model serialization
* Building prediction pipelines
* Streamlit application development
* Machine learning deployment

## Future Improvements

Potential improvements include:

* Cross-validation and additional hyperparameter optimization
* Threshold optimization based on business objectives
* Model explainability using SHAP
* Monitoring model performance after deployment
* Automated retraining pipelines
* Integration with a database or production API
* Adding customer retention recommendations based on predicted churn risk

## Author

**Bhuvana P**

GitHub: [https://github.com/YOUR_USERNAME](https://github.com/YOUR_USERNAME)

LinkedIn: [https://www.linkedin.com/in/bhuvana-p-a585962a0](https://www.linkedin.com/in/bhuvana-p-a585962a0)


