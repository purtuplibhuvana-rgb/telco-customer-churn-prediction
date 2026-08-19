import streamlit as st
import pandas as pd
import numpy as np
import joblib


# ---------------------------------------
# Load model and feature columns
# ---------------------------------------

model = joblib.load("final_churn_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")


# ---------------------------------------
# Preprocessing
# ---------------------------------------

def preprocess_customer(customer):

    X_new = customer.copy()

    # Missing values
    X_new["Offer"] = X_new["Offer"].fillna("No Offer")
    X_new["Internet Type"] = X_new["Internet Type"].fillna("No Internet")

    # Age group
    X_new["Age_group"] = pd.cut(
        X_new["Age"],
        bins=[19, 25, 60, 80],
        labels=["Young Adult", "Adult", "Senior"],
        include_lowest=True
    )

    # Service encoding
    service_cols = [
        "Phone Service",
        "Multiple Lines",
        "Internet Service",
        "Online Backup",
        "Device Protection Plan",
        "Premium Tech Support",
        "Streaming TV",
        "Streaming Movies",
        "Streaming Music",
        "Unlimited Data"
    ]

    X_new[service_cols] = X_new[service_cols].replace({
        "Yes": 1,
        "No": 0,
        "No internet service": 0,
        "No phone service": 0
    }).astype(int)

    X_new["Service_Count"] = X_new[service_cols].sum(axis=1)

    # Loyalty
    X_new["Loyalty_Level"] = pd.cut(
        X_new["Tenure in Months"],
        bins=[0, 12, 36, 72],
        labels=[
            "New Customer",
            "Regular Customer",
            "Loyal Customer"
        ],
        include_lowest=True
    )

    # Monthly charge category
    X_new["Monthly_Charge_Category"] = pd.cut(
        X_new["Monthly Charge"],
        bins=[18.25, 35.50, 89.85, 118.75],
        labels=["Low", "Medium", "High"],
        include_lowest=True
    )

    # Contract risk
    X_new["Contract_Risk"] = X_new["Contract"].map({
        "Month-to-Month": "High Risk",
        "One Year": "Medium Risk",
        "Two Year": "Low Risk"
    })

    # Revenue per month
    X_new["Revenue_Per_Month"] = np.where(
        X_new["Tenure in Months"] == 0,
        0,
        X_new["Total Revenue"] / X_new["Tenure in Months"]
    )

    # Protection score
    protection_cols = [
        "Online Security",
        "Online Backup",
        "Device Protection Plan",
        "Premium Tech Support"
    ]

    X_new[protection_cols] = X_new[protection_cols].replace({
        "Yes": 1,
        "No": 0,
        "No internet service": 0,
        "No phone service": 0
    }).astype(int)

    X_new["protection_score"] = X_new[protection_cols].sum(axis=1)

    # Streaming score
    streaming_cols = [
        "Streaming TV",
        "Streaming Movies",
        "Streaming Music"
    ]

    X_new[streaming_cols] = X_new[streaming_cols].replace({
        "Yes": 1,
        "No": 0,
        "No internet service": 0,
        "No phone service": 0
    }).astype(int)

    X_new["streaming_Score"] = X_new[streaming_cols].sum(axis=1)

    # Family size
    X_new["Married_Size"] = X_new["Married"].map({
        "Yes": 2,
        "No": 1
    }).astype(int)

    X_new["Family_Size"] = (
        X_new["Married_Size"] +
        X_new["Number of Dependents"]
    )

    X_new = X_new.drop(columns=["Married_Size"])

    # Revenue per service
    X_new["Revenue_Per_Service"] = np.where(
        X_new["Service_Count"] == 0,
        0,
        X_new["Total Revenue"] / X_new["Service_Count"]
    )

    # Upgrade candidate
    X_new["Upgrade_Candidate"] = 0

    X_new.loc[
        (X_new["Tenure in Months"] >= 24) &
        (X_new["Contract"] != "Two Year"),
        "Upgrade_Candidate"
    ] = 1

    # Binary encoding
    binary_cols = [
        "Gender",
        "Under 30",
        "Senior Citizen",
        "Married",
        "Dependents",
        "Referred a Friend",
        "Phone Service",
        "Multiple Lines",
        "Internet Service",
        "Paperless Billing"
    ]

    X_new[binary_cols] = X_new[binary_cols].replace({
        "Male": 0,
        "Female": 1,
        "Yes": 1,
        "No": 0,
        "No internet service": 0,
        "No phone service": 0
    }).astype(int)

    # Mappings
    X_new["Age_group"] = X_new["Age_group"].map({
        "Young Adult": 0,
        "Adult": 1,
        "Senior": 2
    })

    X_new["Loyalty_Level"] = X_new["Loyalty_Level"].map({
        "New Customer": 0,
        "Regular Customer": 1,
        "Loyal Customer": 2
    })

    X_new["Monthly_Charge_Category"] = X_new[
        "Monthly_Charge_Category"
    ].map({
        "Low": 0,
        "Medium": 1,
        "High": 2
    })

    X_new["Contract_Risk"] = X_new["Contract_Risk"].map({
        "High Risk": 0,
        "Medium Risk": 1,
        "Low Risk": 2
    })

    # One-hot encoding
    one_hot_cols = [
        "City",
        "Internet Type",
        "Payment Method",
        "Offer",
        "Contract"
    ]

    X_new = pd.get_dummies(
        X_new,
        columns=one_hot_cols,
        drop_first=True,
        dtype=int
    )

    # Match training feature structure
    X_new = X_new.reindex(
        columns=feature_columns,
        fill_value=0
    )

    return X_new


# ---------------------------------------
# Streamlit UI
# ---------------------------------------

st.set_page_config(
    page_title="Telco Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("Telco Customer Churn Prediction")
st.write(
    "Predict whether a customer is likely to churn "
    "based on their demographic, service, contract, "
    "and billing information."
)

# ---------------------------------------
# Customer Input Form
# ---------------------------------------

st.header("Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input(
        "Age",
        min_value=19,
        max_value=80,
        value=35
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        ["Yes", "No"]
    )

    married = st.selectbox(
        "Married",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

    number_of_dependents = st.number_input(
        "Number of Dependents",
        min_value=0,
        max_value=10,
        value=0
    )

with col2:
    tenure = st.number_input(
        "Tenure in Months",
        min_value=0,
        max_value=72,
        value=12
    )

    contract = st.selectbox(
        "Contract",
        ["Month-to-Month", "One Year", "Two Year"]
    )

    monthly_charge = st.number_input(
        "Monthly Charge",
        min_value=0.0,
        value=70.0
    )

    total_revenue = st.number_input(
        "Total Revenue",
        min_value=0.0,
        value=monthly_charge * max(tenure, 1)
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["Yes", "No"]
    )

    internet_type = st.selectbox(
        "Internet Type",
        ["DSL", "Fiber Optic", "Cable", "No Internet"]
    )

with col3:
    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Bank Withdrawal",
            "Credit Card",
            "Mailed Check",
            "Electronic Check"
        ]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    offer = st.selectbox(
        "Offer",
        ["No Offer", "Offer A", "Offer B", "Offer C", "Offer D", "Offer E"]
    )

    city = st.text_input(
        "City",
        value="Los Angeles"
    )

    st.subheader("Services")

col1, col2, col3 = st.columns(3)

with col1:
    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

    device_protection = st.selectbox(
        "Device Protection Plan",
        ["Yes", "No", "No internet service"]
    )

    premium_support = st.selectbox(
        "Premium Tech Support",
        ["Yes", "No", "No internet service"]
    )

with col2:
    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )

    streaming_music = st.selectbox(
        "Streaming Music",
        ["Yes", "No", "No internet service"]
    )

    unlimited_data = st.selectbox(
        "Unlimited Data",
        ["Yes", "No", "No internet service"]
    )

with col3:
    referred_friend = st.selectbox(
        "Referred a Friend",
        ["Yes", "No"]
    )

    under_30 = st.selectbox(
        "Under 30",
        ["Yes", "No"]
    )

    customer = pd.DataFrame([{
    "Age": age,
    "Gender": gender,
    "Senior Citizen": senior_citizen,
    "Married": married,
    "Dependents": dependents,
    "Number of Dependents": number_of_dependents,
    "Tenure in Months": tenure,
    "Contract": contract,
    "Monthly Charge": monthly_charge,
    "Total Revenue": total_revenue,
    "Internet Service": internet_service,
    "Internet Type": internet_type,
    "Phone Service": phone_service,
    "Multiple Lines": multiple_lines,
    "Payment Method": payment_method,
    "Paperless Billing": paperless_billing,
    "Offer": offer,
    "City": city,
    "Online Security": online_security,
    "Online Backup": online_backup,
    "Device Protection Plan": device_protection,
    "Premium Tech Support": premium_support,
    "Streaming TV": streaming_tv,
    "Streaming Movies": streaming_movies,
    "Streaming Music": streaming_music,
    "Unlimited Data": unlimited_data,
    "Referred a Friend": referred_friend,
    "Under 30": under_30
}])

    # ---------------------------------------
# Prediction
# ---------------------------------------

st.divider()

if st.button("Predict Churn", type="primary"):

    try:
        X_new = preprocess_customer(customer)

        prediction = model.predict(X_new)[0]
        probability = model.predict_proba(X_new)[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("Customer is likely to churn")
        else:
            st.success("Customer is likely to stay")

        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")