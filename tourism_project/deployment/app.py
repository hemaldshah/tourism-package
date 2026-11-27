import os
import streamlit as st
import pandas as pd
import joblib

# Expand app layout across full screen width
st.set_page_config(page_title="Wellness Tourism Prediction", layout="wide")

# Load the serialized pipeline committed by the CI/CD workflow (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "best_tourismproject_model_v1.joblib")
model = joblib.load(model_path)

# Streamlit UI
st.title("Wellness Tourism Package Prediction App")
st.write("""
This application predicts whether a customer is likely to purchase the **Visit with Us** Wellness Tourism Package.
Enter the customer's demographic and sales interaction details below to generate a prediction.
""")
# --- Customer Demographic Inputs (Rows 1 to 5: 3 fields per row) ---
st.subheader("Customer Demographics & Travel Profile")

# Row 1
col1, col2, col3 = st.columns(3)
with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=36, step=1)
with col2:
    gender = st.selectbox("Gender", ["Female", "Male"])
with col3:
    marital_status = st.selectbox("Marital Status", ["Married", "Single", "Divorced"])

# Row 2
col1, col2, col3 = st.columns(3)
with col1:
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
with col2:
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
with col3:
    monthly_income = st.number_input("Monthly Income", min_value=1000.0, max_value=100000.0, value=22000.0, step=500.0)

# Row 3
col1, col2, col3 = st.columns(3)
with col1:
    city_tier = st.selectbox("City Tier", [1, 2, 3])
with col2:
    passport = st.selectbox("Has Valid Passport?", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
with col3:
    own_car = st.selectbox("Owns a Car?", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")

# Row 4
col1, col2, col3 = st.columns(3)
with col1:
    num_person_visiting = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=3, step=1)
with col2:
    num_children_visiting = st.number_input("Number of Children Visiting", min_value=0, max_value=5, value=1, step=1)
with col3:
    preferred_property_star = st.selectbox("Preferred Hotel Star Rating", [3.0, 4.0, 5.0])

# Row 5
col1, col2, col3 = st.columns(3)
with col1:
    num_trips = st.number_input("Average Annual Trips", min_value=1.0, max_value=30.0, value=3.0, step=1.0)
with col2:
    typeof_contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
with col3:
    product_pitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])

# --- Travel & Sales Pitch Interaction Inputs (Row 6: 3 fields per row) ---
st.subheader("Sales Pitch Interaction Details")

# Row 6
col1, col2, col3 = st.columns(3)
with col1:
    duration_of_pitch = st.number_input("Duration of Pitch (minutes)", min_value=1.0, max_value=130.0, value=14.0, step=1.0)
with col2:
    num_followups = st.number_input("Number of Follow-ups", min_value=1.0, max_value=10.0, value=4.0, step=1.0)
with col3:
    pitch_satisfaction_score = st.selectbox("Pitch Satisfaction Score (1 = Low, 5 = High)", [1, 2, 3, 4, 5], index=2)


# age = st.number_input("Age", min_value=18, max_value=100, value=36, step=1)
# gender = st.selectbox("Gender", ["Female", "Male"])
# marital_status = st.selectbox("Marital Status", ["Married", "Single", "Divorced"])
# occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
# designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
# monthly_income = st.number_input("Monthly Income", min_value=1000.0, max_value=100000.0, value=22000.0, step=500.0)
# city_tier = st.selectbox("City Tier", [1, 2, 3])
# passport = st.selectbox("Has Valid Passport?", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
# own_car = st.selectbox("Owns a Car?", [0, 1], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
# num_person_visiting = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=3, step=1)
# num_children_visiting = st.number_input("Number of Children Visiting", min_value=0, max_value=5, value=1, step=1)
# preferred_property_star = st.selectbox("Preferred Hotel Star Rating", [3.0, 4.0, 5.0])
# num_trips = st.number_input("Average Annual Trips", min_value=1.0, max_value=30.0, value=3.0, step=1.0)
# typeof_contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
# product_pitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])


# # --- Travel & Sales Pitch Interaction Inputs ---
# duration_of_pitch = st.number_input("Duration of Pitch (minutes)", min_value=1.0, max_value=130.0, value=14.0, step=1.0)
# num_followups = st.number_input("Number of Follow-ups", min_value=1.0, max_value=10.0, value=4.0, step=1.0)
# pitch_satisfaction_score = st.selectbox("Pitch Satisfaction Score (1 = Low, 5 = High)", [1, 2, 3, 4, 5], index=2)


# Assemble single-row DataFrame matching the exact raw column names expected by ColumnTransformer
input_data = pd.DataFrame([{
    "Age": age,
    "TypeofContact": typeof_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration_of_pitch,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": num_person_visiting,
    "NumberOfFollowups": num_followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": preferred_property_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": num_trips,
    "Passport": passport,
    "PitchSatisfactionScore": pitch_satisfaction_score,
    "OwnCar": own_car,
    "NumberOfChildrenVisiting": num_children_visiting,
    "Designation": designation,
    "MonthlyIncome": monthly_income,
}])

if st.button("Predict Package Purchase"):
    # Apply your tuned 0.45 classification threshold
    probability = model.predict_proba(input_data)[:, 1][0]
    prediction = 1 if probability >= 0.45 else 0

    st.subheader("Prediction Result:")
    if prediction == 1:
        st.success(f"The model predicts: **Likely to Purchase Wellness Package** (Purchase Probability: **{probability:.1%}**)")
    else:
        st.info(f"The model predicts: **Unlikely to Purchase Wellness Package** (Purchase Probability: **{probability:.1%}**)")
