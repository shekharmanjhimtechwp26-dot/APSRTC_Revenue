import streamlit as st
import sklearn
import numpy as np
import sys

st.write("Python Version:", sys.version)
st.write("Scikit-learn Version:", sklearn.__version__)
st.write("NumPy Version:", np.__version__)
import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Set page configuration
st.set_page_config(
    page_title="APSRTC Revenue Predictor",
    page_icon="🚌",
    layout="centered"
)

# Load the pre-trained model
@st.cache_resource
def load_model():
    return joblib.load('apsrtc_revenue.sav')

model = load_model()

st.title("🚌 APSRTC Revenue Prediction App")
st.write("Enter the bus trip details below to predict the estimated revenue.")

# Create input form for user inputs
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        capacity = st.number_input("Bus Capacity", min_value=1, max_value=100, value=50, step=1)
        passengers = st.number_input("Passengers Count", min_value=0, max_value=100, value=30, step=1)
        occupancy_rate = st.number_input("Occupancy Rate (%)", min_value=0.0, max_value=100.0, value=60.0, step=0.1)
        distance_km = st.number_input("Distance (km)", min_value=0.0, max_value=2000.0, value=300.0, step=0.5)

    with col2:
        fare_per_passenger = st.number_input("Fare per Passenger (₹)", min_value=0.0, max_value=5000.0, value=500.0, step=10.0)
        fuel_consumed_liters = st.number_input("Fuel Consumed (Liters)", min_value=0.0, max_value=500.0, value=75.0, step=0.5)
        month = st.slider("Month of the Trip", min_value=1, max_value=12, value=6)
        day_of_week = st.slider("Day of Week (Monday=1, Sunday=7)", min_value=1, max_value=7, value=3)

    submit_button = st.form_submit_button("Predict Revenue")

if submit_button:
    # Create input dictionary reflecting the exact feature names of the training set
    input_data = {
        'capacity': capacity,
        'passengers': passengers,
        'occupancy_rate': occupancy_rate,
        'distance_km': distance_km,
        'fare_per_passenger': fare_per_passenger,
        'fuel_consumed_liters': fuel_consumed_liters,
        'month': month,
        'day_of_week': day_of_week
    }
    
    # Convert to DataFrame to support model structure
    input_df = pd.DataFrame([input_data])
    
    # Make prediction
    try:
        prediction = model.predict(input_df)[0]
        st.success(f"### Estimated Revenue: ₹{prediction:,.2f}")
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
