from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load the pre-trained model
model = joblib.load('apsrtc_revenue.sav')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from request
        data = request.get_json(force=True)
        
        # Convert data into DataFrame to match model input features shape/names
        # Features: ['capacity', 'passengers', 'occupancy_rate', 'distance_km', 
        #            'fare_per_passenger', 'fuel_consumed_liters', 'month', 'day_of_week']
        df_input = pd.DataFrame([data])
        
        # Make prediction
        prediction = model.predict(df_input)[0]
        
        return jsonify({
            'status': 'success',
            'predicted_revenue': float(prediction)
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
