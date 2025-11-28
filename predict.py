import pandas as pd
import joblib
import requests
import json
from datetime import date, timedelta

# This script uses the trained model to make predictions on new data.

def fetch_climatology_data(latitude, longitude):
    """
    Fetches monthly climatology data from the NASA POWER API.

    Args:
        latitude (float): Latitude of the location.
        longitude (float): Longitude of the location.

    Returns:
        dict: The JSON response from the API.
    """
    base_url = "https://power.larc.nasa.gov/api/temporal/climatology/point"
    params = {
        "parameters": "WS10M,T2M",
        "community": "RE",
        "longitude": longitude,
        "latitude": latitude,
        "format": "JSON",
        "temporal_average": "MONTHLY"
    }

    response = requests.get(base_url, params=params)

    if response.status_code == 200:
        return response.json()
    else:
        response.raise_for_status()

def prepare_prediction_data(data):
    """Prepares the climatology data for prediction for the next year."""
    parameters = data['properties']['parameter']
    ws10m = parameters['WS10M']
    t2m = parameters['T2M']

    records = []
    start_date = date.today()
    for i in range(366):
        current_date = start_date + timedelta(days=i)
        month_index = current_date.month - 1
        
        # Get the monthly average from the climatology data
        # The keys are JAN, FEB, etc.
        month_str = current_date.strftime('%b').upper()
        ws10m_val = ws10m.get(month_str, -999.0)
        t2m_val = t2m.get(month_str, -999.0)

        records.append({
            "date": current_date,
            "ws10m": ws10m_val,
            "t2m": t2m_val,
            "month": current_date.month,
            "day_of_year": current_date.timetuple().tm_yday
        })
    
    return pd.DataFrame(records)

def predict_radiation(model, data):
    """Makes predictions on the prepared data."""
    features = ['month', 'day_of_year', 'ws10m', 't2m']
    return model.predict(data[features])

def get_recommendation(predictions):
    """Provides a recommendation based on the average predicted radiation."""
    average_radiation = predictions.mean()
    # Threshold is based on the average of the training data
    threshold = 5.7 
    
    print(f"\nAverage predicted solar radiation for the next year: {average_radiation:.2f} kW-hr/m^2/day")

    if average_radiation > threshold:
        return "Recommendation: This location shows high potential for solar energy generation. It is recommended to consider it for solar panel installation."
    else:
        return "Recommendation: This location shows moderate to low potential for solar energy generation. Further analysis is recommended before deploying solar panels."


if __name__ == "__main__":
    # Example usage:
    # Predict solar radiation for a location.
    lat = 34.0522  # Los Angeles
    lon = -118.2437
    model_filename = "solar_radiation_model.joblib"

    try:
        # Load the model
        model = joblib.load(model_filename)
        print(f"Successfully loaded model from {model_filename}.")

        # Fetch future data
        climatology_data_json = fetch_climatology_data(lat, lon)
        print(f"Successfully fetched climatology data for {lat}, {lon}.")

        # Prepare data for prediction
        prediction_df = prepare_prediction_data(climatology_data_json)
        print("\nData prepared for prediction (first 5 rows):")
        print(prediction_df.head())

        # Make predictions
        predictions = predict_radiation(model, prediction_df)
        prediction_df['predicted_radiation'] = predictions

        print("\nPredictions for the next 5 days:")
        print(prediction_df[['date', 'predicted_radiation']].head())

        # Get recommendation
        recommendation = get_recommendation(predictions)
        print(f"\n{recommendation}")


    except FileNotFoundError:
        print(f"Error: Model file '{model_filename}' not found. Please run train.py first.")
    except requests.exceptions.RequestException as e:
        print(f"Error fetching data: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")
