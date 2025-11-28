import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# This script trains a linear regression model to predict solar radiation.

def train_model(filename="solar_radiation_data.csv"):
    """
    Loads the data, trains a model, evaluates it, and saves it.

    Args:
        filename (str): The name of the CSV file to load.
    """
    # Load the data
    try:
        df = pd.read_csv(filename)
        print(f"Successfully loaded {filename}.")
    except FileNotFoundError:
        print(f"Error: {filename} not found. Please run data_retrieval.py first.")
        return

    # Prepare the data
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.month
    df['day_of_year'] = df['date'].dt.dayofyear

    features = ['month', 'day_of_year', 'ws10m', 't2m']
    target = 'allsky_sfc_sw_dwn'

    X = df[features]
    y = df[target]

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print("Data split into training and testing sets.")

    # Train the model
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("Model trained successfully.")

    # Evaluate the model
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\nModel Evaluation:")
    print(f"Mean Squared Error: {mse:.2f}")
    print(f"R-squared: {r2:.2f}")

    # Save the model
    model_filename = "solar_radiation_model.joblib"
    joblib.dump(model, model_filename)
    print(f"\nModel saved to {model_filename}.")

if __name__ == "__main__":
    train_model()
