import requests
import json
import pandas as pd
import time
import numpy as np

# This script will fetch data from the NASA POWER API
# and save it to a CSV file.

def fetch_nasa_power_data(latitude, longitude, start_date, end_date):
    """
    Fetches daily solar and meteorological data from the NASA POWER API.

    Args:
        latitude (float): Latitude of the location.
        longitude (float): Longitude of the location.
        start_date (str): Start date in YYYYMMDD format.
        end_date (str): End date in YYYYMMDD format.

    Returns:
        dict: The JSON response from the API.
    """
    base_url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        "parameters": "ALLSKY_SFC_SW_DWN,WS10M,T2M",
        "community": "RE",
        "longitude": longitude,
        "latitude": latitude,
        "start": start_date,
        "end": end_date,
        "format": "JSON"
    }

    response = requests.get(base_url, params=params)

    if response.status_code == 200:
        return response.json()
    else:
        response.raise_for_status()

def convert_to_dataframe(data, lat, lon):
    """Converts the JSON data to a pandas DataFrame."""
    parameters = data.get('properties', {}).get('parameter', {})
    allsky = parameters.get('ALLSKY_SFC_SW_DWN', {})
    ws10m = parameters.get('WS10M', {})
    t2m = parameters.get('T2M', {})

    records = []
    for date_str, allsky_val in allsky.items():
        ws10m_val = ws10m.get(date_str, -999.0)
        t2m_val = t2m.get(date_str, -999.0)
        
        # Convert date from YYYYMMDD to YYYY-MM-DD
        date_obj = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"

        records.append({
            "latitude": lat,
            "longitude": lon,
            "date": date_obj,
            "allsky_sfc_sw_dwn": allsky_val,
            "ws10m": ws10m_val,
            "t2m": t2m_val
        })
    
    return pd.DataFrame(records)

if __name__ == "__main__":
    # Fetch data for a grid of locations in the US Southwest
    # for the year 2022 and save it to a CSV file.
    
    lat_min, lat_max, lat_step = 20, 40, 1
    lon_min, lon_max, lon_step = -120, -105, 1

    lats = np.arange(lat_min, lat_max + 1, lat_step)
    lons = np.arange(lon_min, lon_max + 1, lon_step)
    
    start = "20220101"
    end = "20221231"
    output_filename = "solar_radiation_data.csv"
    
    all_sites_data = []

    for lat in lats:
        for lon in lons:
            try:
                # Fetch data
                data = fetch_nasa_power_data(lat, lon, start, end)
                print(f"Successfully fetched data for lat={lat}, lon={lon}.")

                # Convert to DataFrame
                df = convert_to_dataframe(data, lat, lon)
                if not df.empty:
                    all_sites_data.append(df)

                # Add a small delay to avoid overwhelming the API
                time.sleep(0.5)

            except requests.exceptions.RequestException as e:
                print(f"Error fetching data for lat={lat}, lon={lon}: {e}")
            except Exception as e:
                print(f"An error occurred for lat={lat}, lon={lon}: {e}")

    if all_sites_data:
        # Concatenate all DataFrames and save to CSV
        big_df = pd.concat(all_sites_data, ignore_index=True)
        big_df.to_csv(output_filename, index=False)
        print(f"\nSuccessfully saved all data to {output_filename}.")
    else:
        print("\nNo data was fetched. The output file was not created.")