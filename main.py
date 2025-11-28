import requests
import numpy as np
import pandas as pd
API_KEY = 'nEdc1HOFV5EMTaJPwJIJZB9K4SFkIi8G8mcvUDfg'

'''

in this file we will target loading data from 
the US southwest region over every .5 degrees lat/lon 
essentially in the format of a nested for loop

'''



BASE_URL = BASE_URL = "https://developer.nrel.gov/api/nsrdb/v2/solar/psm3-tmy-download.csv"


lat_min, lat_max, lat_step = 30.0, 40.0, 0.5
lon_min, lon_max, lon_step = -120.0, -105.0, 0.5

lats = np.arange(lat_min, lat_max + 1e-6, lat_step)
lons = np.arange(lon_min, lon_max + 1e-6, lon_step)
all_sites = []
for lat in lats:
    for lon in lons: 
        params = {
            "api_key": API_KEY,
            "wkt": f"POINT({lon} {lat})",
            "names": "tmy" ,
            "interval": "60",
            "attributes": "ghi,dhi,dni,wind_speed,air_temperature",
            "leap_day": "false",
            "utc": "false",
            "email": "arjunsudhalkar@gmail.com",
            "affiliation": "Rutgers+University",
            "reason": "class+project",
            "mailing_list": "false",
        }

        r = requests.get(BASE_URL, params=params)

        if r.status_code != 200:
            if r.status_code != 200:
                print("Error for lat", lat, "lon", lon)
                print("URL:", r.url)
                print("Status:", r.status_code)
                print("Body:", r.text)
                raise SystemExit
        text = r.text.splitlines()
        header_idx = next(i for i, line in enumerate(text) if line.startswith("Year,"))
        csv_str = "\n".join(text[header_idx:])
        df = pd.read_csv(StringIO(csv_str))

        df["lat"] = lat
        df["lon"] = lon
        all_sites.append(df)
big_df = pd.concat(all_sites, ignore_index=True)
big_df.to_csv("nsrdb_southwest_2020_hourly.csv", index=False)