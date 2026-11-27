
import requests

LOCATIONS = [
    {"name": "Andheri", "lat": 19.1197, "lon": 72.8464},
    {"name": "Bandra", "lat": 19.0596, "lon": 72.8295},
    {"name": "Dadar", "lat": 19.0178, "lon": 72.8478},
    {"name": "Kurla", "lat": 19.0726, "lon": 72.8845},
    {"name": "Borivali", "lat": 19.2307, "lon": 72.8567},
    {"name": "Sion", "lat": 19.0390, "lon": 72.8619},
    {"name": "Chembur", "lat": 19.0522, "lon": 72.8990},
    {"name": "Powai", "lat": 19.1176, "lon": 72.9060},
    {"name": "Colaba", "lat": 18.9067, "lon": 72.8147},
    {"name": "Worli", "lat": 19.0176, "lon": 72.8150}
]

URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

print("\n===== MUMBAI AIR QUALITY MONITOR =====")

for location in LOCATIONS:
    params = {
        "latitude": location["lat"],
        "longitude": location["lon"],
        "current": (
            "european_aqi,us_aqi,pm10,pm2_5,"
            "carbon_monoxide,nitrogen_dioxide,"
            "sulphur_dioxide,ozone"
        ),
        "timezone": "Asia/Kolkata"
    }

    try:
        response = requests.get(URL, params=params, timeout=20)
        response.raise_for_status()

        data = response.json()
        current = data["current"]

        print("\nLocation:", location["name"])
        print("Time:", current["time"])
        print("European AQI:", current.get("european_aqi"))
        print("US AQI:", current.get("us_aqi"))
        print("PM2.5:", current.get("pm2_5"), "µg/m³")
        print("PM10:", current.get("pm10"), "µg/m³")
        print("CO:", current.get("carbon_monoxide"), "µg/m³")
        print("NO2:", current.get("nitrogen_dioxide"), "µg/m³")
        print("SO2:", current.get("sulphur_dioxide"), "µg/m³")
        print("Ozone:", current.get("ozone"), "µg/m³")

    except requests.exceptions.RequestException as error:
        print(location["name"], "- API Error:", error)
    except (KeyError, ValueError) as error:
        print(location["name"], "- Data Error:", error)

print("\n===== AIR QUALITY CHECK COMPLETE =====")
print("Source: Open-Meteo / CAMS")
