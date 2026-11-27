
import requests

LOCATIONS = [
    {"name": "Sion", "lat": 19.0390, "lon": 72.8619},
    {"name": "Kurla", "lat": 19.0726, "lon": 72.8845},
    {"name": "Andheri", "lat": 19.1197, "lon": 72.8464},
    {"name": "Dadar", "lat": 19.0178, "lon": 72.8478},
    {"name": "Hindmata", "lat": 19.0096, "lon": 72.8447},
    {"name": "Chembur", "lat": 19.0522, "lon": 72.8990},
    {"name": "Powai", "lat": 19.1176, "lon": 72.9060},
    {"name": "Vakola", "lat": 19.0810, "lon": 72.8560},
    {"name": "Mithi River", "lat": 19.0830, "lon": 72.8740},
    {"name": "Borivali", "lat": 19.2307, "lon": 72.8567}
]

URL = "https://api.open-meteo.com/v1/forecast"

print("\n===== MUMBAI FLOOD WEATHER MONITOR =====")

for location in LOCATIONS:
    params = {
        "latitude": location["lat"],
        "longitude": location["lon"],
        "current": "temperature_2m,relative_humidity_2m,precipitation,rain,wind_speed_10m",
        "hourly": "precipitation,rain,precipitation_probability",
        "forecast_hours": 6,
        "timezone": "Asia/Kolkata"
    }

    try:
        response = requests.get(URL, params=params, timeout=20)
        response.raise_for_status()

        data = response.json()
        current = data["current"]

        print("\nLocation:", location["name"])
        print("Temperature:", current["temperature_2m"], "°C")
        print("Humidity:", current["relative_humidity_2m"], "%")
        print("Current precipitation:", current["precipitation"], "mm")
        print("Current rain:", current["rain"], "mm")
        print("Wind speed:", current["wind_speed_10m"], "km/h")

    except requests.exceptions.RequestException as error:
        print(location["name"], "- API connection error:", error)
    except (KeyError, ValueError) as error:
        print(location["name"], "- Data error:", error)

print("\n===== WEATHER CHECK COMPLETE =====")
print("Source: Open-Meteo")
