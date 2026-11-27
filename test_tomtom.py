
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("TOMTOM_API_KEY")

if not API_KEY:
    print("ERROR: API key .env file mein nahi mili.")
    exit()

# Andheri, Mumbai
latitude = 19.1197
longitude = 72.8464

url = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"

params = {
    "key": API_KEY,
    "point": f"{latitude},{longitude}",
    "unit": "KMPH"
}

try:
    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()

    data = response.json()["flowSegmentData"]

    current = data["currentSpeed"]
    freeflow = data["freeFlowSpeed"]

    if freeflow == 0:
        congestion = 0
    else:
        congestion = round((1 - current / freeflow) * 100, 2)

    print("\n===== MUMBAI LIVE TRAFFIC =====")
    print("Location: Andheri, Mumbai")
    print("Current Speed:", current, "km/h")
    print("Free Flow Speed:", freeflow, "km/h")
    print("Congestion:", congestion, "%")
    print("Road Closure:", data["roadClosure"])
    print("Confidence:", data["confidence"])

except requests.exceptions.RequestException as e:
    print("API connection error:", e)
except (KeyError, ValueError) as e:
    print("Unexpected API response:", e)
