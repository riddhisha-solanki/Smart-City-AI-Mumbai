
from flask import Flask, render_template, request
import joblib
import os
import requests
import csv
import uuid
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

app = Flask(__name__)

load_dotenv()
TOMTOM_API_KEY = os.getenv("TOMTOM_API_KEY")

MODEL_PATH = Path("models/traffic_model.pkl")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

MUMBAI_LOCATIONS = {
    "Andheri": (19.1197, 72.8464),
    "Bandra": (19.0596, 72.8295),
    "Dadar": (19.0178, 72.8478),
    "Kurla": (19.0726, 72.8845),
    "Borivali": (19.2307, 72.8567)
}

FLOOD_LOCATIONS = {
    "Sion": (19.0390, 72.8619),
    "Kurla": (19.0726, 72.8845),
    "Andheri": (19.1197, 72.8464),
    "Dadar": (19.0178, 72.8478),
    "Hindmata": (19.0096, 72.8447),
    "Chembur": (19.0522, 72.8990),
    "Powai": (19.1176, 72.9060),
    "Vakola": (19.0810, 72.8560),
    "Mithi River": (19.0830, 72.8740),
    "Borivali": (19.2307, 72.8567)
}

AIR_QUALITY_LOCATIONS = {
    "Andheri": (19.1197, 72.8464),
    "Bandra": (19.0596, 72.8295),
    "Dadar": (19.0178, 72.8478),
    "Kurla": (19.0726, 72.8845),
    "Borivali": (19.2307, 72.8567),
    "Sion": (19.0390, 72.8619),
    "Chembur": (19.0522, 72.8990),
    "Powai": (19.1176, 72.9060),
    "Colaba": (18.9067, 72.8147),
    "Worli": (19.0176, 72.8150)
}


@app.route("/")
def home():
    return render_template("index.html")


# 1. Traffic ML Prediction
@app.route("/traffic", methods=["GET", "POST"])
def traffic():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            if model is None:
                raise ValueError("Traffic ML model not found.")

            features = [[
                int(request.form.get("hour", 9)),
                int(request.form.get("day", 1)),
                int(request.form.get("vehicles", 1200)),
                float(request.form.get("speed", 25)),
                float(request.form.get("rainfall", 5)),
                int(request.form.get("capacity", 1000))
            ]]

            prediction = model.predict(features)[0]

        except Exception as e:
            error = str(e)

    return render_template(
        "traffic.html",
        prediction=prediction,
        error=error
    )


# 2. Live Traffic - TomTom
@app.route("/traffic-live")
def traffic_live():
    traffic_data = []

    for name, (lat, lon) in MUMBAI_LOCATIONS.items():
        try:
            if not TOMTOM_API_KEY:
                raise ValueError("TomTom API key missing in .env")

            response = requests.get(
                "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json",
                params={"point": f"{lat},{lon}", "key": TOMTOM_API_KEY},
                timeout=15
            )
            response.raise_for_status()

            flow = response.json()["flowSegmentData"]
            current = flow.get("currentSpeed", 0)
            free = flow.get("freeFlowSpeed", 0)

            congestion = round((1 - current / free) * 100, 1) if free > 0 else None

            if congestion is None:
                status = "Unavailable"
            elif congestion < 20:
                status = "Low"
            elif congestion < 50:
                status = "Moderate"
            else:
                status = "High"

            traffic_data.append({
                "name": name,
                "current_speed": current,
                "free_speed": free,
                "congestion": congestion,
                "status": status,
                "road_closure": flow.get("roadClosure", False)
            })

        except Exception as e:
            traffic_data.append({"name": name, "error": str(e)})

    return render_template("live_traffic.html", locations=traffic_data)


# 3. Flood Monitoring - Open-Meteo
@app.route("/flood")
def flood():
    flood_data = []

    for name, (lat, lon) in FLOOD_LOCATIONS.items():
        try:
            response = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,precipitation,rain,wind_speed_10m",
                    "hourly": "precipitation,precipitation_probability",
                    "forecast_hours": 6,
                    "timezone": "Asia/Kolkata"
                },
                timeout=15
            )
            response.raise_for_status()

            data = response.json()
            current = data.get("current", {})
            hourly = data.get("hourly", {})

            rain = hourly.get("precipitation", [])
            probability = hourly.get("precipitation_probability", [])

            flood_data.append({
                "name": name,
                "temperature": current.get("temperature_2m"),
                "humidity": current.get("relative_humidity_2m"),
                "precipitation": current.get("precipitation"),
                "rain": current.get("rain"),
                "wind": current.get("wind_speed_10m"),
                "forecast_rain": max(rain) if rain else 0,
                "rain_probability": max(probability) if probability else 0
            })

        except Exception as e:
            flood_data.append({"name": name, "error": str(e)})

    return render_template("flood.html", locations=flood_data)


# 4. Air Quality - Open-Meteo / CAMS
@app.route("/air-quality")
def air_quality():
    air_data = []

    for name, (lat, lon) in AIR_QUALITY_LOCATIONS.items():
        try:
            response = requests.get(
                "https://air-quality-api.open-meteo.com/v1/air-quality",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "european_aqi,us_aqi,pm10,pm2_5,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone",
                    "timezone": "Asia/Kolkata"
                },
                timeout=20
            )
            response.raise_for_status()
            current = response.json().get("current", {})

            air_data.append({
                "name": name,
                "time": current.get("time", "N/A"),
                "european_aqi": current.get("european_aqi"),
                "us_aqi": current.get("us_aqi"),
                "pm2_5": current.get("pm2_5"),
                "pm10": current.get("pm10"),
                "co": current.get("carbon_monoxide"),
                "no2": current.get("nitrogen_dioxide"),
                "so2": current.get("sulphur_dioxide"),
                "ozone": current.get("ozone")
            })

        except Exception as e:
            air_data.append({"name": name, "error": str(e)})

    return render_template("air_quality.html", locations=air_data)


# 5. Smart Waste Management - Simulated demonstration readings
@app.route("/waste")
def waste():
    bins = [
        {"bin_id": "BIN001", "location": "Andheri", "fill": 85, "status": "Overflow Warning", "priority": "High"},
        {"bin_id": "BIN002", "location": "Bandra", "fill": 45, "status": "Normal", "priority": "Medium"},
        {"bin_id": "BIN003", "location": "Dadar", "fill": 92, "status": "Critical - Collection Needed", "priority": "Urgent"},
        {"bin_id": "BIN004", "location": "Kurla", "fill": 65, "status": "Filling Up", "priority": "Medium"},
        {"bin_id": "BIN005", "location": "Borivali", "fill": 25, "status": "Normal", "priority": "Low"},
        {"bin_id": "BIN006", "location": "Chembur", "fill": 78, "status": "Collection Soon", "priority": "High"}
    ]

    return render_template("waste.html", bins=bins)


# 6. Citizen Complaints
@app.route("/complaints", methods=["GET", "POST"])
def complaints():
    areas = [
        "Andheri", "Bandra", "Dadar", "Kurla", "Borivali",
        "Sion", "Chembur", "Powai", "Colaba", "Worli",
        "Hindmata", "Vakola"
    ]

    categories = [
        "Road Damage", "Garbage Collection", "Water Supply",
        "Street Light", "Drainage Problem", "Traffic Problem", "Other"
    ]

    complaint_file = Path("data/citizen_complaints.csv")
    complaint_file.parent.mkdir(parents=True, exist_ok=True)

    if not complaint_file.exists():
        with open(complaint_file, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                "id", "name", "area", "category",
                "description", "status", "date"
            ])

    success = False
    complaint_id = None

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        area = request.form.get("area", "")
        category = request.form.get("category", "")
        description = request.form.get("description", "").strip()

        if (
            name and len(name) <= 80
            and area in areas
            and category in categories
            and description and len(description) <= 1000
        ):
            complaint_id = "MUM-" + uuid.uuid4().hex[:8].upper()
            date = datetime.now().strftime("%d-%m-%Y %I:%M %p")

            with open(complaint_file, "a", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow([
                    complaint_id, name, area, category,
                    description, "Submitted", date
                ])

            success = True

    with open(complaint_file, "r", newline="", encoding="utf-8") as file:
        complaints_list = list(csv.DictReader(file))

    complaints_list.reverse()

    return render_template(
        "complaints.html",
        areas=areas,
        complaints=complaints_list[:20],
        success=success,
        complaint_id=complaint_id
    )


if __name__ == "__main__":
    app.run(debug=True)
