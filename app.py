
from flask import Flask, render_template, request
import joblib
import os
import requests
import csv
import uuid
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from tensorflow.keras.models import load_model

app = Flask(__name__)

# ==================================================
# CONFIGURATION
# ==================================================

load_dotenv()
TOMTOM_API_KEY = os.getenv("TOMTOM_API_KEY")

FEATURES = [
    "hour", "day", "vehicles",
    "speed", "rainfall", "capacity"
]

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"


# ==================================================
# MODEL LOADING
# ==================================================

def load_artifact(path):
    try:
        if path.exists():
            return joblib.load(path)
        print("Model file not found:", path)
        return None
    except Exception as e:
        print("Model loading error:", path, e)
        return None


rf_model = load_artifact(MODEL_DIR / "traffic_model.pkl")

xgb_model = load_artifact(MODEL_DIR / "xgboost_traffic.pkl")
xgb_encoder = load_artifact(MODEL_DIR / "xgboost_encoder.pkl")

lstm_model = None

try:
    lstm_path = MODEL_DIR / "lstm_traffic.keras"
    if lstm_path.exists():
        lstm_model = load_model(lstm_path)
except Exception as e:
    print("LSTM loading error:", e)

lstm_scaler = load_artifact(MODEL_DIR / "lstm_scaler.pkl")
lstm_encoder = load_artifact(MODEL_DIR / "lstm_encoder.pkl")


# ==================================================
# MUMBAI LOCATIONS
# ==================================================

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


# ==================================================
# HOME DASHBOARD
# ==================================================

@app.route("/")
def home():

    modules = [
        {
            "name": "Traffic Management",
            "icon": "🚦",
            "description": "AI-powered traffic congestion prediction.",
            "route": "/traffic"
        },
        {
            "name": "Live Traffic Monitoring",
            "icon": "🚗",
            "description": "Real-time road traffic using TomTom.",
            "route": "/traffic-live"
        },
        {
            "name": "Flood Monitoring",
            "icon": "🌧️",
            "description": "Weather-based flood monitoring.",
            "route": "/flood"
        },
        {
            "name": "Air Quality Monitoring",
            "icon": "🌫️",
            "description": "AQI and pollution monitoring.",
            "route": "/air-quality"
        },
        {
            "name": "Smart Waste Management",
            "icon": "♻️",
            "description": "Waste bin status and collection priority.",
            "route": "/waste"
        },
        {
            "name": "Citizen Complaints",
            "icon": "📢",
            "description": "Submit and review citizen complaints.",
            "route": "/complaints"
        }
    ]

    return render_template("index.html", modules=modules)


# ==================================================
# 1. TRAFFIC MANAGEMENT - RANDOM FOREST
# ==================================================

@app.route("/traffic", methods=["GET", "POST"])
def traffic():

    prediction = None
    error = None

    if request.method == "POST":
        try:
            if rf_model is None:
                raise ValueError("Random Forest model not found.")

            values = [
                int(request.form.get("hour", 9)),
                int(request.form.get("day", 1)),
                int(request.form.get("vehicles", 1200)),
                float(request.form.get("speed", 25)),
                float(request.form.get("rainfall", 5)),
                int(request.form.get("capacity", 1000))
            ]

            input_df = pd.DataFrame([values], columns=FEATURES)
            prediction = str(rf_model.predict(input_df)[0])

        except Exception as e:
            error = str(e)

    return render_template(
        "traffic.html",
        prediction=prediction,
        error=error
    )


# ==================================================
# 2. ALGORITHM COMPARISON
# ==================================================

@app.route("/algorithm-comparison", methods=["GET", "POST"])
def algorithm_comparison():

    results = None
    error = None

    if request.method == "POST":
        try:
            values = [
                int(request.form.get("hour", 9)),
                int(request.form.get("day", 1)),
                int(request.form.get("vehicles", 1200)),
                float(request.form.get("speed", 25)),
                float(request.form.get("rainfall", 5)),
                int(request.form.get("capacity", 1000))
            ]

            if not 0 <= values[0] <= 23:
                raise ValueError("Hour must be between 0 and 23.")

            if not 0 <= values[1] <= 6:
                raise ValueError("Day must be between 0 and 6.")

            if values[2] < 0 or values[3] < 0:
                raise ValueError("Vehicles and speed cannot be negative.")

            if values[4] < 0 or values[5] <= 0:
                raise ValueError(
                    "Rainfall must be non-negative and capacity positive."
                )

            input_df = pd.DataFrame([values], columns=FEATURES)
            input_array = np.array([values], dtype=float)

            results = {
                "Random Forest": {"prediction": None, "error": None},
                "XGBoost": {"prediction": None, "error": None},
                "LSTM": {"prediction": None, "error": None}
            }

            # RANDOM FOREST
            try:
                if rf_model is None:
                    raise ValueError("Random Forest model unavailable.")

                results["Random Forest"]["prediction"] = str(
                    rf_model.predict(input_df)[0]
                )

            except Exception as e:
                results["Random Forest"]["error"] = str(e)

            # XGBOOST
            try:
                if xgb_model is None or xgb_encoder is None:
                    raise ValueError("XGBoost model or encoder unavailable.")

                encoded = int(xgb_model.predict(input_array)[0])

                decoded = xgb_encoder.inverse_transform([encoded])[0]

                results["XGBoost"]["prediction"] = str(decoded)

            except Exception as e:
                results["XGBoost"]["error"] = str(e)

            # LSTM
            try:
                if (
                    lstm_model is None
                    or lstm_scaler is None
                    or lstm_encoder is None
                ):
                    raise ValueError(
                        "LSTM model or preprocessing files unavailable."
                    )

                dataset_path = DATA_DIR / "traffic_data.csv"

                if not dataset_path.exists():
                    raise ValueError("Traffic dataset not found.")

                history = pd.read_csv(dataset_path)

                if len(history) < 9:
                    raise ValueError("At least 9 historical rows are required.")

                previous_rows = history[FEATURES].tail(9).values

                sequence = np.vstack([previous_rows, input_array])

                scaled = lstm_scaler.transform(sequence)
                scaled = scaled.reshape(1, 10, len(FEATURES))

                probabilities = lstm_model.predict(scaled, verbose=0)

                predicted_class = int(
                    np.argmax(probabilities, axis=1)[0]
                )

                decoded = lstm_encoder.inverse_transform(
                    [predicted_class]
                )[0]

                results["LSTM"]["prediction"] = str(decoded)

            except Exception as e:
                results["LSTM"]["error"] = str(e)

        except Exception as e:
            error = str(e)

    return render_template(
        "algorithm_comparison.html",
        results=results,
        error=error
    )


# ==================================================
# 3. LIVE TRAFFIC - TOMTOM API
# ==================================================

@app.route("/traffic-live")
def traffic_live():

    traffic_data = []
    errors = []

    for name, (lat, lon) in MUMBAI_LOCATIONS.items():

        try:
            if not TOMTOM_API_KEY:
                raise ValueError("TomTom API key missing in .env")

            response = requests.get(
                "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json",
                params={
                    "point": f"{lat},{lon}",
                    "key": TOMTOM_API_KEY
                },
                timeout=15
            )

            response.raise_for_status()

            flow = response.json()["flowSegmentData"]

            current = flow.get("currentSpeed", 0)
            free = flow.get("freeFlowSpeed", 0)

            congestion = (
                round((1 - current / free) * 100, 1)
                if free > 0 else None
            )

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
            error_message = f"{name}: {str(e)}"
            errors.append(error_message)
            print("TomTom API Error:", error_message)

    return render_template(
        "live_traffic.html",
        traffic_data=traffic_data,
        errors=errors
    )


# ==================================================
# 4. FLOOD MONITORING - OPEN-METEO
# ==================================================

@app.route("/flood")
def flood():

    flood_data = []
    errors = []

    for name, (lat, lon) in FLOOD_LOCATIONS.items():

        try:
            response = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": (
                        "temperature_2m,relative_humidity_2m,"
                        "precipitation,rain,wind_speed_10m"
                    ),
                    "hourly": (
                        "precipitation,precipitation_probability"
                    ),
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
            error_message = f"{name}: {str(e)}"
            errors.append(error_message)
            print("Flood API Error:", error_message)

            flood_data.append({
                "name": name,
                "error": str(e)
            })

    return render_template(
        "flood.html",
        locations=flood_data,
        errors=errors
    )




# ==================================================
# AIR QUALITY MONITORING - CAMS GLOBAL
# ==================================================


@app.route("/air-quality")
def air_quality():

    air_data = []
    errors = []

    try:
        response = requests.get(
            "https://api.dharun.dev/v1/air-quality",
            params={"city": "Mumbai"},
            timeout=30
        )

        response.raise_for_status()
        result = response.json()

        stations = result.get("data", [])

        for station in stations:

            pollutants = station.get("pollutants", {})

            def get_avg(name):
                value = pollutants.get(name, {}).get("avg")
                return value

            aqi = station.get("aqi")

            air_data.append({
                "name": station.get("station", "Unknown Station"),
                "latitude": station.get("latitude"),
                "longitude": station.get("longitude"),

                "us_aqi": aqi,
                "category": station.get("category", "Unavailable"),
                "main_pollutant": station.get("main_pollutant", "N/A"),

                "pm2_5": get_avg("PM2.5"),
                "pm10": get_avg("PM10"),
                "co": get_avg("CO"),
                "no2": get_avg("NO2"),
                "so2": get_avg("SO2"),
                "ozone": get_avg("OZONE"),
                "nh3": get_avg("NH3"),

                "time": station.get("updated", "N/A"),
                "error": None
            })

    except Exception as e:
        errors.append(f"Air Quality API Error: {str(e)}")

    return render_template(
        "air_quality.html",
        locations=air_data,
        errors=errors,
        last_checked=datetime.now().strftime("%d-%m-%Y %I:%M:%S %p")
    )


# ==================================================
# 6. SMART WASTE MANAGEMENT
# DEMONSTRATION DATA
# ==================================================

@app.route("/waste")
def waste():

    bins = [
        {
            "bin_id": "BIN001",
            "location": "Andheri",
            "fill": 85,
            "status": "Overflow Warning",
            "priority": "High"
        },
        {
            "bin_id": "BIN002",
            "location": "Bandra",
            "fill": 45,
            "status": "Normal",
            "priority": "Medium"
        },
        {
            "bin_id": "BIN003",
            "location": "Dadar",
            "fill": 92,
            "status": "Critical - Collection Needed",
            "priority": "Urgent"
        },
        {
            "bin_id": "BIN004",
            "location": "Kurla",
            "fill": 65,
            "status": "Filling Up",
            "priority": "Medium"
        },
        {
            "bin_id": "BIN005",
            "location": "Borivali",
            "fill": 25,
            "status": "Normal",
            "priority": "Low"
        },
        {
            "bin_id": "BIN006",
            "location": "Chembur",
            "fill": 78,
            "status": "Collection Soon",
            "priority": "High"
        }
    ]

    return render_template("waste.html", bins=bins)


# ==================================================
# 7. CITIZEN COMPLAINTS
# ==================================================

@app.route("/complaints", methods=["GET", "POST"])
def complaints():

    areas = [
        "Andheri", "Bandra", "Dadar", "Kurla", "Borivali",
        "Sion", "Chembur", "Powai", "Colaba", "Worli",
        "Hindmata", "Vakola"
    ]

    categories = [
        "Road Damage",
        "Garbage Collection",
        "Water Supply",
        "Street Light",
        "Drainage Problem",
        "Traffic Problem",
        "Other"
    ]

    complaint_file = DATA_DIR / "citizen_complaints.csv"
    complaint_file.parent.mkdir(parents=True, exist_ok=True)

    if not complaint_file.exists():

        with open(
            complaint_file,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "id", "name", "area", "category",
                "description", "status", "date"
            ])

    success = False
    complaint_id = None
    form_error = None

    if request.method == "POST":

        name = request.form.get("name", "").strip()
        area = request.form.get("area", "")
        category = request.form.get("category", "")
        description = request.form.get("description", "").strip()

        if (
            name
            and len(name) <= 80
            and area in areas
            and category in categories
            and description
            and len(description) <= 1000
        ):

            complaint_id = "MUM-" + uuid.uuid4().hex[:8].upper()

            date = datetime.now().strftime("%d-%m-%Y %I:%M %p")

            with open(
                complaint_file,
                "a",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.writer(file)

                writer.writerow([
                    complaint_id,
                    name,
                    area,
                    category,
                    description,
                    "Submitted",
                    date
                ])

            success = True

        else:
            form_error = "Please enter valid complaint details."

    with open(
        complaint_file,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        complaints_list = list(csv.DictReader(file))

    complaints_list.reverse()

    return render_template(
        "complaints.html",
        areas=areas,
        complaints=complaints_list[:20],
        success=success,
        complaint_id=complaint_id,
        error=form_error
    )


# ==================================================
# RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
