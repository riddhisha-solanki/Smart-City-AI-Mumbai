# 🏙️ Smart City AI – Mumbai

An AI-powered Smart City Management System designed to support smarter urban management in Mumbai using Machine Learning, Flask, and real-time data APIs.

## 📌 Project Overview

Smart City AI – Mumbai is a web-based application that provides intelligent monitoring and management features for different urban services. It integrates machine learning models and external APIs to help analyze city conditions and provide useful information through a centralized dashboard.

## ✨ Key Features

### 1. Traffic Management
- Traffic congestion prediction.
- Machine Learning-based traffic classification.
- Traffic analysis using historical datasets.

### 2. Live Traffic Monitoring
- Live traffic information using the TomTom API.
- Traffic speed and congestion monitoring.
- Location-based traffic information.

### 3. Flood Monitoring
- Weather-based flood monitoring.
- Rainfall information and flood-risk assessment.
- Monitoring of selected Mumbai locations.

### 4. Air Quality Monitoring
- Air quality information for selected Mumbai locations.
- AQI and pollution-related monitoring.
- External air-quality data integration.

### 5. Smart Waste Management
- Waste-bin monitoring dashboard.
- Bin status and waste management information.
- Organized waste monitoring interface.

### 6. Citizen Complaints
- Citizen complaint submission.
- Complaint category and location tracking.
- Complaint status management.

## 🤖 Machine Learning Algorithms

The project includes the following algorithms:

- **Random Forest:** Traffic congestion classification.
- **XGBoost:** Traffic prediction and classification.
- **LSTM:** Time-series-based traffic prediction.

An algorithm comparison module is also included to explore model performance.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Frontend | HTML, CSS |
| Machine Learning | Scikit-learn, XGBoost, TensorFlow/Keras |
| Data Processing | Pandas, NumPy |
| APIs | TomTom and external weather/air-quality APIs |
| Model Storage | Pickle, Keras |
| Version Control | Git and GitHub |

## 📂 Project Structure

```text
Smart-City-AI-Mumbai/
│
├── app.py
├── app_backup.py
├── requirement.txt
│
├── data/
│   ├── traffic_data.csv
│   └── citizen_complaints.csv
│
├── models/
│   ├── traffic_model.pkl
│   ├── xgboost_traffic.pkl
│   ├── xgboost_encoder.pkl
│   ├── lstm_traffic.keras
│   ├── lstm_encoder.pkl
│   ├── lstm_scaler.pkl
│   ├── train_traffic.py
│   ├── train_xgboost.py
│   └── train_lstm.py
│
├── templates/
│   ├── index.html
│   ├── traffic.html
│   ├── live_traffic.html
│   ├── flood.html
│   ├── air_quality.html
│   ├── waste.html
│   ├── complaints.html
│   └── algorithm_comparison.html
│
├── static/
│   └── css/
│       └── style.css
│
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Ri-we-gif/Smart-City-AI-Mumbai.git
```

### 2. Open the Project Folder

```bash
cd Smart-City-AI-Mumbai
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirement.txt
```

### 6. Configure API Keys

Create a `.env` file in the project root and configure the API keys required by the application.

Do not upload your `.env` file or expose API credentials publicly.

### 7. Run the Application

```bash
python app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5000/
```

## 🎯 Project Objectives

- Support intelligent urban traffic management.
- Provide useful weather, flood, and air-quality information.
- Improve waste monitoring.
- Provide a centralized citizen complaint system.
- Demonstrate practical applications of Artificial Intelligence and Machine Learning in smart cities.

## 🚀 Future Enhancements

- Real-time IoT sensor integration.
- Advanced flood prediction models.
- Automated citizen complaint classification.
- Mobile application integration.
- Interactive geographical monitoring dashboards.

## 👩‍💻 Developed By

**Riddhisha Solanki**

MCA Student

GitHub: [Ri-we-gif](https://github.com/Ri-we-gif)

---

*Smart City AI – Mumbai | Building a smarter and more sustainable urban future.*