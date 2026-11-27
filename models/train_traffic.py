
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

np.random.seed(42)

n = 2000

hour = np.random.randint(0, 24, n)
day = np.random.randint(0, 7, n)
vehicles = np.random.randint(100, 2000, n)
speed = np.random.randint(5, 80, n)
rainfall = np.random.uniform(0, 50, n)
capacity = np.random.randint(500, 1800, n)

traffic_ratio = vehicles / capacity

score = (
    traffic_ratio * 65
    + (60 - speed) * 0.45
    + rainfall * 0.25
    + np.where((hour >= 8) & (hour <= 11), 12, 0)
    + np.where((hour >= 17) & (hour <= 21), 18, 0)
)

labels = np.where(score < 35, "Low",
          np.where(score < 65, "Medium", "High"))

df = pd.DataFrame({
    "hour": hour,
    "day": day,
    "vehicles": vehicles,
    "speed": speed,
    "rainfall": rainfall,
    "capacity": capacity,
    "congestion": labels
})

df.to_csv(DATA_DIR / "traffic_data.csv", index=False)

X = df.drop("congestion", axis=1)
y = df["congestion"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=150,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Traffic Model Training Complete!")
print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")
print(classification_report(y_test, predictions))

joblib.dump(model, MODEL_DIR / "traffic_model.pkl")

print("Model saved successfully!")
