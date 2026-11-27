
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from xgboost import XGBClassifier

# Load dataset
df = pd.read_csv("data/traffic_data.csv")

X = df[["hour", "day", "vehicles", "speed", "rainfall", "capacity"]]
y = df["congestion"]

# Encode target labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

# Train XGBoost
model = XGBClassifier(
    n_estimators=150,
    max_depth=5,
    learning_rate=0.08,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    random_state=42
)

print("Training XGBoost model...")
model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n===== XGBOOST RESULTS =====")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=encoder.classes_
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save model and encoder
Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/xgboost_traffic.pkl")
joblib.dump(encoder, "models/xgboost_encoder.pkl")

print("\nXGBoost model saved successfully!")
