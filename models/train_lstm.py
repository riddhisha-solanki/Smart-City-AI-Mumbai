
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

from pathlib import Path
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Load dataset
df = pd.read_csv("data/traffic_data.csv")

features = ["hour", "day", "vehicles", "speed", "rainfall", "capacity"]

X = df[features].values
y = df["congestion"].values

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Scale features
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Create sequences of 10 records
sequence_length = 10
X_sequences = []
y_sequences = []

for i in range(sequence_length, len(X_scaled)):
    X_sequences.append(X_scaled[i-sequence_length:i])
    y_sequences.append(y_encoded[i])

X_sequences = np.array(X_sequences)
y_sequences = np.array(y_sequences)

# Chronological-style split by row order
split = int(len(X_sequences) * 0.80)

X_train = X_sequences[:split]
X_test = X_sequences[split:]
y_train = y_sequences[:split]
y_test = y_sequences[split:]

# Build LSTM model
model = Sequential([
    Input(shape=(sequence_length, len(features))),
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(16, activation="relu"),
    Dense(len(encoder.classes_), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("Training LSTM model...")
model.fit(
    X_train,
    y_train,
    epochs=15,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

# Evaluate model
loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)

probabilities = model.predict(X_test, verbose=0)
predictions = np.argmax(probabilities, axis=1)

print("\n===== LSTM RESULTS =====")
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    zero_division=0
))

# Save model and preprocessing objects
Path("models").mkdir(exist_ok=True)

model.save("models/lstm_traffic.keras")
joblib.dump(scaler, "models/lstm_scaler.pkl")
joblib.dump(encoder, "models/lstm_encoder.pkl")

print("\nLSTM model saved successfully!")
