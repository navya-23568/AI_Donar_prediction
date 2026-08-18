import joblib
import pandas as pd

# Load trained model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

print("===== BLOOD DONOR PREDICTION SYSTEM =====")

# Get user input
recency = float(input("Enter Recency (months): "))
frequency = float(input("Enter Frequency (times): "))
monetary = float(input("Enter Monetary (c.c. blood): "))
time = float(input("Enter Time (months): "))

# Prepare input with feature names
input_data = pd.DataFrame(
    [[recency, frequency, monetary, time]],
    columns=[
        "Recency (months)",
        "Frequency (times)",
        "Monetary (c.c. blood)",
        "Time (months)"
    ]
)

# Scale input
input_scaled = scaler.transform(input_data)

# Make prediction
prediction = model.predict(input_scaled)[0]

# Display result
print("\n===== PREDICTION RESULT =====")

if prediction == 1:
    print("Prediction: Likely to Donate Blood")
else:
    print("Prediction: Unlikely to Donate Blood")
