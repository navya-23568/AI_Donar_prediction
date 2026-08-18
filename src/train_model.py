import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# Load dataset
df = pd.read_csv("data/blood_transfusion.csv")


# Features
X = df[
    [
        "Recency (months)",
        "Frequency (times)",
        "Monetary (c.c. blood)",
        "Time (months)"
    ]
]


# Target
y = df["whether he/she donated blood in March 2007"]


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Scale features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Balanced Logistic Regression
model = LogisticRegression(
    random_state=42,
    class_weight="balanced"
)


# Train model
model.fit(X_train_scaled, y_train)


# Make predictions
y_pred = model.predict(X_test_scaled)


# Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("===== FINAL MODEL RESULTS =====")
print("Accuracy:", accuracy)

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, y_pred))
joblib.dump(model,"model.pkl")
joblib.dump(scaler,"scaler.pkl")

print("\nModel and scaler saved successfully.")