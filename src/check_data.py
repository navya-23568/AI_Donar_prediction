import pandas as pd

#Load dataset
data = pd.read_csv("data/blood_transfusion.csv")

print("\n===== DATASET SHAPE =====")
print(data.shape)

print("\n===== COLUMN NAMES =====")
print(data.columns.tolist())

print("\n===== FIRST 5 ROWS =====")
print(data.head())

print("\n===== MISSING VALUES =====")
print(data.isnull().sum())

print("\n===== DUPLICATE ROWS =====")
print(data.duplicated().sum())

print("\n===== STATISTICAL SUMMARY =====")
print(data.describe())  