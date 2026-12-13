from ucimlrepo import fetch_ucirepo
import pandas as pd
import os

# Create dataset folder
os.makedirs("dataset", exist_ok=True)

# Download Heart Disease dataset
heart = fetch_ucirepo(id=45)

# Get features and target
X = heart.data.features
y = heart.data.targets

# Combine data
df = pd.concat([X, y], axis=1)

# Display dataset information
print("FIRST FIVE ROWS")
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nMISSING VALUES")
print(df.isnull().sum())

# Save dataset
df.to_csv("dataset/heart_disease.csv", index=False)

print("\nDataset saved successfully!")