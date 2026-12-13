import pandas as pd

# Load dataset
df = pd.read_csv("dataset/heart_disease.csv")

# Check missing values
print("Missing values before cleaning:")
print(df.isnull().sum())

# Fill missing numerical values with median
df["ca"] = df["ca"].fillna(df["ca"].median())
df["thal"] = df["thal"].fillna(df["thal"].median())

# Convert target into binary values
df["num"] = df["num"].apply(lambda x: 0 if x == 0 else 1)

# Rename target column
df = df.rename(columns={"num": "heart_disease"})

# Save cleaned dataset
df.to_csv("dataset/cleaned_heart_disease.csv", index=False)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nTarget distribution:")
print(df["heart_disease"].value_counts())

print("\nCleaned dataset saved successfully!")