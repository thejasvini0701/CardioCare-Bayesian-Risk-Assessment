import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import BayesianEstimator
from pgmpy.inference import VariableElimination

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_heart_disease.csv")

print("Dataset loaded successfully!")
print(df.head())


# Discretize continuous columns

df["age"] = pd.cut(
    df["age"],
    bins=[0, 40, 55, 100],
    labels=[0, 1, 2]
).astype(int)

df["trestbps"] = pd.cut(
    df["trestbps"],
    bins=[0, 120, 140, 300],
    labels=[0, 1, 2]
).astype(int)

df["chol"] = pd.cut(
    df["chol"],
    bins=[0, 200, 240, 600],
    labels=[0, 1, 2]
).astype(int)

df["thalach"] = pd.cut(
    df["thalach"],
    bins=[0, 100, 150, 250],
    labels=[0, 1, 2]
).astype(int)

df["oldpeak"] = pd.cut(
    df["oldpeak"],
    bins=[-1, 1, 2, 10],
    labels=[0, 1, 2]
).astype(int)

print("\nDiscretization completed!")
print(df.head())


# Create Bayesian Network structure

# Create Bayesian Network structure

# Create Bayesian Network structure

model = DiscreteBayesianNetwork([
    ("heart_disease", "age"),
    ("heart_disease", "sex"),
    ("heart_disease", "cp"),
    ("heart_disease", "trestbps"),
    ("heart_disease", "chol"),
    ("heart_disease", "fbs"),
    ("heart_disease", "restecg"),
    ("heart_disease", "thalach"),
    ("heart_disease", "exang"),
    ("heart_disease", "oldpeak"),
    ("heart_disease", "slope"),
    ("heart_disease", "ca"),
    ("heart_disease", "thal")
])

print("\nBayesian Network Structure Created!")
print("Nodes:", model.nodes())
print("Edges:", model.edges())

# Split dataset into training and testing data

train_data, test_data = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["heart_disease"]
)

print("\nTraining data shape:", train_data.shape)
print("Testing data shape:", test_data.shape)


# Learn Conditional Probability Tables (CPTs)

model.fit(
    train_data,
    estimator=BayesianEstimator,
    prior_type="BDeu",
    equivalent_sample_size=10
)

print("\nBayesian Network Training Completed!")

# Display learned probability tables
for cpd in model.get_cpds():
    print("\n", cpd)

# Bayesian Inference

inference = VariableElimination(model)

evidence = {
    "age": 2,
    "sex": 1,
    "cp": 4,
    "trestbps": 2,
    "chol": 2,
    "fbs": 0,
    "restecg": 2,
    "thalach": 1,
    "exang": 1,
    "oldpeak": 1,
    "slope": 2,
    "ca": 1.0,
    "thal": 7.0
}

result = inference.query(
    variables=["heart_disease"],
    evidence=evidence
)

print("\nHEART DISEASE PREDICTION")
print(result)

probability = result.values[1] * 100

print("\nEstimated probability of heart disease:", round(probability, 2), "%")


# Model Evaluation

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

y_actual = []
y_predicted = []

for _, row in test_data.iterrows():

    evidence = row.drop("heart_disease").to_dict()

    result = inference.query(
        variables=["heart_disease"],
        evidence=evidence
    )

    prediction = result.values.argmax()

    y_actual.append(int(row["heart_disease"]))
    y_predicted.append(int(prediction))

print("\nMODEL EVALUATION")

print("Accuracy:", accuracy_score(y_actual, y_predicted))
print("Precision:", precision_score(y_actual, y_predicted))
print("Recall:", recall_score(y_actual, y_predicted))
print("F1 Score:", f1_score(y_actual, y_predicted))

print("\nConfusion Matrix:")
print(confusion_matrix(y_actual, y_predicted))