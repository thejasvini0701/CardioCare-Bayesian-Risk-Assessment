import joblib
import pandas as pd

from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import BayesianEstimator

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_heart_disease.csv")

# Discretize continuous columns
df["age"] = pd.cut(df["age"], bins=[0, 40, 55, 100], labels=[0, 1, 2]).astype(int)
df["trestbps"] = pd.cut(df["trestbps"], bins=[0, 120, 140, 300], labels=[0, 1, 2]).astype(int)
df["chol"] = pd.cut(df["chol"], bins=[0, 200, 240, 600], labels=[0, 1, 2]).astype(int)
df["thalach"] = pd.cut(df["thalach"], bins=[0, 100, 150, 250], labels=[0, 1, 2]).astype(int)
df["oldpeak"] = pd.cut(df["oldpeak"], bins=[-1, 1, 2, 10], labels=[0, 1, 2]).astype(int)

# Create Bayesian Network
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

# Train model
model.fit(
    df,
    estimator=BayesianEstimator,
    prior_type="BDeu",
    equivalent_sample_size=10
)

# Save model
joblib.dump(model, "bayesian_model.pkl")

print("Bayesian Network model saved successfully!")