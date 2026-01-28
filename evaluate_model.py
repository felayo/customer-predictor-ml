import joblib
import pandas as pd
import numpy as np

artifact = joblib.load("ensemble_model.joblib")

models = artifact["models"]
selected_models = artifact["selected_models"]

# Sample test input
test_input = pd.DataFrame([{
    "default": "no",
    "balance": 1200,
    "housing": "yes",
    "day": 15,
    "month": "jul",
    "campaign": 2,
    "previous": 0,
    "poutcome": "unknown"
}])

# Collect probabilities
probs = []

for name in selected_models:
    model = models[name]
    prob = model.predict_proba(test_input)[0][1]
    probs.append(prob)

# Ensemble probability (mean)
probability = float(np.mean(probs))

# Enforce bounds
probability = max(0.0, min(1.0, probability))

# Decision
if probability < 0.5:
    prediction = 0
    message = "Customer will not subscribe to bank Term Deposit"
else:
    prediction = 1
    message = "Customer will subscribe bank Term Deposit"

print("Individual model probabilities:", dict(zip(selected_models, probs)))
print("Ensemble Probability:", probability)
print("Prediction:", prediction)
print("Message:", message)
