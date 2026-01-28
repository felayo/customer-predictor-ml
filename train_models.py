import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

# -------------------------------------------------
# 1. Load Dataset
# -------------------------------------------------
df = pd.read_excel("portuguese_bankmarketing_dataset.xlsx")

df.columns = (
    df.columns.str.strip()
              .str.lower()
              .str.replace(" ", "_")
)

df = df.rename(columns={
    "output_variable_y_(desired_target)": "y"
})

# -------------------------------------------------
# 2. Feature Selection
# -------------------------------------------------
FEATURES = [
    "default",
    "balance",
    "housing",
    "day",
    "month",
    "campaign",
    "previous",
    "poutcome"
]

TARGET = "y"

X = df[FEATURES].copy()
y = df[TARGET].astype(str).str.lower().map({"yes": 1, "no": 0})


# -------------------------------------------------
# 3. Preprocessing
# -------------------------------------------------
categorical_features = [
    "default",
    "housing",
    "month",
    "poutcome"
]

numerical_features = [
    "balance",
    "day",
    "campaign",
    "previous"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numerical_features)
    ]
)

# -------------------------------------------------
# 4. Models
# -------------------------------------------------
models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "gradient_boosting": GradientBoostingClassifier(),
    "artificial_neural_network": MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=500,
        random_state=42
    ),
    "lightgbm": LGBMClassifier(random_state=42),
    "xgboost": XGBClassifier(
        eval_metric="logloss",
        random_state=42
    )
}

# -------------------------------------------------
# 5. Train/Test Split
# -------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

trained_models = {}
results = []

# -------------------------------------------------
# 6. Train & Evaluate Models
# -------------------------------------------------
for name, model in models.items():
    print(f"\nTraining {name}...")

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)

    print(f"Accuracy: {acc:.4f}")
    print(f"ROC AUC: {roc:.4f}")

    results.append((name, acc, roc))
    trained_models[name] = pipeline

# -------------------------------------------------
# 7. Display Model Comparison
# -------------------------------------------------
print("\nModel Performance Summary")
for r in results:
    print(f"{r[0]} | Accuracy: {r[1]:.4f} | ROC AUC: {r[2]:.4f}")

# -------------------------------------------------
# 8. Save Ensemble Components
# -------------------------------------------------
ensemble_artifact = {
    "models": trained_models,
    "selected_models": [
        "logistic_regression",
        "gradient_boosting",
        "artificial_neural_network",
        "xgboost"
    ]
}

joblib.dump(ensemble_artifact, "ensemble_model.joblib")
print("\n✅ Ensemble model saved as ensemble_model.joblib")










