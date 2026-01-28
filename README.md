# Machine Learning Layer (Ensemble Model)

This project implements an ensemble-based machine learning model to predict whether a bank customer will subscribe to a term deposit.

Based on reviewed studies, the top-performing models were:

Logistic Regression

Gradient Boosting

Artificial Neural Network (ANN)

To improve uniqueness and performance, `xgboost` was additionally incorporated into the ensemble.

# Selected Features:
```
default, balance, housing,
day, month, campaign,
previous, poutcome
```

# Preprocessing Pipeline

Binary encoding for:

- default

- housing

One-Hot Encoding for:

- month

- poutcome

Numerical features passed directly

All preprocessing is handled using `sklearn.pipeline` and `ColumnTransformer`

# Model Export

After training, all models and metadata are serialized into a single file:
```
ensemble_model.joblib
```

This file contains:

- Trained models

- Selected model list

- Feature pipeline

The exported model is used directly by the Flask API for inference.

# Running the Training Script
```
python train_models.py
```