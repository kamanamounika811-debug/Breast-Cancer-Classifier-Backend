
from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ----------------------------------
# 1. APP SETUP
# ----------------------------------

app = FastAPI(
    title="CancerCare Analytics API",
    description="Python ML API for Breast Cancer Cell Morphology Classifier"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Development only
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent

columns = [
    "id", "diagnosis",
    "mean_radius", "mean_texture",
    "mean_perimeter", "mean_area",
    "mean_smoothness", "mean_compactness",
    "mean_concavity", "mean_concave_points",
    "mean_symmetry", "mean_fractal_dimension",
    "radius_error", "texture_error",
    "perimeter_error", "area_error",
    "smoothness_error", "compactness_error",
    "concavity_error", "concave_points_error",
    "symmetry_error", "fractal_dimension_error",
    "worst_radius", "worst_texture",
    "worst_perimeter", "worst_area",
    "worst_smoothness", "worst_compactness",
    "worst_concavity", "worst_concave_points",
    "worst_symmetry", "worst_fractal_dimension"
]

# ----------------------------------
# 2. LOAD DATA AND MODELS
# ----------------------------------

try:
    df = pd.read_csv(BASE_DIR / "wdbc.data", header=None)
    df.columns = columns

    log_model = joblib.load(BASE_DIR / "logistic_model.pkl")
    knn_model = joblib.load(BASE_DIR / "knn_model.pkl")
    scaler = joblib.load(BASE_DIR / "scaler.pkl")
    pca = joblib.load(BASE_DIR / "pca.pkl")

except FileNotFoundError as error:
    raise RuntimeError(
        f"Required project file not found: {error.filename}"
    )

feature_columns = columns[2:]

X = df[feature_columns]
y = df["diagnosis"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_test_scaled = scaler.transform(X_test)

predictions = {
    "Logistic Regression": log_model.predict(X_test_scaled),
    "KNN": knn_model.predict(X_test_scaled)
}

# ----------------------------------
# 3. HELPER FUNCTIONS
# ----------------------------------

def get_model(model_name):
    if model_name == "Logistic Regression":
        return log_model
    if model_name == "KNN":
        return knn_model
    raise HTTPException(
        status_code=400,
        detail="Model must be Logistic Regression or KNN"
    )


def diagnosis_name(label):
    return "Benign" if label == "B" else "Malignant"


# ----------------------------------
# 4. HOME / HEALTH CHECK
# ----------------------------------

@app.get("/")
def home():
    return {
        "message": "CancerCare Analytics API is running",
        "status": "connected"
    }


# ----------------------------------
# 5. DATASET API
# ----------------------------------

@app.get("/api/dataset")
def get_dataset(
    diagnosis: str = "All",
    limit: int = 50,
    search: str = ""
):
    filtered_df = df.copy()

    if diagnosis == "Benign":
        filtered_df = filtered_df[filtered_df["diagnosis"] == "B"]
    elif diagnosis == "Malignant":
        filtered_df = filtered_df[filtered_df["diagnosis"] == "M"]
    elif diagnosis != "All":
        raise HTTPException(
            status_code=400,
            detail="Diagnosis must be All, Benign or Malignant"
        )

    if search:
        filtered_df = filtered_df[
            filtered_df["id"].astype(str).str.contains(
                search, case=False
            )
        ]

    return {
        "total_samples": len(df),
        "total_features": len(feature_columns),
        "matching_records": len(filtered_df),
        "diagnosis_counts": {
            "Benign": int((df["diagnosis"] == "B").sum()),
            "Malignant": int((df["diagnosis"] == "M").sum())
        },
        "columns": columns,
        "rows": filtered_df.head(max(1, min(limit, len(df)))).to_dict(
            orient="records"
        )
    }


# ----------------------------------
# 6. MODEL METRICS API
# ----------------------------------

@app.get("/api/metrics")
def get_metrics():
    results = []

    for name, y_pred in predictions.items():
        results.append({
            "model": name,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(
                y_test, y_pred, pos_label="M", zero_division=0
            ),
            "recall": recall_score(
                y_test, y_pred, pos_label="M", zero_division=0
            ),
            "f1_score": f1_score(
                y_test, y_pred, pos_label="M", zero_division=0
            )
        })

    return {"models": results}


# ----------------------------------
# 7. PCA API
# ----------------------------------

@app.get("/api/pca")
def get_pca():
    X_scaled = scaler.transform(X)
    X_pca = pca.transform(X_scaled)

    points = []

    for index in range(len(df)):
        points.append({
            "id": str(df.iloc[index]["id"]),
            "pc1": float(X_pca[index, 0]),
            "pc2": float(X_pca[index, 1]),
            "diagnosis": diagnosis_name(y.iloc[index])
        })

    return {
        "explained_variance": [
            float(pca.explained_variance_ratio_[0]),
            float(pca.explained_variance_ratio_[1])
        ],
        "points": points
    }


# ----------------------------------
# 8. CONFUSION MATRIX API
# ----------------------------------

@app.get("/api/confusion-matrix")
def get_confusion_matrix(model: str = "Logistic Regression"):
    if model not in predictions:
        raise HTTPException(
            status_code=400,
            detail="Choose Logistic Regression or KNN"
        )

    matrix = confusion_matrix(
        y_test,
        predictions[model],
        labels=["B", "M"]
    )

    return {
        "model": model,
        "labels": ["Benign", "Malignant"],
        "matrix": matrix.tolist()
    }


# ----------------------------------
# 9. PREDICTION API
# ----------------------------------

class PredictionRequest(BaseModel):
    model: str
    feature_values: dict[str, float]


@app.post("/api/predict")
def predict(request: PredictionRequest):
    model = get_model(request.model)

    missing_features = [
        feature for feature in feature_columns
        if feature not in request.feature_values
    ]

    if missing_features:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Some required features are missing",
                "missing_features": missing_features
            }
        )

    try:
        sample = pd.DataFrame(
            [[request.feature_values[name] for name in feature_columns]],
            columns=feature_columns
        )

        sample_scaled = scaler.transform(sample)
        result = model.predict(sample_scaled)[0]

        return {
            "model": request.model,
            "prediction": str(result),
            "diagnosis": diagnosis_name(result),
            "disclaimer": (
                "Educational demonstration only. "
                "Not a medical diagnosis."
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(error)}"
        )
