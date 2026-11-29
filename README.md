# Breast Cancer Classifier using Machine Learning

## Project Overview

Breast Cancer Classifier is a machine learning-based educational project that analyzes cell measurement features and predicts whether a tumor is Benign or Malignant.

The project uses the Wisconsin Diagnostic Breast Cancer (WDBC) dataset and implements two machine learning algorithms Logistic Regression and K-Nearest Neighbors (KNN).

## Objectives

- Explore and analyze the breast cancer dataset.
- Understand cell morphology features.
- Apply feature scaling and dimensionality reduction.
- Train and evaluate machine learning models.
- Predict tumor classification using user-entered feature values.
- Build an interactive application using Streamlit.

## Dataset Information

- Dataset Wisconsin Diagnostic Breast Cancer (WDBC)
- Total samples 569
- Total numerical features 30
- Benign samples 357
- Malignant samples 212

The features describe cell characteristics such as radius, texture, perimeter, area, smoothness, compactness, concavity, and symmetry.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Git and GitHub

## Machine Learning Algorithms

1. Logistic Regression
2. K-Nearest Neighbors (KNN)

StandardScaler is used for feature scaling, and PCA is used for dimensionality reduction and visualization.

## Project Features

- Dataset exploration
- Exploratory Data Analysis (EDA)
- PCA visualization
- Model performance comparison
- Confusion matrix visualization
- Interactive prediction demo
- Manual entry of 30 numerical feature values
- Benign or Malignant prediction using Logistic Regression and KNN

## Project Structure

```text
Breast-Cancer-Classifier-Backend
│
├── api.py
├── app.py
├── requirements.txt
├── README.md
├── wdbc.data
├── logistic_model.pkl
├── knn_model.pkl
├── scaler.pkl
├── pca.pkl
└── home_banner.png.png
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone httpsgithub.comkamanamounika811-debugBreast-Cancer-Classifier-Backend.git
```

### 2. Open the project folder

```bash
cd Breast-Cancer-Classifier-Backend
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser, usually at

`httplocalhost8501`

## Prediction Demo

Users can manually enter the 30 numerical cell measurement values, select Logistic Regression or KNN, and click the Predict Diagnosis button to view the model prediction.

## Model Evaluation

The models are evaluated using

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

## Limitations

- Predictions depend on the quality and correctness of input values.
- Model performance is based on the available dataset.
- The application is an educational prototype and is not clinically validated.

## Disclaimer

This project is developed for educational and academic purposes only. It must not be used as a substitute for professional medical advice, diagnosis, or treatment.

## Author

Developed as an academic Machine Learning project.

Project Breast Cancer Cell Morphology Classifier