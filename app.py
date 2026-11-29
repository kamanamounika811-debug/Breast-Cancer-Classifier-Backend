
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# -----------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="CancerCare Analytics",
    page_icon="🎗️",
    layout="wide"
)

# -----------------------------------
# 2. CUSTOM DESIGN AND COLORS
# -----------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F2F6FA;
}

section[data-testid="stSidebar"] {
    background-color: #172B4D;
}

section[data-testid="stSidebar"] * {
    color: white;
}

section[data-testid="stSidebar"] div.stButton > button {
    background-color: #294766;
    color: white;
    border: 1px solid #496581;
    border-radius: 10px;
    padding: 12px;
    font-weight: 600;
}

section[data-testid="stSidebar"] div.stButton > button:hover {
    background-color: #168C83;
    border-color: #168C83;
    color: white;
}

div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #D6E3EF;
    border-left: 5px solid #168C83;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0 3px 10px rgba(30,60,90,0.08);
}

div[data-testid="stMetricLabel"] {
    color: #31516F;
}

div[data-testid="stMetricValue"] {
    color: #172B4D;
    font-weight: bold;
}

h1, h2, h3 {
    color: #203A55;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------------
# 3. DATASET COLUMN NAMES
# -----------------------------------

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


# -----------------------------------
# 4. LOAD DATASET AND SAVED MODELS
# -----------------------------------

try:
    df = pd.read_csv("wdbc.data", header=None)
    df.columns = columns

    log_model = joblib.load("logistic_model.pkl")
    knn_model = joblib.load("knn_model.pkl")
    scaler = joblib.load("scaler.pkl")
    pca = joblib.load("pca.pkl")

except FileNotFoundError as e:
    st.error(
        f"Required file not found: {e.filename}. "
        "Please check your project folder."
    )
    st.stop()


# -----------------------------------
# 5. PREPARE FEATURES AND LABELS
# -----------------------------------

X = df.drop(["id", "diagnosis"], axis=1)
y = df["diagnosis"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Use the previously trained scaler
X_test_scaled = scaler.transform(X_test)

# Model predictions
y_pred_log = log_model.predict(X_test_scaled)
y_pred_knn = knn_model.predict(X_test_scaled)


# -----------------------------------
# 6. MODEL PERFORMANCE METRICS
# -----------------------------------

models = ["Logistic Regression", "KNN"]

accuracies = [
    accuracy_score(y_test, y_pred_log),
    accuracy_score(y_test, y_pred_knn)
]

precisions = [
    precision_score(y_test, y_pred_log, pos_label="M"),
    precision_score(y_test, y_pred_knn, pos_label="M")
]

recalls = [
    recall_score(y_test, y_pred_log, pos_label="M"),
    recall_score(y_test, y_pred_knn, pos_label="M")
]

f1_scores = [
    f1_score(y_test, y_pred_log, pos_label="M"),
    f1_score(y_test, y_pred_knn, pos_label="M")
]

comparison_df = pd.DataFrame({
    "Model": models,
    "Accuracy": accuracies,
    "Precision": precisions,
    "Recall": recalls,
    "F1 Score": f1_scores
})


# -----------------------------------
# 7. SIDEBAR NAVIGATION
# -----------------------------------

st.sidebar.title("🎗️ CancerCare Analytics")
st.sidebar.caption("PROJECT NAVIGATION")
st.sidebar.divider()

pages = [
    "Home",
    "Dataset Explorer",
    "PCA Visualization",
    "Model Comparison",
    "Confusion Matrix",
    "Prediction Demo"
]

if "page" not in st.session_state:
    st.session_state.page = "Home"

for item in pages:
    if st.sidebar.button(item, use_container_width=True):
        st.session_state.page = item

page = st.session_state.page

st.sidebar.divider()
st.sidebar.caption("Educational ML Project")


# ===================================
# 8. HOME PAGE
# ===================================

if page == "Home":

    st.title("Welcome to CancerCare Analytics")

    try:
        st.image("home_banner.png", use_container_width=True)
    except Exception:
        st.warning("Home banner image could not be loaded.")

    st.write(
        "Explore breast cancer morphology data "
        "and machine learning model performance."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Samples", len(df))
    col2.metric("Numerical Features", X.shape[1])
    col3.metric("ML Models", 2)

    st.divider()

    st.subheader("Project Overview")

    st.info(
        "This project compares Logistic Regression and KNN "
        "using the Breast Cancer Wisconsin Diagnostic dataset."
    )

    st.write("### Project Objectives")

    st.write("- Explore breast cancer morphology data")
    st.write("- Scale numerical features")
    st.write("- Visualize data using PCA")
    st.write("- Compare two machine learning models")
    st.write("- Explore diagnostic performance metrics")

    st.warning(
        "This application is for educational purposes only. "
        "It is not a medical diagnostic tool."
    )


# ===================================
# 9. DATASET EXPLORER
# ===================================

elif page == "Dataset Explorer":

    st.title("Dataset Explorer")

    st.write("Explore and filter the breast cancer dataset.")

    col1, col2 = st.columns(2)

    with col1:
        diagnosis_filter = st.selectbox(
            "Select Diagnosis",
            ["All", "Benign", "Malignant"]
        )

    with col2:
        rows_to_show = st.selectbox(
            "Number of Records",
            ["5", "10", "20", "50", "All Records"]
        )

    if diagnosis_filter == "Benign":
        filtered_df = df[df["diagnosis"] == "B"]

    elif diagnosis_filter == "Malignant":
        filtered_df = df[df["diagnosis"] == "M"]

    else:
        filtered_df = df

    if rows_to_show == "All Records":
        display_df = filtered_df
    else:
        display_df = filtered_df.head(int(rows_to_show))

    st.metric("Matching Records", len(filtered_df))

    st.dataframe(
        display_df,
        use_container_width=True,
        height=450
    )

    st.caption(
        "B = Benign | M = Malignant"
    )


# ===================================
# 10. PCA VISUALIZATION
# ===================================

elif page == "PCA Visualization":

    st.title("PCA Visualization")

    st.write(
        "Principal Component Analysis reduces the "
        "30 numerical features into 2 components."
    )

    X_scaled_all = scaler.transform(X)
    X_pca = pca.transform(X_scaled_all)

    pca_df = pd.DataFrame({
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "Diagnosis": y.map({
            "B": "Benign",
            "M": "Malignant"
        }).values
    })

    pca_filter = st.selectbox(
        "Choose diagnosis to visualize",
        ["All", "Benign", "Malignant"]
    )

    if pca_filter != "All":
        plot_df = pca_df[
            pca_df["Diagnosis"] == pca_filter
        ]
    else:
        plot_df = pca_df

    st.scatter_chart(
        plot_df,
        x="PC1",
        y="PC2",
        color="Diagnosis",
        height=500
    )

    st.write("### Explained Variance")

    st.write(
        "PC1:", round(pca.explained_variance_ratio_[0] * 100, 2), "%"
    )

    st.write(
        "PC2:", round(pca.explained_variance_ratio_[1] * 100, 2), "%"
    )


# ===================================
# 11. MODEL COMPARISON
# ===================================

elif page == "Model Comparison":

    st.title("Model Performance Comparison")

    st.write(
        "Compare Logistic Regression and KNN "
        "using test dataset metrics."
    )

    st.dataframe(
        comparison_df.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}"
        }),
        use_container_width=True
    )

    selected_metric = st.selectbox(
        "Select Performance Metric",
        ["Accuracy", "Precision", "Recall", "F1 Score"]
    )

    chart_df = comparison_df.set_index("Model")[
        [selected_metric]
    ]

    st.bar_chart(chart_df)

    best_model = comparison_df.loc[
        comparison_df[selected_metric].idxmax(),
        "Model"
    ]

    st.success(
        f"Better performing model for {selected_metric}: {best_model}"
    )


# ===================================
# 12. CONFUSION MATRIX
# ===================================

elif page == "Confusion Matrix":

    st.title("Confusion Matrix")

    selected_model = st.selectbox(
        "Select Model",
        ["Logistic Regression", "KNN"]
    )

    if selected_model == "Logistic Regression":
        predictions = y_pred_log
    else:
        predictions = y_pred_knn

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=["B", "M"]
    )

    fig, ax = plt.subplots(figsize=(6, 4))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Benign", "Malignant"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(selected_model + " Confusion Matrix")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Rows represent actual labels; columns represent predicted labels."
    )



# ===================================
# 13. PREDICTION DEMO
# ===================================

elif page == "Prediction Demo":

    st.title("Prediction Demo")

    st.write(
        "Enter the cell measurement values below "
        "to predict whether the tumor is Benign or Malignant."
    )

    selected_model = st.selectbox(
        "Choose Machine Learning Model",
        ["Logistic Regression", "KNN"]
    )

    # All 30 WDBC features
    feature_names = [
        "mean_radius", "mean_texture", "mean_perimeter",
        "mean_area", "mean_smoothness", "mean_compactness",
        "mean_concavity", "mean_concave_points",
        "mean_symmetry", "mean_fractal_dimension",
        "radius_error", "texture_error", "perimeter_error",
        "area_error", "smoothness_error", "compactness_error",
        "concavity_error", "concave_points_error",
        "symmetry_error", "fractal_dimension_error",
        "worst_radius", "worst_texture", "worst_perimeter",
        "worst_area", "worst_smoothness", "worst_compactness",
        "worst_concavity", "worst_concave_points",
        "worst_symmetry", "worst_fractal_dimension"
    ]

    st.subheader("Enter Cell Measurement Values")

    st.info(
        "Enter all 30 numerical feature values. "
        "Use valid measurements from the WDBC dataset."
    )

    feature_values = {}

    # Three columns for entering values
    col1, col2, col3 = st.columns(3)

    for i, feature in enumerate(feature_names):

        if i % 3 == 0:
            column = col1
        elif i % 3 == 1:
            column = col2
        else:
            column = col3

        default_value = float(X[feature].median())

        with column:
            feature_values[feature] = st.number_input(
                feature.replace("_", " ").title(),
                min_value=0.0,
                value=default_value,
                format="%.6f",
                key=f"input_{feature}"
            )

    if st.button("Predict Diagnosis", use_container_width=True):

        # Convert entered values into a DataFrame
        sample = pd.DataFrame(
            [feature_values],
            columns=feature_names
        )

        # Apply feature scaling
        sample_scaled = scaler.transform(sample)

        # Predict using selected model
        if selected_model == "Logistic Regression":
            prediction = log_model.predict(sample_scaled)[0]
        else:
            prediction = knn_model.predict(sample_scaled)[0]

        st.subheader("Prediction Result")

        if prediction == "B":
            st.success("Model Prediction: Benign")
        else:
            st.error("Model Prediction: Malignant")

        st.write("Selected Model:", selected_model)

        st.caption(
            "Educational demonstration only. "
            "This result must not be used for medical decisions."
        )




# ===================================
# END OF APPLICATION
# ===================================
