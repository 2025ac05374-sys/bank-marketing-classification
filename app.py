import streamlit as st
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Bank Marketing Classification",
    page_icon="📊",
    layout="wide"
)


# =========================================================
# LOAD MODELS
# =========================================================

@st.cache_resource
def load_models():

    preprocessor = joblib.load("Model/preprocessor.pkl")

    models = {
        "Logistic Regression":
            joblib.load("Model/logistic_regression.pkl"),

        "Decision Tree":
            joblib.load("Model/decision_tree.pkl"),

        "kNN":
            joblib.load("Model/knn.pkl"),

        "Gaussian Naive Bayes":
            joblib.load("Model/naive_bayes.pkl"),

        "Random Forest":
            joblib.load("Model/random_forest.pkl")
    }

    return preprocessor, models


preprocessor, models = load_models()


# =========================================================
# TITLE
# =========================================================

st.title("📊 Bank Marketing Classification")

st.subheader(
    "Machine Learning Assignment - Classification Models"
)

st.write(
    "This application evaluates five machine learning "
    "classification models on the Bank Marketing dataset."
)

st.write(
    "Upload the test data, select a classification model, "
    "and view the model's evaluation results."
)


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.header("Model Configuration")

selected_model = st.sidebar.selectbox(
    "Select Classification Model",
    [
        "Logistic Regression",
        "Decision Tree",
        "kNN",
        "Gaussian Naive Bayes",
        "Random Forest"
    ]
)

uploaded_file = st.sidebar.file_uploader(
    "Upload Test CSV",
    type=["csv"]
)


# =========================================================
# MAIN APPLICATION
# =========================================================

if uploaded_file is not None:

    # -----------------------------------------------------
    # Read uploaded CSV
    # -----------------------------------------------------

    data = pd.read_csv(uploaded_file)

    st.header("Uploaded Test Data")

    st.write(
        f"Dataset contains **{data.shape[0]} rows** "
        f"and **{data.shape[1]} columns**."
    )

    st.dataframe(data.head())


    # -----------------------------------------------------
    # Check target column
    # -----------------------------------------------------

    if "y" not in data.columns:

        st.error(
            "The uploaded CSV must contain a target column named 'y'."
        )

        st.stop()


    # -----------------------------------------------------
    # Separate features and target
    # -----------------------------------------------------

    X_uploaded = data.drop("y", axis=1)

    y_uploaded = data["y"].map(
        {
            "no": 0,
            "yes": 1
        }
    )


    # -----------------------------------------------------
    # Check target values
    # -----------------------------------------------------

    if y_uploaded.isnull().any():

        st.error(
            "The target column 'y' must contain only 'yes' or 'no'."
        )

        st.stop()


    # -----------------------------------------------------
    # Preprocess uploaded data
    # -----------------------------------------------------

    X_processed = preprocessor.transform(
        X_uploaded
    )


    # -----------------------------------------------------
    # Get selected model
    # -----------------------------------------------------

    model = models[selected_model]


    # -----------------------------------------------------
    # Generate predictions
    # -----------------------------------------------------

    predictions = model.predict(
        X_processed
    )

    probabilities = model.predict_proba(
        X_processed
    )[:, 1]


    # =====================================================
    # EVALUATION METRICS
    # =====================================================

    accuracy = accuracy_score(
        y_uploaded,
        predictions
    )

    auc = roc_auc_score(
        y_uploaded,
        probabilities
    )

    precision = precision_score(
        y_uploaded,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_uploaded,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_uploaded,
        predictions,
        zero_division=0
    )

    mcc = matthews_corrcoef(
        y_uploaded,
        predictions
    )


    # =====================================================
    # DISPLAY MODEL PERFORMANCE
    # =====================================================

    st.header(
        selected_model + " Performance"
    )


    # First row of metrics

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Accuracy",
            f"{accuracy:.4f}"
        )

    with col2:
        st.metric(
            "AUC",
            f"{auc:.4f}"
        )

    with col3:
        st.metric(
            "Precision",
            f"{precision:.4f}"
        )


    # Second row of metrics

    col4, col5, col6 = st.columns(3)

    with col4:
        st.metric(
            "Recall",
            f"{recall:.4f}"
        )

    with col5:
        st.metric(
            "F1 Score",
            f"{f1:.4f}"
        )

    with col6:
        st.metric(
            "MCC",
            f"{mcc:.4f}"
        )


    # =====================================================
    # CONFUSION MATRIX
    # =====================================================

    st.header("Confusion Matrix")

    cm = confusion_matrix(
        y_uploaded,
        predictions
    )

    cm_df = pd.DataFrame(
        cm,
        index=[
            "Actual No",
            "Actual Yes"
        ],
        columns=[
            "Predicted No",
            "Predicted Yes"
        ]
    )

    st.dataframe(
        cm_df,
        use_container_width=True
    )


    # =====================================================
    # CLASSIFICATION REPORT
    # =====================================================

    st.header("Classification Report")

    report = classification_report(
        y_uploaded,
        predictions,
        target_names=[
            "No",
            "Yes"
        ],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(
        report
    ).transpose()

    st.dataframe(
        report_df.round(4),
        use_container_width=True
    )


    # =====================================================
    # PREDICTION SUMMARY
    # =====================================================

    st.header("Prediction Summary")

    predicted_no = (predictions == 0).sum()
    predicted_yes = (predictions == 1).sum()

    summary_col1, summary_col2 = st.columns(2)

    with summary_col1:
        st.metric(
            "Predicted No",
            predicted_no
        )

    with summary_col2:
        st.metric(
            "Predicted Yes",
            predicted_yes
        )


else:

    # -----------------------------------------------------
    # Message before file upload
    # -----------------------------------------------------

    st.info(
        "Please upload test_data.csv using the "
        "file uploader in the sidebar."
    )

    st.write(
        "After uploading the test data, select a model "
        "from the sidebar to view its performance."
    )