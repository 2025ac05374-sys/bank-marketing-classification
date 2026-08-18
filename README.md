# Bank Marketing Classification

## a. Problem Statement

The objective of this project is to develop and compare multiple machine learning classification models for predicting whether a customer will subscribe to a term deposit based on the Bank Marketing dataset.

The project also includes an interactive Streamlit application for evaluating the trained models.

## b. Dataset Description

The Bank Marketing dataset was obtained from the UCI Machine Learning Repository.

- Dataset: Bank Marketing
- Problem Type: Binary Classification
- Total Samples: 45,211
- Input Features: 16
- Target Variable: `y`

Target classes:

- `no` - Customer did not subscribe
- `yes` - Customer subscribed

The dataset contains both numerical and categorical features.

There are no missing values in the dataset.

### Target Distribution

- No: 39,922 (88.30%)
- Yes: 5,289 (11.70%)

The dataset was divided into training and testing sets using an 80:20 stratified split.

## c. GitHub Repository Link

GitHub Repository: Add GitHub repository link here

## d. Models Used

The following machine learning classification models were implemented:

1. Logistic Regression
2. Decision Tree
3. k-Nearest Neighbors (kNN)
4. Gaussian Naive Bayes
5. Random Forest

The models were evaluated using:

- Accuracy
- AUC
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

## Model Comparison

| ML Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.901250 | 0.905574 | 0.644483 | 0.347826 | 0.451811 | 0.426058 |
| Decision Tree | 0.874599 | 0.701457 | 0.464880 | 0.475425 | 0.470093 | 0.399021 |
| kNN | 0.896163 | 0.827721 | 0.599002 | 0.340265 | 0.433996 | 0.400128 |
| Gaussian Naive Bayes | 0.854805 | 0.810095 | 0.405904 | 0.519849 | 0.455864 | 0.377358 |
| Random Forest | 0.904456 | 0.926286 | 0.650621 | 0.396030 | 0.492362 | 0.459724 |

## Observations

### Logistic Regression

Logistic Regression achieved 90.12% accuracy and an AUC of 0.9056. It showed strong precision but relatively low recall for the positive class.

### Decision Tree

Decision Tree achieved 87.46% accuracy and an AUC of 0.7015. Its recall was 0.4754, which was higher than Logistic Regression and kNN.

### kNN

kNN achieved 89.62% accuracy and an AUC of 0.8277. Its precision was 0.5990, while recall was comparatively lower at 0.3403.

### Gaussian Naive Bayes

Gaussian Naive Bayes achieved the highest recall of 0.5198. However, its accuracy, precision and MCC were lower than those of the better-performing models.

### Random Forest

Random Forest achieved the strongest overall performance. It obtained the highest Accuracy, AUC, Precision, F1 Score and MCC.

Therefore, Random Forest was selected as the overall best-performing model.

## Streamlit Application

The Streamlit application provides:

- Test CSV upload
- Classification model selection
- Accuracy
- AUC
- Precision
- Recall
- F1 Score
- MCC
- Confusion Matrix
- Classification Report
- Prediction Summary

The application loads the saved preprocessing pipeline and trained models from the `Model` directory.

## Project Structure

```text
project/
│
├── app.py
├── requirements.txt
├── README.md
├── test_data.csv
│
└── Model/
    ├── preprocessor.pkl
    ├── logistic_regression.pkl
    ├── decision_tree.pkl
    ├── knn.pkl
    ├── naive_bayes.pkl
    └── random_forest.pkl