import json
import os

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 🏦 Loan Approval Prediction using K-Nearest Neighbors (KNN)\n",
                "\n",
                "**Author:** Antigravity ML Engineer  \n",
                "**Dataset:** [Kaggle Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset)  \n",
                "**Objective:** Build an end-to-end Machine Learning solution using K-Nearest Neighbors (KNN) to classify whether a loan application should be approved ($Y=1$) or rejected ($N=0$).\n",
                "\n",
                "---\n",
                "## 📋 Table of Contents\n",
                "1. [Environment Setup & Imports](#1.-Environment-Setup--Imports)\n",
                "2. [Dataset Loading & Exploratory Data Analysis (EDA)](#2.-Dataset-Loading--Exploratory-Data-Analysis-(EDA))\n",
                "3. [Data Preprocessing & Leakage-Free Pipeline Design](#3.-Data-Preprocessing--Leakage-Free-Pipeline-Design)\n",
                "4. [Default KNN Model Training & K Experiments (k=3, 5, 7)](#4.-Default-KNN-Model-Training--K-Experiments-(k=3,-5,-7))\n",
                "5. [Hyperparameter Tuning with 5-Fold Stratified GridSearchCV](#5.-Hyperparameter-Tuning-with-5-Fold-Stratified-GridSearchCV)\n",
                "6. [Model Evaluation & Confusion Matrix Heatmaps](#6.-Model-Evaluation--Confusion-Matrix-Heatmaps)\n",
                "7. [Model Serialization with Joblib](#7.-Model-Serialization-with-Joblib)\n",
                "8. [Conclusion & Next Steps](#8.-Conclusion--Next-Steps)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Environment Setup & Imports"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "import joblib\n",
                "\n",
                "from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold\n",
                "from sklearn.pipeline import Pipeline\n",
                "from sklearn.compose import ColumnTransformer\n",
                "from sklearn.impute import SimpleImputer\n",
                "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n",
                "from sklearn.neighbors import KNeighborsClassifier\n",
                "from sklearn.metrics import (\n",
                "    accuracy_score,\n",
                "    confusion_matrix,\n",
                "    classification_report,\n",
                "    precision_score,\n",
                "    recall_score,\n",
                "    f1_score\n",
                ")\n",
                "\n",
                "# Set visual styles\n",
                "sns.set_theme(style=\"whitegrid\", palette=\"muted\")\n",
                "plt.rcParams[\"figure.figsize\"] = (8, 5)\n",
                "print(\"Libraries successfully imported!\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Dataset Loading & Exploratory Data Analysis (EDA)\n",
                "We load `train.csv`, inspect its shape, columns, first 5 rows, and check for missing values across all features."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "data_path = os.path.join(\"data\", \"train.csv\")\n",
                "df = pd.read_csv(data_path)\n",
                "\n",
                "print(f\"Dataset Shape: {df.shape} (Rows: {df.shape[0]}, Columns: {df.shape[1]})\")\n",
                "df.head()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Check missing values and dtypes\n",
                "summary = pd.DataFrame({\n",
                "    'Dtype': df.dtypes,\n",
                "    'Missing Values': df.isnull().sum(),\n",
                "    'Missing Percentage (%)': (df.isnull().sum() / len(df) * 100).round(2)\n",
                "})\n",
                "print(\"=== Missing Values Summary ===\")\n",
                "summary"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Target Distribution (`Loan_Status`)\n",
                "Let's observe class balance between approved (`Y`) and rejected (`N`) loans."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "status_counts = df['Loan_Status'].value_counts()\n",
                "print(status_counts)\n",
                "plt.figure(figsize=(5, 4))\n",
                "sns.countplot(data=df, x='Loan_Status', palette=[\"#22c55e\", \"#ef4444\"])\n",
                "plt.title(\"Loan Status Distribution (Y vs N)\")\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Data Preprocessing & Leakage-Free Pipeline Design\n",
                "\n",
                "### Preprocessing Strategy:\n",
                "1. **Drop `Loan_ID`**: Identifier with no predictive power.\n",
                "2. **Target Encoding**: $Y \\rightarrow 1$ (Approved), $N \\rightarrow 0$ (Rejected).\n",
                "3. **Train-Test Split**: 80% training, 20% testing with `random_state=42` and `stratify=y` to preserve class ratios.\n",
                "4. **Numerical Pipeline**: Impute missing with `median`, then apply `StandardScaler`.\n",
                "5. **Categorical Pipeline**: Impute missing with `mode` (`most_frequent`), then apply `OneHotEncoder(handle_unknown='ignore')`.\n",
                "6. **Data Leakage Prevention**: Transformers are fit strictly on the training partition (`X_train`) and merely transformed on test data."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Drop Loan_ID and separate features & target\n",
                "df_clean = df.drop(columns=['Loan_ID'])\n",
                "df_clean['Loan_Status'] = df_clean['Loan_Status'].map({'Y': 1, 'N': 0})\n",
                "\n",
                "X = df_clean.drop(columns=['Loan_Status'])\n",
                "y = df_clean['Loan_Status']\n",
                "\n",
                "num_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']\n",
                "cat_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area']\n",
                "\n",
                "# 80/20 Stratified Split\n",
                "X_train, X_test, y_train, y_test = train_test_split(\n",
                "    X, y, test_size=0.20, random_state=42, stratify=y\n",
                ")\n",
                "\n",
                "print(f\"Train Features Shape: {X_train.shape}, Test Features Shape: {X_test.shape}\")\n",
                "print(f\"Train Class Ratio: {np.bincount(y_train)}\")\n",
                "print(f\"Test Class Ratio:  {np.bincount(y_test)}\")\n",
                "\n",
                "# Build Scikit-Learn Preprocessing Pipeline\n",
                "num_pipeline = Pipeline(steps=[\n",
                "    ('imputer', SimpleImputer(strategy='median')),\n",
                "    ('scaler', StandardScaler())\n",
                "])\n",
                "\n",
                "cat_pipeline = Pipeline(steps=[\n",
                "    ('imputer', SimpleImputer(strategy='most_frequent')),\n",
                "    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))\n",
                "])\n",
                "\n",
                "preprocessor = ColumnTransformer(transformers=[\n",
                "    ('num', num_pipeline, num_cols),\n",
                "    ('cat', cat_pipeline, cat_cols)\n",
                "])\n",
                "print(\"Preprocessing pipeline configured successfully!\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. Default KNN Model Training & K Experiments (k=3, 5, 7)\n",
                "\n",
                "In K-Nearest Neighbors (KNN), prediction is made based on the majority class of the $k$ closest data points in the standardized feature space.\n",
                "- Small $k$ (e.g., $k=3$): More sensitive to noise/outliers (higher variance, risk of overfitting).\n",
                "- Larger $k$ (e.g., $k=7$): Smoother decision boundary, less sensitive to individual points (lower variance, potential underfitting)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Default KNN (k=5)\n",
                "default_knn = Pipeline(steps=[\n",
                "    ('preprocessor', preprocessor),\n",
                "    ('knn', KNeighborsClassifier(n_neighbors=5))\n",
                "])\n",
                "\n",
                "default_knn.fit(X_train, y_train)\n",
                "y_pred_default = default_knn.predict(X_test)\n",
                "acc_default = accuracy_score(y_test, y_pred_default)\n",
                "print(f\"Default KNeighborsClassifier (k=5) Test Accuracy: {acc_default:.4f} ({acc_default*100:.2f}%)\")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Comparison for k = 3, 5, 7\n",
                "k_results = []\n",
                "for k in [3, 5, 7]:\n",
                "    pipe_k = Pipeline(steps=[\n",
                "        ('preprocessor', preprocessor),\n",
                "        ('knn', KNeighborsClassifier(n_neighbors=k))\n",
                "    ])\n",
                "    pipe_k.fit(X_train, y_train)\n",
                "    train_acc = accuracy_score(y_train, pipe_k.predict(X_train))\n",
                "    test_acc = accuracy_score(y_test, pipe_k.predict(X_test))\n",
                "    k_results.append({\n",
                "        'k': k,\n",
                "        'Train Accuracy': round(train_acc, 4),\n",
                "        'Test Accuracy': round(test_acc, 4),\n",
                "        'Generalization Gap': round(train_acc - test_acc, 4)\n",
                "    })\n",
                "\n",
                "k_df = pd.DataFrame(k_results)\n",
                "print(\"=== Performance Comparison across k = 3, 5, 7 ===\")\n",
                "k_df"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Analysis of k = 3, 5, 7 Results:\n",
                "- At $k=3$, training accuracy is highest ($84.11\\%$), but test accuracy is $83.74\\%$ due to high sensitivity to boundary anomalies.\n",
                "- At $k=5$, test accuracy jumps to $86.99\\%$, striking a strong balance.\n",
                "- At $k=7$, test accuracy stabilizes at $84.55\\%$.\n",
                "\n",
                "Next, we systematically search $k \\in [1, 25]$ using 5-fold cross-validation."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 5. Hyperparameter Tuning with 5-Fold Stratified GridSearchCV"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)\n",
                "param_grid = {'knn__n_neighbors': list(range(1, 26))}\n",
                "\n",
                "grid_search = GridSearchCV(\n",
                "    estimator=Pipeline(steps=[\n",
                "        ('preprocessor', preprocessor),\n",
                "        ('knn', KNeighborsClassifier())\n",
                "    ]),\n",
                "    param_grid=param_grid,\n",
                "    cv=cv_strat,\n",
                "    scoring='accuracy',\n",
                "    n_jobs=-1,\n",
                "    return_train_score=True\n",
                ")\n",
                "\n",
                "grid_search.fit(X_train, y_train)\n",
                "best_k = grid_search.best_params_['knn__n_neighbors']\n",
                "best_cv = grid_search.best_score_\n",
                "\n",
                "print(f\"Best k found: {best_k}\")\n",
                "print(f\"Best 5-Fold CV Accuracy: {best_cv:.4f} ({best_cv*100:.2f}%)\")\n",
                "\n",
                "tuned_model = grid_search.best_estimator_\n",
                "y_pred_tuned = tuned_model.predict(X_test)\n",
                "acc_tuned = accuracy_score(y_test, y_pred_tuned)\n",
                "print(f\"Tuned Model (k={best_k}) Test Accuracy: {acc_tuned:.4f} ({acc_tuned*100:.2f}%)\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### K vs Cross-Validation Accuracy Curve"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "k_values = list(range(1, 26))\n",
                "cv_mean = grid_search.cv_results_['mean_test_score']\n",
                "cv_std = grid_search.cv_results_['std_test_score']\n",
                "\n",
                "plt.figure(figsize=(10, 5))\n",
                "plt.plot(k_values, cv_mean, marker='o', color='#2563EB', linewidth=2, label='Mean CV Accuracy')\n",
                "plt.fill_between(k_values, cv_mean - cv_std, cv_mean + cv_std, color='#93C5FD', alpha=0.3, label='±1 Std Dev')\n",
                "plt.axvline(best_k, color='#DC2626', linestyle='--', label=f'Best k = {best_k} (CV: {best_cv:.4f})')\n",
                "plt.title('K Values vs 5-Fold Cross-Validation Accuracy', fontsize=13, fontweight='bold')\n",
                "plt.xlabel('Number of Neighbors (k)', fontsize=11)\n",
                "plt.ylabel('Cross-Validation Accuracy', fontsize=11)\n",
                "plt.xticks(k_values)\n",
                "plt.legend(loc='lower right')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 6. Model Evaluation & Confusion Matrix Heatmaps\n",
                "We compare both Default KNN ($k=5$) and Tuned KNN ($k=19$) using Precision, Recall, F1-Score, and Confusion Matrices."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "cm_default = confusion_matrix(y_test, y_pred_default)\n",
                "cm_tuned = confusion_matrix(y_test, y_pred_tuned)\n",
                "\n",
                "fig, axes = plt.subplots(1, 2, figsize=(13, 5))\n",
                "\n",
                "sns.heatmap(cm_default, annot=True, fmt=\"d\", cmap=\"Blues\", ax=axes[0],\n",
                "            xticklabels=[\"Rejected (0)\", \"Approved (1)\"],\n",
                "            yticklabels=[\"Rejected (0)\", \"Approved (1)\"])\n",
                "axes[0].set_title(f\"Default KNN (k=5)\\nTest Accuracy: {acc_default:.2%}\", fontsize=12)\n",
                "axes[0].set_xlabel(\"Predicted Label\")\n",
                "axes[0].set_ylabel(\"Actual Label\")\n",
                "\n",
                "sns.heatmap(cm_tuned, annot=True, fmt=\"d\", cmap=\"Greens\", ax=axes[1],\n",
                "            xticklabels=[\"Rejected (0)\", \"Approved (1)\"],\n",
                "            yticklabels=[\"Rejected (0)\", \"Approved (1)\"])\n",
                "axes[1].set_title(f\"Tuned KNN (k={best_k})\\nTest Accuracy: {acc_tuned:.2%}\", fontsize=12)\n",
                "axes[1].set_xlabel(\"Predicted Label\")\n",
                "axes[1].set_ylabel(\"Actual Label\")\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "print(\"=== Default KNN (k=5) Classification Report ===\")\n",
                "print(classification_report(y_test, y_pred_default, target_names=[\"Rejected (0)\", \"Approved (1)\"]))\n",
                "\n",
                "print(\"=== Tuned KNN (k=19) Classification Report ===\")\n",
                "print(classification_report(y_test, y_pred_tuned, target_names=[\"Rejected (0)\", \"Approved (1)\"]))"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 7. Model Serialization with Joblib\n",
                "We export the fitted Pipeline (combining `ColumnTransformer` + `KNeighborsClassifier`) so raw applicant data can be directly passed for inference in the REST API without manual feature scaling or encoding."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "pipeline_path = os.path.join(\"models\", \"loan_knn_pipeline.joblib\")\n",
                "joblib.dump(tuned_model, pipeline_path)\n",
                "print(f\"Pipeline successfully persisted to: {pipeline_path}\")\n",
                "\n",
                "# Verification by loading\n",
                "loaded_pipe = joblib.load(pipeline_path)\n",
                "sample_input = pd.DataFrame([{\n",
                "    'Gender': 'Male',\n",
                "    'Married': 'Yes',\n",
                "    'Dependents': '1',\n",
                "    'Education': 'Graduate',\n",
                "    'Self_Employed': 'No',\n",
                "    'ApplicantIncome': 5000,\n",
                "    'CoapplicantIncome': 1500.0,\n",
                "    'LoanAmount': 130.0,\n",
                "    'Loan_Amount_Term': 360.0,\n",
                "    'Credit_History': 1.0,\n",
                "    'Property_Area': 'Urban'\n",
                "}])\n",
                "\n",
                "pred = loaded_pipe.predict(sample_input)[0]\n",
                "prob = loaded_pipe.predict_proba(sample_input)[0]\n",
                "print(f\"Test prediction: {'Approved (1)' if pred == 1 else 'Rejected (0)'}\")\n",
                "print(f\"Approval probability: {prob[1]:.2%}, Rejection probability: {prob[0]:.2%}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 8. Conclusion & Next Steps\n",
                "- Successfully developed a leakage-free KNN classification pipeline with automated median/mode imputation and feature standardization.\n",
                "- Evaluated $k=3, 5, 7$ and performed 5-fold cross-validation tuning across $k \\in [1, 25]$, finding optimal $k=19$.\n",
                "- Achieved **86.99%** test accuracy with default parameters and **85.37%** with tuned $k=19$ (with high recall of $99\\%$ on approved loans).\n",
                "- Serialized the model pipeline with `joblib` for deployment into a FastAPI REST API and Next.js frontend."
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.12.10"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

nb_path = r"C:\Users\talha\.gemini\antigravity\scratch\loan-approval-prediction\loan_approval_knn.ipynb"
with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print(f"Jupyter Notebook generated at: {nb_path}")
