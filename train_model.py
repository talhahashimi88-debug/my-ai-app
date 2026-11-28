import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

def run_ml_pipeline():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "train.csv")
    results_dir = os.path.join(base_dir, "results")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # 1. Load Dataset
    print("=" * 60)
    print("1. DATASET LOADING & INSPECTION")
    print("=" * 60)
    df = pd.read_csv(data_path)
    print(f"Dataset Shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nColumn Names & Data Types:")
    print(df.dtypes)
    print("\nMissing Values Count:")
    print(df.isnull().sum())

    # 2. Preprocessing Setup
    print("\n" + "=" * 60)
    print("2. DATA PREPROCESSING")
    print("=" * 60)
    # Remove Loan_ID
    df_clean = df.drop(columns=["Loan_ID"])
    print("Dropped 'Loan_ID' from prediction features.")

    # Encode Loan_Status: Y = 1, N = 0
    df_clean["Loan_Status"] = df_clean["Loan_Status"].map({"Y": 1, "N": 0})
    print("Encoded Loan_Status: Y -> 1, N -> 0")
    print("Target distribution:\n", df_clean["Loan_Status"].value_counts())

    X = df_clean.drop(columns=["Loan_Status"])
    y = df_clean["Loan_Status"]

    num_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History"]
    cat_cols = ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"]

    print(f"\nNumerical features ({len(num_cols)}): {num_cols}")
    print(f"Categorical features ({len(cat_cols)}): {cat_cols}")

    # Split: 80% train, 20% test, random_state=42, stratified
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\nTrain set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    print(f"Train class balance: {np.bincount(y_train)} (0: {np.bincount(y_train)[0]}, 1: {np.bincount(y_train)[1]})")
    print(f"Test class balance: {np.bincount(y_test)} (0: {np.bincount(y_test)[0]}, 1: {np.bincount(y_test)[1]})")

    # Define preprocessing pipeline to prevent data leakage
    num_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols)
    ])

    # 3. Default KNN Model Training
    print("\n" + "=" * 60)
    print("3. DEFAULT KNN MODEL TRAINING & EXPERIMENTATION")
    print("=" * 60)
    default_knn_pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("knn", KNeighborsClassifier(n_neighbors=5))
    ])

    default_knn_pipe.fit(X_train, y_train)
    y_pred_default = default_knn_pipe.predict(X_test)
    acc_default = accuracy_score(y_test, y_pred_default)
    print(f"Default KNeighborsClassifier (k=5) Test Accuracy: {acc_default:.4f}")

    # Experiment with k = 3, 5, 7
    k_exp_results = []
    for k in [3, 5, 7]:
        pipe_k = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("knn", KNeighborsClassifier(n_neighbors=k))
        ])
        pipe_k.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, pipe_k.predict(X_train))
        test_acc = accuracy_score(y_test, pipe_k.predict(X_test))
        k_exp_results.append({
            "k": k,
            "Train Accuracy": round(train_acc, 4),
            "Test Accuracy": round(test_acc, 4)
        })

    k_exp_df = pd.DataFrame(k_exp_results)
    print("\nComparison Table for k = 3, 5, 7:")
    print(k_exp_df.to_string(index=False))

    # 4. Hyperparameter Tuning with GridSearchCV
    print("\n" + "=" * 60)
    print("4. HYPERPARAMETER TUNING (GridSearchCV)")
    print("=" * 60)
    param_grid = {
        "knn__n_neighbors": list(range(1, 26)),
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan"]
    }
    
    # We will also isolate just n_neighbors tuning (1 to 25) with default weights & metric
    param_grid_neighbors = {
        "knn__n_neighbors": list(range(1, 26))
    }

    cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        estimator=Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("knn", KNeighborsClassifier())
        ]),
        param_grid=param_grid_neighbors,
        cv=cv_strat,
        scoring="accuracy",
        return_train_score=True,
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)
    best_k = grid_search.best_params_["knn__n_neighbors"]
    best_cv_score = grid_search.best_score_
    print(f"Best Parameter: {grid_search.best_params_}")
    print(f"Best 5-Fold Cross-Validation Accuracy Score: {best_cv_score:.4f}")

    # Evaluate tuned model on test set
    tuned_model_pipe = grid_search.best_estimator_
    y_pred_tuned = tuned_model_pipe.predict(X_test)
    acc_tuned = accuracy_score(y_test, y_pred_tuned)
    print(f"Tuned Model (k={best_k}) Test Accuracy: {acc_tuned:.4f}")

    # Also test comprehensive tuning with weights/metrics to see if improvements exist
    grid_search_full = GridSearchCV(
        estimator=Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("knn", KNeighborsClassifier())
        ]),
        param_grid=param_grid,
        cv=cv_strat,
        scoring="accuracy",
        n_jobs=-1
    )
    grid_search_full.fit(X_train, y_train)
    print(f"Comprehensive Best Params: {grid_search_full.best_params_}")
    print(f"Comprehensive Best CV Accuracy: {grid_search_full.best_score_:.4f}")
    acc_full_tuned = accuracy_score(y_test, grid_search_full.best_estimator_.predict(X_test))
    print(f"Comprehensive Tuned Model Test Accuracy: {acc_full_tuned:.4f}")

    # 5. Model Evaluation & Metrics
    print("\n" + "=" * 60)
    print("5. MODEL EVALUATION & COMPARISON")
    print("=" * 60)
    cm_default = confusion_matrix(y_test, y_pred_default)
    cm_tuned = confusion_matrix(y_test, y_pred_tuned)

    print("\nDefault Model Confusion Matrix:\n", cm_default)
    print("\nDefault Model Classification Report:\n", classification_report(y_test, y_pred_default, target_names=["Rejected (0)", "Approved (1)"]))

    print("\nTuned Model Confusion Matrix:\n", cm_tuned)
    print("\nTuned Model Classification Report:\n", classification_report(y_test, y_pred_tuned, target_names=["Rejected (0)", "Approved (1)"]))

    # Save metrics JSON
    metrics = {
        "dataset_shape": list(df.shape),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "default_model": {
            "k": 5,
            "accuracy": float(acc_default),
            "precision": float(precision_score(y_test, y_pred_default)),
            "recall": float(recall_score(y_test, y_pred_default)),
            "f1": float(f1_score(y_test, y_pred_default)),
            "confusion_matrix": cm_default.tolist()
        },
        "tuned_model": {
            "best_k": int(best_k),
            "best_cv_accuracy": float(best_cv_score),
            "accuracy": float(acc_tuned),
            "precision": float(precision_score(y_test, y_pred_tuned)),
            "recall": float(recall_score(y_test, y_pred_tuned)),
            "f1": float(f1_score(y_test, y_pred_tuned)),
            "confusion_matrix": cm_tuned.tolist()
        },
        "k_experimentation": k_exp_results,
        "cv_results_by_k": [
            {
                "k": int(k_val),
                "mean_cv_accuracy": float(mean_score),
                "std_cv_accuracy": float(std_score)
            }
            for k_val, mean_score, std_score in zip(
                range(1, 26),
                grid_search.cv_results_["mean_test_score"],
                grid_search.cv_results_["std_test_score"]
            )
        ]
    }

    metrics_file = os.path.join(results_dir, "metrics.json")
    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"\nSaved metrics to: {metrics_file}")

    # 6. Visualizations
    print("\n" + "=" * 60)
    print("6. GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    # 6a. Default Confusion Matrix Heatmap
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_default, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Rejected (0)", "Approved (1)"],
                yticklabels=["Rejected (0)", "Approved (1)"])
    plt.title(f"Default KNN Confusion Matrix (k=5)\nAccuracy: {acc_default:.2%}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    cm_default_path = os.path.join(results_dir, "confusion_matrix_default.png")
    plt.savefig(cm_default_path, dpi=300)
    plt.close()
    print(f"Saved: {cm_default_path}")

    # 6b. Tuned Confusion Matrix Heatmap
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_tuned, annot=True, fmt="d", cmap="Greens",
                xticklabels=["Rejected (0)", "Approved (1)"],
                yticklabels=["Rejected (0)", "Approved (1)"])
    plt.title(f"Tuned KNN Confusion Matrix (k={best_k})\nAccuracy: {acc_tuned:.2%}")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    cm_tuned_path = os.path.join(results_dir, "confusion_matrix_tuned.png")
    plt.savefig(cm_tuned_path, dpi=300)
    plt.close()
    print(f"Saved: {cm_tuned_path}")

    # 6c. K Values vs Cross-Validation Accuracy Plot
    k_values = list(range(1, 26))
    cv_mean = grid_search.cv_results_["mean_test_score"]
    cv_std = grid_search.cv_results_["std_test_score"]

    plt.figure(figsize=(10, 6))
    plt.plot(k_values, cv_mean, marker="o", color="#2563EB", linewidth=2, label="Mean CV Accuracy")
    plt.fill_between(k_values, cv_mean - cv_std, cv_mean + cv_std, color="#93C5FD", alpha=0.3, label="±1 Std Dev")
    plt.axvline(best_k, color="#DC2626", linestyle="--", label=f"Best k = {best_k} (CV: {best_cv_score:.4f})")
    plt.title("KNN Hyperparameter Tuning: K Values vs 5-Fold CV Accuracy", fontsize=14, fontweight="bold")
    plt.xlabel("Number of Neighbors (k)", fontsize=12)
    plt.ylabel("Cross-Validation Accuracy", fontsize=12)
    plt.xticks(k_values)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right")
    plt.tight_layout()
    k_curve_path = os.path.join(results_dir, "k_vs_cv_accuracy.png")
    plt.savefig(k_curve_path, dpi=300)
    plt.close()
    print(f"Saved: {k_curve_path}")

    # 7. Save Model Artifacts
    print("\n" + "=" * 60)
    print("7. SAVING TRAINED MODEL PIPELINE")
    print("=" * 60)
    # Fit the tuned pipeline on the entire training set (or keep tuned_model_pipe which is already fitted)
    pipeline_file = os.path.join(models_dir, "loan_knn_pipeline.joblib")
    joblib.dump(tuned_model_pipe, pipeline_file)
    print(f"Saved tuned model pipeline to: {pipeline_file}")

    # Also save default pipeline
    default_pipe_file = os.path.join(models_dir, "loan_knn_default.joblib")
    joblib.dump(default_knn_pipe, default_pipe_file)
    print(f"Saved default model pipeline to: {default_pipe_file}")

    print("\nML PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    run_ml_pipeline()
